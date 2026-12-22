"""Regression tests for linked-cell PBC, per-atom rho_hb, and subgraph ML/MM hardening."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from qmb_md import __version__
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.classical_mm import ClassicalWaterMM
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.immune_guard import ThymusImmuneGuard
from qmb_md.integrations import handle_rpc_request
from qmb_md.io_formats import load_structure, write_pdb
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.rust_bridge import _RUST, build_pbc_neighbors_csr, rust_backend_available
from qmb_md.structure_io import _pdb_elem_z
from qmb_md.topology import infer_topology


def _water_box_l(n_side: int, box_l: float, seed: int = 42) -> AtomState:
    sp_l = box_l / n_side
    oh, ang = 0.9572, math.radians(104.52)
    h1 = torch.tensor([oh, 0.0, 0.0], dtype=torch.float64)
    h2 = torch.tensor([oh * math.cos(ang), oh * math.sin(ang), 0.0], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    pos, sp, ch, mids = [], [], [], []
    idx = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                o = torch.tensor([(ix + 0.5) * sp_l, (iy + 0.5) * sp_l, (iz + 0.5) * sp_l], dtype=torch.float64) + 0.1 * torch.randn(3, generator=g, dtype=torch.float64)  # noqa: E501
                pos.extend([o, o + h1, o + h2]); sp.extend([8, 1, 1]); ch.extend([-0.834, 0.417, 0.417]); mids.extend([idx, idx, idx])  # noqa: E501,E702
                idx += 1
    return AtomState(torch.stack(pos), torch.tensor(sp), torch.tensor(ch, dtype=torch.float64), torch.eye(3, dtype=torch.float64) * box_l, (True, True, True), 0.0, mol_ids=torch.tensor(mids))  # noqa: E501


def test_w18_1_rust_cell_grid_half_shell_mic_and_validation() -> None:
    """Verify Rust mm_kernel exact parity (<1e-12 eV) on 2*sten+1==dims, unwrapped x+2L & NaN."""
    assert __version__ == "0.1.0"
    if not rust_backend_available():
        return
    mm = ClassicalWaterMM(r_cut=8.0)
    for box_l in (20.0, 21.7, 22.0):
        st = _water_box_l(4, box_l)
        assert abs(float(mm.energy_fast(st).item()) - float(mm.energy(st).item())) < 1e-12
    # Unwrapped coordinates x + 2*L and z crossing 0 -> -1e-6
    st20 = _water_box_l(4, 20.0)
    p_unw = st20.positions.clone(); p_unw[:3, 0] += 40.0  # noqa: E702
    assert abs(float(mm.energy_fast(st20.with_positions(p_unw)).item()) - float(mm.energy_fast(st20).item())) < 1e-12  # noqa: E501
    p_z0 = st20.positions.clone(); p_z0[:3, 2] -= p_z0[0, 2]  # noqa: E702
    p_zm = p_z0.clone(); p_zm[:3, 2] -= 1e-6  # noqa: E702
    assert abs(float(mm.energy_fast(st20.with_positions(p_z0)).item()) - float(mm.energy_fast(st20.with_positions(p_zm)).item())) < 1e-3  # noqa: E501

    # Zero duplicate edges on 2*sten+1 == dims (L=10.0, r_cut=3.3 -> dims=3, sten=1)
    cell = np.eye(3, dtype=np.float64) * 10.0
    pos = np.array([[1.0, 1.0, 1.0], [3.5, 1.0, 1.0], [6.5, 1.0, 1.0], [9.0, 1.0, 1.0]], dtype=np.float64)  # noqa: E501
    ip, ix, _, _ = build_pbc_neighbors_csr(pos, cell, (True, True, True), 3.3, force_python=False)
    for i in range(4):
        nbrs = ix[ip[i] : ip[i + 1]].tolist()
        assert len(nbrs) == len(set(nbrs)), f"Duplicate edges for atom {i}: {nbrs}"

    assert _RUST is not None
    with pytest.raises(ValueError):
        _RUST.py_classical_mm_nonbonded(np.array([np.nan, 0.0, 0.0], dtype=np.float64).tobytes(), None, (False, False, False), 8.0, np.zeros(1, dtype=np.float64).tobytes(), np.array([8], dtype=np.uint32).tobytes(), np.zeros(1, dtype=np.uint32).tobytes(), True, b"", b"", b"")  # noqa: E501
    with pytest.raises(ValueError):
        _RUST.py_classical_mm_nonbonded(np.zeros((2, 3), dtype=np.float64).tobytes(), None, (False, False, False), 8.0, np.zeros(1, dtype=np.float64).tobytes(), np.array([8, 8], dtype=np.uint32).tobytes(), np.array([0, 1], dtype=np.uint32).tobytes(), True, b"", b"", b"")  # noqa: E501


def test_w18_2_pbc_water_rho_hb_continuity() -> None:
    """Verify decoupled guest in PBC water causes < 1e-6 eV water energy jump (no -583 kcal)."""
    box = _water_box_l(4, 12.4)
    pot = QMBMDPotential(use_polarization=True)
    e_pure = float(pot.energy(box).item())
    # Add 1 methane guest lifted to w = w_max (fully decoupled from water)
    ch4_p = torch.tensor([[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]], dtype=torch.float64) + 6.2  # noqa: E501
    ch4_s = torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64)
    e_guest = float(pot.energy(AtomState(ch4_p, ch4_s, cell=box.cell, pbc=box.pbc)).item())
    comb = AtomState(torch.cat([box.positions, ch4_p]), torch.cat([box.species, ch4_s]), cell=box.cell, pbc=box.pbc)  # noqa: E501
    lifted = Lifted4DPotential(pot, torch.arange(box.n_atoms, comb.n_atoms, dtype=torch.int64), w_max=6.5)  # noqa: E501
    e_dec = float(lifted.energy(comb, 6.5).item())
    assert abs((e_dec - e_guest) - e_pure) < 1e-6, f"Water rho_hb jump: {abs((e_dec - e_guest) - e_pure):.3e} eV"  # noqa: E501


def test_w18_3_subgraph_immune_charge_and_pbc_center() -> None:
    """Verify ThymusImmuneGuard active-only masking, charged total_charge, & PBC-wrapped center."""
    box = _water_box_l(5, 15.5)  # 125 waters = 375 atoms
    pot0 = QMBMDPotential(use_polarization=False)
    guard = ThymusImmuneGuard()
    guard.fit_descriptors(pot0.evaluate(box).inv16.detach())
    pot = QMBMDPotential(use_polarization=False, immune_guard=guard)
    buf = AdaptiveMLMMBuffer(pot, r_in=2.5, r_out=4.0)
    ctr = torch.tensor([0, 1, 2], dtype=torch.int64)
    buf.energy(box, ctr)
    assert buf.last_inv16 is not None
    u_live = guard.system_uncertainty(buf.last_inv16)
    assert u_live < guard.tau_self * 1.5, f"Halo-inflated immune u={u_live:.3f} vs tau={guard.tau_self:.3f}"  # noqa: E501

    # PBC-wrapping center_indices across x=0 / x=L boundary keeps s_w > 0
    m0 = torch.tensor([0, 1, 2], dtype=torch.int64)
    m_far = torch.tensor([box.n_atoms - 3, box.n_atoms - 2, box.n_atoms - 1], dtype=torch.int64)
    p_wrap = box.positions.clone()
    p_wrap[m0, 0] = 0.2; p_wrap[m_far, 0] = 15.3  # noqa: E702
    p_wrap[m0, 1:] = 7.75; p_wrap[m_far, 1:] = 7.75  # noqa: E702
    st_w = box.with_positions(p_wrap)
    sw = buf.switching_weights(st_w, torch.cat([m0, m_far]))
    assert float(sw[0].item()) > 0.5 and float(sw[-1].item()) > 0.5

    # Charged ligand total_charge=+1.0 preserved in subgraph extraction
    st_q = AtomState(box.positions, box.species, cell=box.cell, pbc=box.pbc, total_charge=1.0, mol_ids=box.mol_ids)  # noqa: E501
    e_q, f_q = AdaptiveMLMMBuffer(QMBMDPotential(use_polarization=True), r_in=2.5, r_out=4.0).energy_and_forces(st_q, ctr)  # noqa: E501
    assert torch.isfinite(e_q) and torch.isfinite(f_q).all()


def test_w18_4_thole_n1_cache_io_and_rpc(tmp_path: Path) -> None:
    """Verify Thole r->0 stability, N=1 atom, _TOPO_CACHE mutation, PDB water & RPC none."""
    pot = QMBMDPotential(use_polarization=True)
    for r_sep in (1e-6, 0.0):
        st_ov = AtomState(torch.tensor([[0.0, 0.0, 0.0], [r_sep, 0.0, 0.0]], dtype=torch.float64), torch.tensor([11, 17], dtype=torch.int64))  # noqa: E501
        e_ov = pot.energy(st_ov)
        assert torch.isfinite(e_ov) and abs(float(e_ov.item())) < 1e8

    st1 = AtomState(torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64), torch.tensor([18], dtype=torch.int64))  # noqa: E501
    e1, f1 = pot.energy_and_forces(st1)
    assert torch.isfinite(e1) and float(f1.abs().max().item()) == 0.0

    sp = torch.tensor([8, 1, 1], dtype=torch.int64)
    st_m = AtomState(torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=torch.float64), sp, mol_ids=torch.zeros(3, dtype=torch.int64), bonds=torch.tensor([[0, 1], [0, 2]], dtype=torch.int64))  # noqa: E501
    assert infer_topology(st_m).all_water_3 is True
    sp[0] = 6
    assert infer_topology(st_m).all_water_3 is False

    w_tip = AtomState(torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=torch.float64), torch.tensor([8, 1, 1], dtype=torch.int64), charges=torch.tensor([-0.834, 0.417, 0.417], dtype=torch.float64), total_charge=0.0)  # noqa: E501
    pdb_p = tmp_path / "tip3p.pdb"; write_pdb(pdb_p, w_tip)  # noqa: E702
    assert abs(load_structure(pdb_p).total_charge) < 1e-12
    assert _pdb_elem_z("HETATM", "CA1 ", "") == 6 and _pdb_elem_z("HETATM", "NA1 ", "") == 7 and _pdb_elem_z("HETATM", "CA  ", "") == 20  # noqa: E501

    pot_hrf = QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField())
    p_w = {"positions": w_tip.positions.tolist(), "species": w_tip.species.tolist()}
    r_vac = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "energy", "params": {**p_w, "solvation_mode": "none"}}, pot_hrf)  # noqa: E501
    r_sol = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "energy", "params": p_w}, pot_hrf)  # noqa: E501
    assert isinstance(r_vac["result"], dict) and isinstance(r_sol["result"], dict)
    assert abs(float(r_vac["result"]["energy_ev"]) - float(pot.energy(w_tip).item())) < 1e-12
    assert abs(float(r_sol["result"]["energy_ev"]) - float(r_vac["result"]["energy_ev"])) > 1e-4
