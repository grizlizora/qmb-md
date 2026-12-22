"""Regression tests for TriPlusPiThole, 8-param COSMO, O(N_QM) subgraph & Rust core."""

from __future__ import annotations

import math
import time

import torch

from qmb_md import __version__
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_dimer
from qmb_md.gb_sasa import GBSASASolvation
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.rust_bridge import build_pbc_neighbors_csr, rust_backend_available


def _fd_max_err(energy_fn: object, st: AtomState, f_ana: torch.Tensor, atoms: list[int], eps: float = 1e-6) -> float:  # noqa: E501
    err = 0.0
    for i in atoms:
        for d in range(3):
            dp = torch.zeros_like(st.positions)
            dp[i, d] = eps
            ep = float(energy_fn(st.with_positions(st.positions + dp)).item())  # type: ignore[operator]
            em = float(energy_fn(st.with_positions(st.positions - dp)).item())  # type: ignore[operator]
            err = max(err, abs(-(ep - em) / (2.0 * eps) - float(f_ana[i, d].item())))
    return err


def _benzene_hcn_state() -> AtomState:
    ang = [math.radians(60.0 * k) for k in range(6)]
    c_ring = [[1.395 * math.cos(a), 1.395 * math.sin(a), 0.0] for a in ang]
    h_ring = [[2.480 * math.cos(a), 2.480 * math.sin(a), 0.0] for a in ang]
    hcn = [[0.0, 0.0, 2.45], [0.0, 0.0, 3.52], [0.0, 0.0, 4.68]]
    pos = torch.tensor(c_ring + h_ring + hcn, dtype=torch.float64)
    sp = torch.tensor([6] * 6 + [1] * 6 + [1, 6, 7], dtype=torch.int64)
    return AtomState(pos, sp)


def test_triplus_pithole_water_zero_drift_quad_pi_and_fd() -> None:
    """Verify TriPlusPiThole has 0.0 water drift, active c_quad_pi E_LR, and FD < 1e-7 eV/A."""
    assert __version__ == "0.1.0"
    pot = QMBMDPotential(use_polarization=True)
    w2 = make_water_dimer(2.91)
    ew0 = float(pot.energy(w2).item())
    with torch.no_grad():
        pot.short_range.c_quad_pi.fill_(0.25)
        pot.long_range.c6_org_scale.fill_(0.95)
        pot.short_range.pairs.c_het_pen_raw.fill_(-1.5)
    assert abs(float(pot.energy(w2).item()) - ew0) == 0.0

    bh = _benzene_hcn_state()
    with torch.no_grad():
        pot.short_range.c_quad_pi.fill_(0.0)
        e_q0 = float(pot.energy(bh).item())
        pot.short_range.c_quad_pi.fill_(0.15)
        e_q1 = float(pot.energy(bh).item())
    assert abs(e_q1 - e_q0) > 1e-5, "c_quad_pi must produce live non-zero E_LR shift on pi-system"
    _, f_bh = pot.energy_and_forces(bh)
    fd_err = _fd_max_err(pot.energy, bh, f_bh, [0, 3, 6, 12, 13, 14])
    assert fd_err < 1e-7, f"TriPlusPiThole Benzene-HCN FD error {fd_err:.3e} >= 1e-7 eV/A"


def test_gb_sasa_8param_fd_nsd_e3_and_chemistry() -> None:
    """Verify 8-param 3D COSMO FD < 1e-7 eV/A on 4 classes, NSD J_Gauss, E(3) < 1e-12 & signs."""
    hrf = HolographicReactionField(mode="gb_sasa")
    pot_gb = QMBMDPotential(use_polarization=True, holographic_rf=hrf)
    pot_vac = QMBMDPotential(use_polarization=True)
    gb = hrf.gb_sasa
    assert isinstance(gb, GBSASASolvation)

    mols = {
        "formamide": AtomState(torch.tensor([[0.0, 0.0, 0.0], [1.21, 0.0, 0.0], [-0.69, 1.15, 0.0], [-0.55, -0.96, 0.0], [-1.70, 1.14, 0.0], [-0.20, 2.04, 0.0]], dtype=torch.float64), torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.int64)),  # noqa: E501
        "acetic": AtomState(torch.tensor([[0.0, 0.0, 0.0], [1.21, 0.0, 0.0], [-0.68, 1.16, 0.0], [0.05, 1.80, 0.0], [-0.75, -1.29, 0.0], [-1.83, -1.16, 0.0], [-0.45, -1.85, 0.89], [-0.45, -1.85, -0.89]], dtype=torch.float64), torch.tensor([6, 8, 8, 1, 6, 1, 1, 1], dtype=torch.int64)),  # noqa: E501
        "dmso2": AtomState(torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.25, 0.78], [0.0, -1.25, 0.78], [1.48, 0.0, -1.0], [-1.48, 0.0, -1.0]], dtype=torch.float64), torch.tensor([16, 8, 8, 6, 6], dtype=torch.int64)),  # noqa: E501
        "chcl3": AtomState(torch.tensor([[0.0, 0.0, 0.0], [1.77, 0.0, 0.0], [-0.59, 1.67, 0.0], [-0.59, -0.83, 1.44], [-0.36, -0.51, -0.89]], dtype=torch.float64), torch.tensor([6, 17, 17, 17, 1], dtype=torch.int64)),  # noqa: E501
    }
    for name, st in mols.items():
        _, f_ana = pot_gb.energy_and_forces(st)
        fd_err = _fd_max_err(pot_gb.energy, st, f_ana, list(range(min(4, st.n_atoms))))
        assert fd_err < 1e-7, f"8-param GB+SASA FD error on {name}: {fd_err:.3e} >= 1e-7 eV/A"
        eigs = torch.linalg.eigvalsh(gb.gb_kernel(st))
        assert float(eigs.max().item()) <= 1e-12, f"Non-NSD J_Gauss on {name}: {eigs.max().item()}"

    # E(3) rotation + translation + reflection invariance < 1e-12 eV
    st_f = mols["formamide"]
    e0 = float(pot_gb.energy(st_f).item())
    q_r, _ = torch.linalg.qr(torch.tensor([[1.0, 0.4, -0.3], [-0.2, 0.9, 0.5], [0.6, -0.1, 0.8]], dtype=torch.float64))  # noqa: E501
    q_ref = q_r.clone(); q_ref[:, 0] = -q_ref[:, 0]  # noqa: E702
    e_rot = float(pot_gb.energy(st_f.with_positions(st_f.positions @ q_ref.T + torch.tensor([3.1, -2.4, 5.7], dtype=torch.float64))).item())  # noqa: E501
    assert abs(e_rot - e0) < 1e-12

    ch4 = AtomState(torch.tensor([[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]], dtype=torch.float64), torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64))  # noqa: E501
    assert float(pot_gb.energy(ch4).item()) > float(pot_vac.energy(ch4).item())
    assert float(pot_gb.energy(st_f).item()) < float(pot_vac.energy(st_f).item())


def _water_grid_box(n_side: int) -> AtomState:
    box_l = n_side * 3.1
    oh, ang = 0.9572, math.radians(104.52)
    h1 = torch.tensor([oh, 0.0, 0.0], dtype=torch.float64)
    h2 = torch.tensor([oh * math.cos(ang), oh * math.sin(ang), 0.0], dtype=torch.float64)
    g = torch.Generator().manual_seed(42)
    pos, sp, ch, mids = [], [], [], []
    idx = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                o = torch.tensor([(ix + 0.5) * 3.1, (iy + 0.5) * 3.1, (iz + 0.5) * 3.1], dtype=torch.float64) + 0.1 * torch.randn(3, generator=g, dtype=torch.float64)  # noqa: E501
                pos.extend([o, o + h1, o + h2]); sp.extend([8, 1, 1]); ch.extend([-0.834, 0.417, 0.417]); mids.extend([idx, idx, idx])  # noqa: E501,E702
                idx += 1
    return AtomState(torch.stack(pos), torch.tensor(sp), torch.tensor(ch, dtype=torch.float64), torch.eye(3, dtype=torch.float64) * box_l, (True, True, True), 0.0, mol_ids=torch.tensor(mids))  # noqa: E501


def test_subgraph_mlmm_fd_speedup_and_rust_triclinic_parity() -> None:
    """Verify O(N_QM) subgraph ML/MM FD < 1e-7 eV/A, speedup on N>=1000 & Rust triclinic < 1e-12."""
    ctr = torch.tensor([0, 1, 2], dtype=torch.int64)
    st_small = _water_grid_box(4)  # 64 waters = 192 atoms (triggers halo subgraph)
    buf_s = AdaptiveMLMMBuffer(QMBMDPotential(use_polarization=False), r_in=3.0, r_out=5.0)
    _, f_s = buf_s.energy_and_forces(st_small, ctr)
    fd_err = _fd_max_err(lambda s: buf_s.energy(s, ctr), st_small, f_s, [0, 1, 3, 21, 90, 150])
    assert fd_err < 1e-7, f"Subgraph ML/MM FD error {fd_err:.3e} >= 1e-7 eV/A"

    st_big = _water_grid_box(9)  # 729 waters = 2187 atoms (|H| < 0.6*N with r_halo=8.5 A)
    pot_full = QMBMDPotential(use_polarization=True)
    buf_b = AdaptiveMLMMBuffer(pot_full, r_in=3.0, r_out=5.0)
    pot_full.energy_and_forces(st_big)
    buf_b.energy_and_forces(st_big, ctr)
    t0 = time.perf_counter(); pot_full.energy_and_forces(st_big); t_full = time.perf_counter() - t0  # noqa: E702
    t0 = time.perf_counter(); buf_b.energy_and_forces(st_big, ctr); t_buf = time.perf_counter() - t0  # noqa: E702
    assert t_buf < t_full, f"Expected subgraph ML/MM ({t_buf:.3f}s) faster than full QM ({t_full:.3f}s)"  # noqa: E501

    if rust_backend_available():
        cell = torch.tensor([[13.2, 0.0, 0.0], [2.4, 12.6, 0.0], [1.1, 1.8, 12.9]], dtype=torch.float64)  # noqa: E501
        g = torch.Generator().manual_seed(7)
        pos_np = (torch.rand((96, 3), generator=g, dtype=torch.float64) @ cell).numpy()
        cell_np = cell.numpy()
        r_ip, r_ix, r_dp, r_ds = build_pbc_neighbors_csr(pos_np, cell_np, (True, True, True), 4.8, force_python=False)  # noqa: E501
        p_ip, p_ix, p_dp, p_ds = build_pbc_neighbors_csr(pos_np, cell_np, (True, True, True), 4.8, force_python=True)  # noqa: E501
        assert (r_ip == p_ip).all() and (r_ix == p_ix).all()
        assert float(abs(r_dp - p_dp).max()) < 1e-12
        assert float(abs(r_ds - p_ds).max()) < 1e-12
