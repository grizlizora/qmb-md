"""Hardening regression tests for PDB/EXTXYZ/NPT/PCG/Topology/Guards."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from qmb_md.api import run_md
from qmb_md.checkpoint_io import load_potential_checkpoint, save_potential_checkpoint
from qmb_md.constants import KE_EV_ANG
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_dimer
from qmb_md.immune_guard import ThymusImmuneGuard
from qmb_md.io_formats import load_structure
from qmb_md.pol_helpers import solve_pol_matrix_free
from qmb_md.pol_pcg_py import pcg_pol_torch
from qmb_md.topology import infer_topology


def test_pdb_hetatm_triclinic_and_extxyz_edge_cases(tmp_path: Path) -> None:
    """Verify blank-col-77 HETATM, triclinic CRYST1 & compact EXTXYZ pbc='FFF'/Properties."""
    pdb_p = tmp_path / "triclinic_lig.pdb"
    pdb_p.write_text(
        "\n".join([
            "CRYST1   10.000   11.000   12.000  80.00  85.00  75.00 P 1           1",
            "HETATM    1  OG  LIG A   1       1.000   1.000   1.000  1.00  0.00",
            "HETATM    2  SG  LIG A   1       3.000   1.000   1.000  1.00  0.00",
            "HETATM    3  HG1 LIG A   1       1.000   2.000   1.000  1.00  0.00",
            "HETATM    4  CD1 LIG A   1       5.000   1.000   1.000  1.00  0.00",
            "HETATM    5  NE2 LIG A   1       7.000   1.000   1.000  1.00  0.00",
            "HETATM    6 ZN   LIG A   2       9.000   1.000   1.000  1.00  0.00",
            "END",
        ]) + "\n",
        encoding="utf-8",
    )
    st = load_structure(pdb_p)
    assert st.species.tolist() == [8, 16, 1, 6, 7, 30]
    assert st.cell is not None and st.pbc == (True, True, True)
    va, vb, vc = st.cell[0], st.cell[1], st.cell[2]
    assert abs(float(va.norm().item()) - 10.0) < 1e-9
    assert abs(float(vb.norm().item()) - 11.0) < 1e-9
    assert abs(float(vc.norm().item()) - 12.0) < 1e-9
    ang = lambda u, w: math.degrees(math.acos(float((u * w).sum() / (u.norm() * w.norm()))))  # noqa: E731
    assert abs(ang(vb, vc) - 80.0) < 1e-6 and abs(ang(va, vc) - 85.0) < 1e-6 and abs(ang(va, vb) - 75.0) < 1e-6  # noqa: E501

    ex_p = tmp_path / "compact.extxyz"
    ex_p.write_text(
        "\n".join([
            "2",
            'Properties=pos:R:3:species:S:1 pbc="FFF"',
            "0.0 0.0 0.0 O",
            "0.96 0.0 0.0 H",
        ]) + "\n",
        encoding="utf-8",
    )
    st_ex = load_structure(ex_p)
    assert st_ex.pbc == (False, False, False) and st_ex.species.tolist() == [8, 1]
    assert float((st_ex.positions[1] - torch.tensor([0.96, 0.0, 0.0], dtype=torch.float64)).abs().max().item()) < 1e-12  # noqa: E501

    # Exact all_water_3: H2O dimer is True, 3-atom CO2 is False
    co2 = AtomState(
        torch.tensor([[0.0, 0.0, 0.0], [-1.16, 0.0, 0.0], [1.16, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([6, 8, 8], dtype=torch.int64),
    )
    assert infer_topology(make_water_dimer()).all_water_3 is True
    assert infer_topology(co2).all_water_3 is False


def test_npt_md_pcg_torch_parity_and_checkpoint_guards(tmp_path: Path) -> None:
    """Verify run_md NPT, direct pcg_pol_torch vs Rust parity, weights_only=True & immune guard."""
    dimer = make_water_dimer()
    st_pbc = AtomState(
        dimer.positions + 3.0, dimer.species,
        cell=torch.eye(3, dtype=torch.float64) * 10.0, pbc=(True, True, True),
    )
    rep = run_md(st_pbc, ensemble="npt", steps=2, dt_fs=0.25, temperature_k=300.0, seed=2026)
    assert rep.ensemble == "npt" and rep.steps == 2 and rep.mean_pressure_bar is not None
    assert math.isfinite(rep.mean_pressure_bar) and math.isfinite(rep.final_energy_ev)

    # Direct pcg_pol_torch vs Rust solve_pol_matrix_free parity (< 1e-9)
    pot = QMBMDPotential(use_polarization=True)
    tp = infer_topology(dimer)
    sr = pot.short_range(dimer, topo=tp)
    kern = pot.long_range.build_kernel(dimer, sr.dipoles_perm, sr.quads_perm, sr.alpha_eff, topo=tp)
    n, nb = dimer.n_atoms, int(tp.bonds.shape[0])
    bw = torch.ones(nb, dtype=torch.float64)
    eta = torch.full((n,), 13.0, dtype=torch.float64)
    inv_a = 1.0 / sr.alpha_eff.detach().clamp_min(0.1)
    sw = torch.ones(n, dtype=torch.float64)
    rhs = torch.linspace(-0.5, 0.5, nb + 3 * n, dtype=torch.float64)
    s_u = kern.src; d_v = kern.dst  # noqa: E702
    je = torch.full((s_u.numel(),), 0.1, dtype=torch.float64)
    ce = torch.full((s_u.numel(),), 0.05, dtype=torch.float64)
    ct = torch.full((s_u.numel(),), 0.02, dtype=torch.float64)
    x_ru, it_ru = solve_pol_matrix_free(n, tp, bw, eta, inv_a, sw, s_u, d_v, je, ce, ct, kern.disp, None, 0.5, KE_EV_ANG, rhs)  # noqa: E501
    x_py, it_py = pcg_pol_torch(n, tp, bw, eta, inv_a, sw, s_u, d_v, je, ce, ct, kern.disp, None, 0.5, KE_EV_ANG, rhs, 96, 1e-10)  # noqa: E501
    assert it_ru > 0 and it_py > 0 and float((x_ru - x_py).abs().max().item()) < 1e-9

    # weights_only=True checkpoint round-trip & ThymusImmuneGuard buffer persistence
    ckpt = tmp_path / "safe.pt"
    save_potential_checkpoint(pot, ckpt)
    meta = load_potential_checkpoint(QMBMDPotential(use_polarization=True), ckpt)
    assert meta["zero_posthoc_offset"] is True
    ig = ThymusImmuneGuard()
    assert float(ig.soft_wall_energy(sr.inv16).item()) == 0.0
    ig.fit_descriptors(sr.inv16.detach())
    ig2 = ThymusImmuneGuard()
    ig2.load_state_dict(ig.state_dict())
    assert ig2._fitted is True and abs(ig2.tau_self - ig.tau_self) < 1e-12
