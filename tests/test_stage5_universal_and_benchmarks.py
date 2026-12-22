"""Stage 5 tests: Z=1..118 periodic table, torsions/1-4+ FD, PBC solvation & industry suite."""

from __future__ import annotations

from pathlib import Path

import torch

from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.host_guest_fixtures import build_methylammonium
from qmb_md.industry_benchmarks import load_xyz_or_pdb, run_industry_suite
from qmb_md.pbc_solvation import min_solute_solvent_dist_pbc, solvate_in_pbc_box
from qmb_md.periodic_table import (
    alpha0_ang3,
    c6_ev_ang6,
    chi_ev,
    eta_ev,
    mass_amu,
    rcov_ang,
    rvdw_ang,
)
from qmb_md.topology import infer_topology

_POT = QMBMDPotential(use_polarization=True)


def test_periodic_table_multi_element_and_torsion_fd_forces() -> None:
    """Verify zero Carbon aliasing (Z=1..118), S-S/Zn-N/dihedral/improper inference & FD < 1e-6."""
    all_z = torch.arange(1, 119, dtype=torch.int64)
    for fn in (mass_amu, rcov_ang, chi_ev, eta_ev, alpha0_ang3, c6_ev_ang6, rvdw_ang):
        vals = fn(all_z)
        assert vals.shape == (118,) and bool(torch.isfinite(vals).all()) and float(vals.min()) > 0.0
    test_z = torch.tensor([16, 15, 9, 17, 35, 53, 11, 12, 30, 26], dtype=torch.int64)
    c_ref = torch.tensor([6], dtype=torch.int64)
    for fn in (mass_amu, rcov_ang, chi_ev, eta_ev, alpha0_ang3, c6_ev_ang6):
        cv = float(fn(c_ref).item())
        for z_i, v_i in zip(test_z.tolist(), fn(test_z).tolist(), strict=True):
            assert abs(v_i - cv) > 1e-3, f"Element Z={z_i} aliased to Carbon in {fn.__name__}"

    # Automatic S-S (2.05 A) & Zn-N (2.05 A) bond inference + sp2 improper & dihedral detection
    ss_pos = torch.tensor([[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], dtype=torch.float64)
    tp_ss = infer_topology(AtomState(ss_pos, torch.tensor([16, 16], dtype=torch.int64)))
    assert tp_ss.bonds.shape == (1, 2) and tp_ss.bonds[0].tolist() == [0, 1]
    nh3_p = torch.tensor([[0.0, 0.0, 0.0], [0.94, 0.0, 0.38], [-0.47, 0.81, 0.38], [-0.47, -0.81, 0.38]], dtype=torch.float64)  # noqa: E501
    tp_nh3 = infer_topology(AtomState(nh3_p, torch.tensor([7, 1, 1, 1], dtype=torch.int64)))
    assert tp_nh3.impropers is not None and tp_nh3.impropers.shape[0] == 0

    # Multi-element flexible molecule: Cl-C(=O)-N(H)-S(F)-Zn (9 atoms: C,N,O,S,F,Cl,Zn,H)
    # Has sp2 C(=O)N improper, sp2 N(C,S,H) improper, proper dihedrals, Zn-S & 1-4+ pairs
    pos = torch.tensor([
        [0.00, 0.00, 0.00],   # 0: C (sp2)
        [0.00, 1.24, 0.08],   # 1: O
        [-1.72, -0.30, 0.15], # 2: Cl
        [1.34, -0.25, -0.10], # 3: N (sp2)
        [1.60, -1.22, -0.22], # 4: H (polar N-H)
        [2.52, 0.85, 0.35],   # 5: S
        [2.25, 1.95, 1.42],   # 6: F
        [4.28, 0.35, -0.45],  # 7: Zn (bonded to S at 2.00 A, also check Zn-N)
        [4.55, -1.65, -0.25], # 8: N (Zn-N = 2.03 A)
    ], dtype=torch.float64)
    sp = torch.tensor([6, 8, 17, 7, 1, 16, 9, 30, 7], dtype=torch.int64)
    st_auto = AtomState(pos, sp)
    tp = infer_topology(st_auto)
    bset = {(int(u), int(v)) for u, v in tp.bonds.tolist()}
    assert (7, 8) in bset, f"Expected Zn-N bond inferred automatically, got {bset}"
    assert tp.dihedrals is not None and tp.dihedrals.shape[0] >= 6
    assert tp.impropers is not None and tp.impropers.shape[0] >= 2

    st = AtomState(pos, sp, mol_ids=tp.mol_ids, bonds=tp.bonds)
    _, f_auto = _POT.energy_and_forces(st)
    assert bool(torch.isfinite(f_auto).all())
    eps = 1e-6
    f_fd = torch.zeros_like(pos)
    with torch.no_grad():
        for i in range(pos.shape[0]):
            for d in range(3):
                p_p = pos.clone(); p_p[i, d] += eps  # noqa: E702
                p_m = pos.clone(); p_m[i, d] -= eps  # noqa: E702
                f_fd[i, d] = -(_POT.energy(st.with_positions(p_p)) - _POT.energy(st.with_positions(p_m))) / (2.0 * eps)  # noqa: E501
    err = float((f_auto - f_fd).abs().max().item())
    assert err < 1e-6, f"Multi-element torsion/1-4+ FD force mismatch: {err:.3e} eV/A"


def test_pbc_solvation_and_industry_sampl_bindingdb_casp_suite(tmp_path: Path) -> None:
    """Verify 3D-PBC solvation, XYZ/PDB I/O, and live SAMPL + BindingDB + CASP suite."""
    # 1. 3D-PBC solvation on CH3NH3+ (+1e)
    p_g, s_g, b_g = build_methylammonium((0.0, 0.0, 0.0))
    n_g = p_g.shape[0]
    q_g = torch.full((n_g,), 1.0 / float(n_g), dtype=torch.float64)
    sol = AtomState(
        p_g, s_g, charges=q_g, total_charge=1.0,
        mol_ids=torch.zeros(n_g, dtype=torch.int64), bonds=b_g,
    )
    box = solvate_in_pbc_box(sol, box_len=12.4, min_dist=2.6, sd_steps=1, seed=2026, pot=_POT)
    assert box.pbc == (True, True, True) and box.n_atoms > n_g + 30
    assert box.charges is not None and abs(float(box.charges.sum().item()) - 1.0) < 1e-12
    assert abs(box.total_charge - 1.0) < 1e-12
    assert min_solute_solvent_dist_pbc(box, n_g) >= 2.4
    e_box, f_box = _POT.energy_and_forces(box)
    assert bool(torch.isfinite(e_box)) and bool(torch.isfinite(f_box).all())

    # 2. XYZ & PDB round-trip parser (Z = 1..118)
    xyz_p = tmp_path / "mol.xyz"
    xyz_p.write_text(
        "4\nZn-S-F-Cl test\n"
        "Zn 0.000 0.000 0.000\nS  2.050 0.000 0.000\n"
        "F  2.550 1.450 0.000\nCl 2.550 -1.550 0.000\n",
        encoding="utf-8",
    )
    st_xyz = load_xyz_or_pdb(xyz_p)
    assert st_xyz.species.tolist() == [30, 16, 9, 17] and st_xyz.bonds is not None

    pdb_p = tmp_path / "mol.pdb"
    pdb_p.write_text(
        "CRYST1   12.000   12.000   12.000  90.00  90.00  90.00 P 1\n"
        "HETATM    1 ZN   LIG A   1       1.000   1.000   1.000  1.00  0.00          ZN\n"
        "HETATM    2  S1  LIG A   1       3.050   1.000   1.000  1.00  0.00           S\n"
        "END\n",
        encoding="utf-8",
    )
    st_pdb = load_xyz_or_pdb(pdb_p)
    assert st_pdb.species.tolist() == [30, 16] and st_pdb.pbc == (True, True, True)
    assert st_pdb.bonds is not None and st_pdb.bonds.shape[0] == 1

    pdb_blank = tmp_path / "blank_el.pdb"
    pdb_blank.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00\n"
        "ATOM      2  HG1 THR A   1       1.090   0.000   0.000  1.00  0.00\n"
        "HETATM    3 ZN   ZN  A   2       5.000   0.000   0.000  1.00  0.00\n"
        "END\n",
        encoding="utf-8",
    )
    assert load_xyz_or_pdb(pdb_blank).species.tolist() == [6, 1, 30]

    # 3. Full live industry suite (SAMPL, BindingDB, CASP) — zero post-hoc offsets
    rep = run_industry_suite(_POT, n_waters=4, n_windows=2, steps_per_win=1, seed=2026)
    assert rep.zero_posthoc_offset is True
    assert rep.sampl.cation_beats_neutral is True and rep.sampl.zero_posthoc_offset is True
    assert rep.bindingdb.zn_coordination_strong is True
    assert rep.bindingdb.zn_sulfonamide_de_kcal < -5.0
    assert rep.bindingdb.zn_sulfonamide_de_kcal < rep.bindingdb.zn_propane_de_kcal
    assert rep.casp.native_rank == 1
    assert rep.casp.native_energy_kcal < rep.casp.mean_decoy_energy_kcal
    assert rep.casp.energy_gap_kcal > 1.0
