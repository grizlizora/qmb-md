"""Offline unit tests for Psi4 S22 safe AST parser and zero-shot evaluator (W9-4)."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.periodic_table import SYMBOL_TO_Z
from qmb_md.s22_runner import EV_TO_KCAL, evaluate_s22, parse_psi4_s22

_MINI_PSI4_S22 = '''
import qcdb
raise RuntimeError("parse_psi4_s22 MUST NEVER call exec()")

dbse = 'S22'
BIND_S22B = {}
BIND_S22B['%s-%s' % (dbse, 2)] = -4.989
BIND_S22B['%s-%s' % (dbse, 8)] = -0.527
BIND_S22B['%s-%s' % (dbse, 16)] = -1.496
BIND = BIND_S22B

TAGL = {}
TAGL['%s-%s-dimer' % (dbse, 2)] = 'Water Dimer'
TAGL['%s-%s-dimer' % (dbse, 8)] = 'Methane Dimer'
TAGL['%s-%s-dimer' % (dbse, 16)] = 'Ethene-Ethine Complex'

GEOS = {}
GEOS['%s-%s-dimer' % (dbse, '2')] = qcdb.Molecule("""
0 1
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
--
0 1
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561
units angstrom
""")

GEOS['%s-%s-dimer' % (dbse, '8')] = qcdb.Molecule("""
0 1
C   0.000000   0.000000  -1.860000
H   0.000000   0.000000  -0.770000
H   1.028000   0.000000  -2.223000
H  -0.514000   0.890000  -2.223000
H  -0.514000  -0.890000  -2.223000
--
0 1
C   0.000000   0.000000   1.860000
H   0.000000   0.000000   0.770000
H  -1.028000   0.000000   2.223000
H   0.514000  -0.890000   2.223000
H   0.514000   0.890000   2.223000
units angstrom
""")

GEOS['%s-%s-dimer' % (dbse, '16')] = qcdb.Molecule("""
0 1
C  -1.500000   0.000000   0.665000
C  -1.500000   0.000000  -0.665000
H  -1.500000   0.923000   1.232000
H  -1.500000  -0.923000   1.232000
H  -1.500000   0.923000  -1.232000
H  -1.500000  -0.923000  -1.232000
--
0 1
C   2.600000   0.000000   0.000000
C   3.803000   0.000000   0.000000
H   1.538000   0.000000   0.000000
H   4.865000   0.000000   0.000000
units angstrom
""")
'''


def test_parse_psi4_s22_safe_ast_no_exec(tmp_path: Path) -> None:
    """Safely parse Psi4 S22.py via AST without ever invoking exec()."""
    f = tmp_path / "S22.py"
    f.write_text(_MINI_PSI4_S22, encoding="utf-8")
    entries = parse_psi4_s22(f)
    assert [e.index for e in entries] == [2, 8, 16]
    assert [e.subset for e in entries] == ["H-bonded", "Dispersion", "Mixed"]
    assert [e.name for e in entries] == ["Water Dimer", "Methane Dimer", "Ethene-Ethine Complex"]
    assert [len(e.symbols) for e in entries] == [6, 10, 10]
    assert [e.split_idx for e in entries] == [3, 5, 6]
    assert abs(entries[0].ref_kcal - (-4.989)) < 1e-12
    assert abs(entries[1].ref_kcal - (-0.527)) < 1e-12
    assert abs(entries[2].ref_kcal - (-1.496)) < 1e-12
    assert entries[0].coords_ang.shape == (6, 3)


def test_evaluate_s22_zero_shot_exact_interaction_and_determinism(tmp_path: Path) -> None:
    """Verify zero-shot exact vacuum interaction energy, determinism, and finite metrics."""
    f = tmp_path / "S22.py"
    f.write_text(_MINI_PSI4_S22, encoding="utf-8")
    entries = parse_psi4_s22(f)
    pot = QMBMDPotential(use_polarization=True)
    rep1 = evaluate_s22(entries, pot)
    rep2 = evaluate_s22(entries, pot)

    assert rep1.zero_posthoc_offset is True
    assert rep1.zero_shot_no_s22_training is True
    assert rep1.n_dimers == 3
    for r1, r2 in zip(rep1.results, rep2.results, strict=True):
        assert r1.qmb_md_kcal == r2.qmb_md_kcal
        assert r1.err_kcal == r2.err_kcal

    for e, r in zip(entries, rep1.results, strict=True):
        pos = torch.tensor(e.coords_ang, dtype=torch.float64)
        sp = torch.tensor([SYMBOL_TO_Z[s.upper()] for s in e.symbols], dtype=torch.long)
        with torch.no_grad():
            e_ab = float(pot.energy(AtomState(pos, sp), allow_holographic=False).item())
            e_a = float(pot.energy(AtomState(pos[: e.split_idx], sp[: e.split_idx]), allow_holographic=False).item())  # noqa: E501
            e_b = float(pot.energy(AtomState(pos[e.split_idx :], sp[e.split_idx :]), allow_holographic=False).item())  # noqa: E501
        manual = (e_ab - e_a - e_b) * EV_TO_KCAL
        assert abs(r.qmb_md_kcal - manual) < 1e-10

    assert all(
        math.isfinite(v)
        for v in (rep1.mae_kcal, rep1.rmse_kcal, rep1.bias_kcal, rep1.pearson_r, rep1.spearman_rho)
    )
    assert set(rep1.subset_mae_kcal.keys()) == {"H-bonded", "Dispersion", "Mixed"}
    assert set(rep1.subset_rmse_kcal.keys()) == {"H-bonded", "Dispersion", "Mixed"}
