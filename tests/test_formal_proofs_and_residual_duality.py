"""Tests for v0.2.0 formal proofs (SymPy + Z3) and invariant-residual entropy duality."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import torch

from qmb_md.formal_verify import run_formal_verification
from qmb_md.invariant_residual import InvariantResidualDuality
from qmb_md.nullspace_adapter import CoWFastLinear


def test_formal_verification_sympy_and_z3() -> None:
    """Verify 9/9 exact SymPy proofs and 9/9 Z3 SMT-LIB2 unsat proofs when z3 is on PATH."""
    rep = run_formal_verification()
    assert rep.sympy_proofs_passed == 9
    assert rep.sympy_total == 9
    assert rep.all_theorems_proved is True
    assert rep.lean_available == (shutil.which("lean") is not None)
    if shutil.which("z3") is not None:
        assert rep.z3_available is True
        assert rep.z3_proofs_passed == 9
        assert rep.z3_total == 9
    else:
        assert rep.z3_available is False
        assert rep.z3_proofs_passed == 0


def test_invariant_residual_duality_exact_orthogonality_and_entropy_chain_rule() -> None:
    """Verify SVD nullspace split, zero leakage, Schur entropy chain rule & determinism."""
    layer = CoWFastLinear(in_features=12, out_features=1, rank=8, seed=7)
    gen = torch.Generator(device="cpu").manual_seed(11)
    x_anc = torch.randn((4, 12), generator=gen, dtype=torch.float64)
    y_anc = torch.zeros((4, 1), dtype=torch.float64)
    layer.record_anchor(x_anc, y_anc)
    with torch.no_grad():
        h_anc = layer._hidden(x_anc)

    duality = InvariantResidualDuality(h_anc)
    assert duality.d_total == 8
    assert duality.d_inv + duality.d_res == duality.d_total
    assert duality.d_inv > 0 and duality.d_res > 0

    delta = torch.randn(duality.d_total, generator=gen, dtype=torch.float64)
    d_inv, d_res = duality.decompose(delta)
    assert abs(float((d_inv @ d_res).item())) < 1e-12
    assert float(torch.linalg.norm(d_inv + d_res - delta).item()) < 1e-12

    b_mat = torch.randn((duality.d_total, duality.d_total), generator=gen, dtype=torch.float64)
    cov = b_mat @ b_mat.T + 0.1 * torch.eye(duality.d_total, dtype=torch.float64)
    # Confirm covariance is genuinely correlated (non-diagonal).
    off_diag = cov - torch.diag(torch.diag(cov))
    assert float(off_diag.abs().max().item()) > 1e-2

    report = duality.entropy_budget(cov, delta_probe=delta)
    assert report.d_inv + report.d_res == report.d_total
    assert report.leakage_norm < 1e-12
    assert report.chain_rule_error_nats < 1e-10

    s1 = duality.sample_residual_perturbation(n_samples=4, scale=0.05, seed=2026)
    s2 = duality.sample_residual_perturbation(n_samples=4, scale=0.05, seed=2026)
    assert torch.equal(s1, s2)
    assert float(torch.linalg.norm(h_anc @ s1.T).item()) < 1e-12


def test_cli_verify_formal_json() -> None:
    """Verify `python -m qmb_md.cli verify-formal --json` exits 0 with valid JSON report."""
    proc = subprocess.run(
        [sys.executable, "-m", "qmb_md.cli", "verify-formal", "--json"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(proc.stdout)
    assert data["all_theorems_proved"] is True
    assert data["sympy_proofs_passed"] == 9
    assert data["sympy_total"] == 9
    assert data["z3_available"] == (shutil.which("z3") is not None)
    if data["z3_available"]:
        assert data["z3_proofs_passed"] == 9
