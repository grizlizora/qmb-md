"""Regression tests for Rust math guards, Hodge cycles, tunneling, and online controls."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md import (
    LandauSchmittGate,
    OustaloupFractionalFilter,
    SignedSecantRelaxer,
    _rust_core,
    barrier_safe_affine_merge,
    binary_context_mi,
    citardauq_quartic_tunnel,
    crn_slq_logdet,
    hodge_decompose_cycle,
    nis_joseph_variance_update,
    quartic_bessel_minorant,
    solve_ess_beta,
    tangential_dpp_forces,
)
from qmb_md.nullspace_adapter import CoWFastLinear


def test_rust_math_guards_and_parallel_mm_determinism() -> None:
    for x in (-2.5, -0.5, 0.0, 0.7, 2.1, 2.5, 4.0):
        assert abs(_rust_core.rust_erfc_exact(x) - math.erfc(x)) < 1e-14
    assert _rust_core.rust_sdd_lower_eigenbound([5.0, 4.0], [1.0, 1.5], [1.0, 1.0]) > 2.4
    assert _rust_core.rust_sdd_lower_eigenbound([1.0, 1.0], [3.5, 3.5], [1.0, 1.0]) < 0.0
    assert _rust_core.rust_ep3_collapse_ratio([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]) < 1e-8  # noqa: E501
    assert _rust_core.rust_ep3_collapse_ratio([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]) > 0.5  # noqa: E501

    # Parallel mm_kernel (>= 5000 edges): 150 waters (450 atoms) in 16 A box, r_cut = 8.0 A
    rng = np.random.default_rng(2026)
    n_mol = 150
    pos = np.zeros((n_mol * 3, 3), dtype=np.float64)
    q = np.zeros(n_mol * 3, dtype=np.float64)
    sp = np.zeros(n_mol * 3, dtype=np.uint32)
    mol_ids = np.zeros(n_mol * 3, dtype=np.uint32)
    for m in range(n_mol):
        ix, iy, iz = m % 6, (m // 6) % 5, m // 30
        o = np.array([ix * 2.6, iy * 3.1, iz * 3.1]) + rng.uniform(-0.15, 0.15, 3)
        pos[3 * m], pos[3 * m + 1], pos[3 * m + 2] = o, o + [0.96, 0.0, 0.0], o + [-0.24, 0.93, 0.0]
        q[3 * m : 3 * m + 3] = [-0.834, 0.417, 0.417]
        sp[3 * m : 3 * m + 3] = [8, 1, 1]
        mol_ids[3 * m : 3 * m + 3] = m
    cell = np.diag([16.0, 16.0, 16.0]).astype(np.float64)
    args = (pos.tobytes(), cell.tobytes(), (True, True, True), 8.0, q.tobytes(), sp.tobytes(), mol_ids.tobytes(), True, b"", b"", b"")  # noqa: E501
    e1, f1_b = _rust_core.py_classical_mm_nonbonded(*args)
    e2, f2_b = _rust_core.py_classical_mm_nonbonded(*args)
    f1 = np.frombuffer(f1_b, dtype=np.float64).reshape(-1, 3)
    assert e1 == e2 and f1_b == f2_b and math.isfinite(e1)
    assert float(np.max(np.abs(f1.sum(axis=0)))) < 1e-11


def test_hodge_cycle_crn_slq_and_quartic_anharmonic() -> None:
    f_edge = np.array([2.1, -1.4, -0.3], dtype=np.float64)  # closure error = +0.4
    v_edge = np.array([0.04, 0.09, 0.01], dtype=np.float64)
    f_g, f_h, h1 = hodge_decompose_cycle(f_edge, v_edge)
    assert abs(float(np.sum(f_g))) < 1e-12 and h1 > 0.1
    assert abs(float(np.sum((1.0 / v_edge) * f_g * f_h))) < 1e-12

    gen = torch.Generator().manual_seed(42)
    b = torch.randn((48, 48), generator=gen, dtype=torch.float64) / math.sqrt(48.0)
    a_spd = b.T @ b + 0.5 * torch.eye(48, dtype=torch.float64)
    exact = float(torch.linalg.slogdet(torch.eye(48, dtype=torch.float64) + a_spd)[1].item())
    est1 = crn_slq_logdet(lambda v: a_spd @ v, 48, n_probes=24, lanczos_steps=16, alpha=1.0, seed=7)
    est2 = crn_slq_logdet(lambda v: a_spd @ v, 48, n_probes=24, lanczos_steps=16, alpha=1.0, seed=7)
    assert est1 == est2 and abs(est1 - exact) / max(abs(exact), 1e-9) < 0.08

    f_pos = quartic_bessel_minorant(2.0, 0.5, beta=1.5)
    f_dw = quartic_bessel_minorant(-2.0, 0.5, beta=1.5)
    assert math.isfinite(f_pos) and math.isfinite(f_dw) and f_dw < f_pos


def test_barrier_tunneling_ess_dpp_and_affine_merge() -> None:
    def dw(x: torch.Tensor) -> tuple[float, torch.Tensor]:
        xv = float(x[0].item())
        return xv**4 - 2.0 * xv**2 + 0.1 * xv, torch.tensor([4.0 * xv**3 - 4.0 * xv + 0.1], dtype=torch.float64)  # noqa: E501

    res = citardauq_quartic_tunnel(dw, torch.tensor([-1.012], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))  # noqa: E501
    assert res["found"] == 1.0 and float(res["barrier_height"]) > 0.5  # type: ignore[arg-type]
    x_bar, x_well = res["x_barrier"], res["x_well"]
    assert isinstance(x_bar, torch.Tensor) and isinstance(x_well, torch.Tensor)
    assert abs(float(x_bar[0]) - 0.025) < 0.05 and abs(float(x_well[0]) - 0.987) < 0.05

    energies = torch.tensor([0.0, 0.2, 0.8, 3.0, 8.0, 12.0, 20.0, 30.0], dtype=torch.float64)
    beta, w, ess = solve_ess_beta(energies, min_ess_ratio=0.5, max_beta=100.0)
    assert beta > 0.0 and abs(float(w.sum().item()) - 1.0) < 1e-12 and ess >= math.sqrt(8.0)

    gen = torch.Generator().manual_seed(11)
    coords = torch.randn((8, 5), generator=gen, dtype=torch.float64)
    f_dpp = tangential_dpp_forces(coords, w)
    x_bar_c = (w.unsqueeze(-1) * coords).sum(dim=0, keepdim=True)
    u = (coords - x_bar_c) / (coords - x_bar_c).norm(dim=-1, keepdim=True).clamp_min(1e-12)
    assert float((f_dpp * u).sum(dim=-1).abs().max().item()) < 1e-10

    two_wells = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [2.2, 0.0]], dtype=torch.float64)
    two_e = torch.tensor([-5.0, 4.0, 5.0], dtype=torch.float64)
    merged = barrier_safe_affine_merge(two_wells, two_e)
    assert float((merged - two_wells[0]).norm().item()) < 0.5


def test_relaxer_filters_and_cow_proportional_contraction() -> None:
    def steep_lj_quartic(x: torch.Tensor) -> tuple[float, torch.Tensor]:
        r2 = float(x.square().sum().item())
        r = math.sqrt(max(r2, 1e-12))
        e = (1.0 / (r**12) - 2.0 / (r**6)) + 0.1 * (r - 1.0) ** 4
        de_dr = -12.0 / (r**13) + 12.0 / (r**7) + 0.4 * (r - 1.0) ** 3
        return e, (de_dr / r) * x

    x0 = torch.tensor([0.85, 0.0, 0.0], dtype=torch.float64)
    e0, _ = steep_lj_quartic(x0)
    xf, ef, iters = SignedSecantRelaxer(memory=6, max_step=0.25).minimize(steep_lj_quartic, x0, steps=40)  # noqa: E501
    assert iters > 0 and math.isfinite(ef) and ef < e0 and abs(float(xf.norm().item()) - 1.0) < 1e-3

    flt = OustaloupFractionalFilter(alpha=0.5, order=4, dt=0.1)
    vals = [flt.step(math.sin(0.2 * t)) for t in range(200)]
    assert all(math.isfinite(v) for v in vals)

    gate = LandauSchmittGate()
    for t in range(12): gate.step(0.4 if (t % 2 == 0) else -0.4, 0.0)  # noqa: E701
    assert gate.step(3.0, 0.0) is True and gate.step(0.0, 0.0) is True
    assert gate.step(-4.0, 0.0) is False and gate.step(0.0, 0.0) is False

    rng = np.random.default_rng(7)
    ind_rec = [(int(rng.integers(0, 2)), int(rng.integers(0, 2))) for _ in range(400)]
    cor_rec = [(c, c) for c in rng.integers(0, 2, size=400)]
    assert binary_context_mi(ind_rec) < 0.05 and binary_context_mi(cor_rec) > 0.3

    p_lo = nis_joseph_variance_update(1.0, 1.0, 0.25, innovation_sq=0.1)
    p_hi = nis_joseph_variance_update(1.0, 1.0, 0.25, innovation_sq=40.0)
    assert p_hi > p_lo > 0.0

    # CoWFastLinear proportional contraction rescues slightly over-drifting step
    gen = torch.Generator().manual_seed(5)
    layer = CoWFastLinear(4, 1, rank=4, tau_gate=0.05, seed=5)
    ax = torch.randn((8, 4), generator=gen, dtype=torch.float64)
    ay = layer.base(ax).detach() + 0.05
    layer.record_anchor(ax, ay, max_size=8)
    lx = torch.randn((6, 4), generator=gen, dtype=torch.float64) + 1.0
    ly = layer.base(lx).detach() + 2.0
    l0 = float(torch.nn.functional.mse_loss(layer.base(lx), ly).item())
    l1, rolled = layer.guarded_adapt_step(lx, ly, surprise=0.5, lr=1.5, max_anchor_drift=1.05, mu_nullspace=0.01)  # noqa: E501
    assert not rolled and l1 < l0 and float(layer.fast_b.abs().max().item()) > 0.0
