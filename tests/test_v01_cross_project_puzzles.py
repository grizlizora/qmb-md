"""Regression tests for MondrianHTACI, spectral guards, WFR sheaf & online diagnostics."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md import (
    FastQuantumRing,
    MondrianHTACI,
    RobustWindowStats,
    SheafLaplacianFuser,
    SprtChannelMonitor,
    detect_residual_confounder,
    log_iqr_stats,
    pac_bayes_bound,
    qr_orthonormalize_weighted,
    qr_project_weighted,
    wfr_4d_distance,
)
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.cow_anchor import project_nullspace_grad
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_dimer
from qmb_md.governors import QarziteRadiusGovernor
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.md_driver import QMBMDDriver
from qmb_md.quorum_replicas import QuorumReplicaEnsemble, ReplicaSlot
from qmb_md.ti_bar import estimate_dg_4d_ti_bar


def test_mondrian_ht_aci_strata_ess_log_iqr_and_governor() -> None:
    aci = MondrianHTACI(alpha_target=0.10, gamma_base=0.08, log_iqr_norm=True)
    w_s = [0.01 * (i + 1) for i in range(20)]
    m_s = [0.20 * (i + 1) for i in range(20)]
    aci.add_scores("water", w_s); aci.add_scores("metal", m_s)  # noqa: E702
    assert aci.quantile("metal") > 10.0 * aci.quantile("water")
    c = 17.5
    assert abs(log_iqr_stats(w_s)[1] - log_iqr_stats([c * s for s in w_s])[1]) < 1e-12
    aci_s = MondrianHTACI(alpha_target=0.10, gamma_base=0.08, log_iqr_norm=True)
    aci_s.add_scores("water", [c * s for s in w_s])
    assert abs(aci.normalize_score(0.15, "water") - aci_s.normalize_score(0.15 * c, "water")) < 1e-12  # noqa: E501
    assert abs(aci.normalized_quantile("water") - aci_s.normalized_quantile("water")) < 1e-12
    aci_ht = MondrianHTACI(alpha_target=0.20, gamma_base=0.04, ess_window=20)
    aci_biased = MondrianHTACI(alpha_target=0.20, gamma_base=0.04, ess_window=20)
    a_warm = 0.20
    for t in range(200):
        obs, err_t = (t % 4 == 0), (t % 4 == 0) and ((t // 4) % 5 == 0)
        aci_ht.update("organic", 0.1, observed=obs, propensity=0.25, err=err_t)
        aci_biased.update("organic", 0.1, observed=obs, propensity=1.0, err=err_t)
        if t == 19:
            a_warm = aci_ht.alpha("organic")
    assert abs(aci_ht.alpha("organic") - a_warm) < 1e-12 and aci_biased.alpha("organic") > 0.50
    aci_e = MondrianHTACI(alpha_target=0.05, gamma_base=0.08, ess_window=20)
    aci_e.add_scores("hbond", w_s)
    for step in range(20):
        aci_e.update("hbond", 0.05, observed=(step % 4 == 0), propensity=0.25)
    assert 0.1 < aci_e.ess_ratio("hbond") < 0.4 and 0.008 <= aci_e.step_size("hbond") < 0.08
    gov = QarziteRadiusGovernor(mondrian_aci=aci)
    r_in, r_out = gov.update(0.50, 1.0, 4.0, stratum="water", observed=True, propensity=0.5)
    assert r_out > r_in >= gov.r_min and aci.alpha("water") < 0.10


def test_spectral_confounder_pac_bayes_and_weighted_dgks_qr() -> None:
    gen = torch.Generator().manual_seed(7)
    noise = torch.randn((320, 16), generator=gen, dtype=torch.float64)
    assert not detect_residual_confounder(noise, margin=1.25).detected
    u_true = torch.randn(16, generator=gen, dtype=torch.float64)
    u_true = u_true / u_true.norm()
    planted = noise + 3.0 * (torch.randn((320, 1), generator=gen, dtype=torch.float64) @ u_true.unsqueeze(0))  # noqa: E501
    rep = detect_residual_confounder(planted, margin=1.25)
    assert rep.detected and rep.spike_ratio > 1.25 and abs(float(torch.dot(rep.v0, u_true).item())) > 0.95  # noqa: E501
    b1, b2, b3 = pac_bayes_bound(0.1, 2.0, 200), pac_bayes_bound(0.1, 5.0, 200), pac_bayes_bound(0.1, 2.0, 800)  # noqa: E501
    assert b2 > b1 > 0.1 and b1 > b3 > 0.1
    m, k = 12, 4
    w = torch.linspace(0.5, 4.0, m, dtype=torch.float64)
    u_b, _, _ = torch.linalg.svd(torch.randn((m, k), generator=gen, dtype=torch.float64), full_matrices=False)  # noqa: E501
    basis = u_b * torch.tensor([1.0, 1e-2, 1e-4, 1e-6], dtype=torch.float64)
    q = qr_orthonormalize_weighted(basis, weights=w, tol=1e-12)
    assert float((q.T @ (w.unsqueeze(-1) * q) - torch.eye(k, dtype=torch.float64)).abs().max()) < 1e-12  # noqa: E501
    y_in = basis @ torch.tensor([1.0, -2.0, 3.0, 4.0], dtype=torch.float64)
    assert float((qr_project_weighted(basis, y_in, weights=w, tol=1e-12) - y_in).abs().max()) < 1e-11  # noqa: E501
    y_any = torch.randn(m, generator=gen, dtype=torch.float64)
    p_any = qr_project_weighted(basis, y_any, weights=w, tol=1e-12)
    assert float((basis.T @ (w * (y_any - p_any))).abs().max()) < 1e-11
    assert float((basis.T @ project_nullspace_grad(y_any, basis.T, weights=w)).abs().max()) < 1e-11


def test_wfr_4d_distance_and_sheaf_laplacian_quorum_hooks() -> None:
    x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.2]], dtype=torch.float64)
    y = torch.tensor([[0.4, 0.2, 0.0, 0.1], [1.3, -0.1, 0.2, 0.3]], dtype=torch.float64)
    mx, my = torch.tensor([1.0, 0.7], dtype=torch.float64), torch.tensor([0.9, 1.4], dtype=torch.float64)  # noqa: E501
    assert wfr_4d_distance(x, mx, x, mx) == 0.0
    d_ab, d_ba = wfr_4d_distance(x, mx, y, my), wfr_4d_distance(y, my, x, mx)
    assert abs(d_ab - d_ba) < 1e-12 and d_ab > 0.05 and wfr_4d_distance(x, mx, x, 2.0 * mx) > 0.1
    fuser = SheafLaplacianFuser()
    clean = fuser.fuse([10.0, 10.1, 9.9, 10.0])
    assert clean.quorum_ok and abs(clean.fused - 10.0) < 1e-12 and clean.sheaf_energy >= 0.0
    corrupt = fuser.fuse([10.0, 10.05, 9.95, 10.02, float("nan"), 999.0])
    assert corrupt.quorum_ok and corrupt.quarantined_indices == (4, 5)
    split = fuser.fuse([10.0, 10.0, 20.0, 20.0])
    assert not split.quorum_ok and split.sheaf_energy > 0.0
    st = make_water_dimer(2.9)
    slots = [ReplicaSlot(st, torch.zeros_like(st.positions), 1.0, 0.0) for _ in range(3)]
    ens = QuorumReplicaEnsemble(
        slots, lambda s: float(s.positions[0, 0].item()),
        step_fn=lambda rep: (rep.state, rep.velocities), sheaf_fuser=fuser,
    )
    ens.run_cycle(n_md_steps=1, resample=False)
    assert ens.last_sheaf is not None and ens.last_sheaf.quorum_ok
    lifted = Lifted4DPotential(QMBMDPotential(), torch.tensor([0, 1, 2], dtype=torch.long), w_max=2.0)  # noqa: E501
    r0 = estimate_dg_4d_ti_bar(lifted, st, n_windows=3, steps_per_win=2, seed=11)
    r1 = estimate_dg_4d_ti_bar(lifted, st, n_windows=3, steps_per_win=2, seed=11, sheaf_fuser=fuser)
    assert abs(r0.dg_bar_kcal - r1.dg_bar_kcal) < 1e-12 and r1.sheaf_energy_max >= 0.0


def test_sprt_robust_stats_fast_quantum_ring_and_driver_hooks() -> None:
    rng = np.random.default_rng(123)
    rstats = RobustWindowStats(window=32)
    for x in rng.normal(0.0, 1.0, size=32):
        rstats.update(float(x))
    assert abs(rstats.z_score(0.2)) < 2.0 and rstats.z_score(12.0) > 8.0
    sprt = SprtChannelMonitor(mu_fault=1.5, sigma0=1.0, tau_sprt=8.0)
    for x in rng.normal(0.0, 0.25, size=50):
        assert not sprt.update(float(x))[1]
    assert any(sprt.update(2.0)[1] for _ in range(15))
    sprt.reset()
    assert sprt.update(float("nan"))[1]
    ring_i, ring_c = FastQuantumRing(dim=4, window=64), FastQuantumRing(dim=4, window=64)
    for t in range(96):
        s_i = ring_i.update(rng.normal(0.0, 1.0, size=4))
        base = math.sin(0.15 * t)
        s_c = ring_c.update([base + 0.02 * float(rng.normal()) for _ in range(4)])
    assert s_i.s_col < 0.2 and s_i.chi_f >= 0.0 and 0.0 <= s_i.pe_csd <= 1.0
    assert s_c.s_col > 0.6 and math.isfinite(s_c.pe_csd)
    st, c_idx = make_water_dimer(2.9), torch.tensor([0, 1, 2], dtype=torch.long)
    v0 = torch.zeros_like(st.positions)
    drv0 = QMBMDDriver(AdaptiveMLMMBuffer(QMBMDPotential(), r_in=3.5, r_out=5.5), c_idx, seed=5)
    drv1 = QMBMDDriver(
        AdaptiveMLMMBuffer(QMBMDPotential(), r_in=3.5, r_out=5.5), c_idx, seed=5,
        diagnostics=FastQuantumRing(dim=4, window=16), sprt=SprtChannelMonitor(1.0, 0.5),
    )
    _, _, rep0 = drv0.step(st, v0)
    _, _, rep1 = drv1.step(st, v0)
    assert abs(rep0.energy_total - rep1.energy_total) < 1e-12
    assert drv1.last_ring is not None and drv1.last_sprt is not None
