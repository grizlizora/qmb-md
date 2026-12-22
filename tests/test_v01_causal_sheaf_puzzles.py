"""Regression tests for C1 ImmuneRegimeGate, mse_optimal_e_clip & AdaptiveKneeGovernor."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md import ImmuneRegimeGate, MondrianHTACI, mse_optimal_e_clip
from qmb_md.governors import AdaptiveKneeGovernor
from qmb_md.nullspace_adapter import CoWFastLinear


def test_immune_regime_gate_coreset_c1_and_state_dict() -> None:
    gen = torch.Generator().manual_seed(2026)
    d = 6
    # Dense 2-cluster anchors (N=120) -> compresses to < 32 prototypes
    c0 = torch.zeros(d, dtype=torch.float64)
    c1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    anc = torch.cat([
        c0 + 0.04 * torch.randn((60, d), generator=gen, dtype=torch.float64),
        c1 + 0.04 * torch.randn((60, d), generator=gen, dtype=torch.float64),
    ], dim=0)
    sup = torch.full((40, d), 4.0, dtype=torch.float64) + 0.1 * torch.randn((40, d), generator=gen, dtype=torch.float64)  # noqa: E501
    gate = ImmuneRegimeGate(d_in=d)
    assert gate.fit_self_boundary(anc, sup) and int(gate.n_anc.item()) < 32
    assert float(gate.alpha(anc).max().item()) == 0.0 and float(gate.alpha(sup).min().item()) > 0.5

    # Multimodal 40 distinct clusters -> auto-grows to > 24 prototypes with default novelty_tol=0.15
    centers = torch.zeros((40, d), dtype=torch.float64)
    for i in range(32):
        for bit in range(5):
            centers[i, bit] = 3.0 if ((i >> bit) & 1) else -3.0
    for i in range(8):
        centers[32 + i, i % 5] = 6.0 if (i < 5) else -6.0
    multi = torch.cat([
        centers[i : i + 1] + 0.05 * torch.randn((3, d), generator=gen, dtype=torch.float64)
        for i in range(40)
    ], dim=0)
    sup_far = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 7.0]], dtype=torch.float64).repeat(24, 1)
    sup_far = sup_far + 0.05 * torch.randn((24, d), generator=gen, dtype=torch.float64)
    gate_m = ImmuneRegimeGate(d_in=d, max_protos=128)
    assert gate_m.fit_self_boundary(multi, sup_far) and int(gate_m.n_anc.item()) > 24

    # C1 smoothstep central finite-difference gradient check (< 1e-7 in FP64)
    x_mid = (0.5 * c1 + 0.5 * torch.full((d,), 4.0, dtype=torch.float64)).unsqueeze(0)
    x_req = x_mid.clone().requires_grad_(True)
    val = gate.alpha(x_req).sum()
    g_auto = torch.autograd.grad(val, x_req)[0].squeeze(0)
    eps = 1e-6
    g_fd = torch.zeros(d, dtype=torch.float64)
    for j in range(d):
        xp, xm = x_mid.clone(), x_mid.clone()
        xp[0, j] += eps; xm[0, j] -= eps  # noqa: E702
        g_fd[j] = (gate.alpha(xp).item() - gate.alpha(xm).item()) / (2.0 * eps)
    assert float((g_auto - g_fd).abs().max().item()) < 1e-7

    # snapshot/restore and state_dict round-trip into fresh gate
    snap = gate.snapshot()
    sd = {k: v.clone() for k, v in gate.state_dict().items()}
    gate.reset()
    assert not bool(gate.active.item())
    gate.restore(snap)
    assert bool(gate.active.item()) and float(gate.alpha(anc).max().item()) == 0.0
    fresh = ImmuneRegimeGate(d_in=d)
    fresh.load_state_dict(sd)
    assert torch.allclose(gate.alpha(x_mid), fresh.alpha(x_mid), atol=1e-12)


def test_cow_fast_linear_smooth_regime_gate() -> None:
    gen = torch.Generator().manual_seed(99)
    d_in, d_out = 8, 2
    layer = CoWFastLinear(d_in, d_out, rank=6, use_smooth_gate=True, seed=11)
    anc_x = 0.1 * torch.randn((16, d_in), generator=gen, dtype=torch.float64)
    anc_y = layer.base(anc_x).detach()
    layer.record_anchor(anc_x, anc_y, max_size=16)
    lig_x = torch.full((12, d_in), 4.0, dtype=torch.float64) + 0.15 * torch.randn((12, d_in), generator=gen, dtype=torch.float64)  # noqa: E501
    lig_y = layer.base(lig_x).detach() + 1.5
    loss0 = float(torch.nn.functional.mse_loss(layer.base(lig_x), lig_y).item())
    loss1, rolled = layer.guarded_adapt_step(lig_x, lig_y, surprise=0.01, lr=0.25)
    assert not rolled and loss1 < loss0 and bool(layer.regime_gate.active.item())
    assert float((layer(anc_x) - anc_y).abs().max().item()) == 0.0

    # Smooth C1 finite-difference gradient check through CoWFastLinear
    x_q = (0.5 * anc_x[:1] + 0.5 * lig_x[:1]).detach().clone()
    x_r = x_q.clone().requires_grad_(True)
    g_a = torch.autograd.grad(layer(x_r).sum(), x_r)[0].squeeze(0)
    eps = 1e-6
    g_f = torch.zeros(d_in, dtype=torch.float64)
    for j in range(d_in):
        xp, xm = x_q.clone(), x_q.clone()
        xp[0, j] += eps; xm[0, j] -= eps  # noqa: E702
        g_f[j] = (layer(xp).sum().item() - layer(xm).sum().item()) / (2.0 * eps)
    assert float((g_a - g_f).abs().max().item()) < 1e-7

    # Default use_smooth_gate=False preserves sticky hysteresis behavior
    legacy = CoWFastLinear(d_in, d_out, tau_gate=0.15, seed=11)
    assert not legacy._active
    _ = legacy(lig_x, surprise=0.20)
    assert legacy._active
    _ = legacy(lig_x, surprise=0.12)  # above tau_exit = 0.105 -> stays active
    assert legacy._active
    _ = legacy(lig_x, surprise=0.05)  # below tau_exit -> turns off
    assert not legacy._active


def test_mse_optimal_e_clip_and_mondrian_aci() -> None:
    rng = np.random.default_rng(2026)
    n_samples, mu_true = 400, 0.25
    props = np.where(rng.random(n_samples) < 0.15, 0.005, 0.5)
    obs = rng.random(n_samples) < props
    losses = np.where(obs, (rng.random(n_samples) < mu_true).astype(np.float64), 0.0)
    c_opt = mse_optimal_e_clip(props, losses)
    assert 1e-3 <= c_opt <= 0.5

    # Monte Carlo MSE comparison vs static c = 0.05 under imbalanced propensities
    err_opt, err_static = [], []
    for _ in range(300):
        o = rng.random(n_samples) < props
        y = (rng.random(n_samples) < mu_true).astype(np.float64)
        est_opt = float(np.mean(np.where(o, y / np.maximum(props, c_opt), 0.0)))
        est_st = float(np.mean(np.where(o, y / np.maximum(props, 0.05), 0.0)))
        err_opt.append((est_opt - mu_true) ** 2)
        err_static.append((est_st - mu_true) ** 2)
    assert float(np.mean(err_opt)) < float(np.mean(err_static))

    aci = MondrianHTACI(alpha_target=0.10, gamma_base=0.05, ess_window=32, adaptive_e_clip=True)
    aci.add_scores("metal", [0.05 * (i + 1) for i in range(10)])
    for t in range(24):
        p_t = 0.005 if (t % 5 == 0) else 0.5
        q_t, a_t = aci.update("metal", 0.3, observed=(t % 3 == 0), propensity=p_t)
        assert math.isfinite(q_t) and math.isfinite(a_t)
    assert 1e-3 <= aci.last_e_clip <= 0.5 and aci.last_e_clip != 0.05


def test_adaptive_knee_governor_flat_linear_and_curved() -> None:
    gov = AdaptiveKneeGovernor(delta_guard=0.10)
    u = torch.linspace(0.0, 10.0, 21, dtype=torch.float64)
    # Flat constant curve -> (u[-1], u[-1])
    assert gov.detect_u_opt(u, torch.full_like(u, 3.14)) == (10.0, 10.0)
    # Strictly linear curve -> (u[-1], u[-1])
    assert gov.detect_u_opt(u, 2.5 * u + 1.0) == (10.0, 10.0)
    # Genuine L-shaped curve with knee at u = 4.0 (index 8)
    y_l = torch.where(u <= 4.0, 1.0 - 0.24 * u, 0.04 - 0.005 * (u - 4.0))
    u_opt, u_knee = gov.detect_u_opt(u, y_l)
    assert abs(u_knee - 4.0) < 1e-9 and abs(u_opt - 3.0) < 1e-9
