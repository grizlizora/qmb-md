"""Log-domain unbalanced WFR distance & O(n) Sheaf-Laplacian quorum fusion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import check_finite

__all__ = ["SheafFusionResult", "SheafLaplacianFuser", "wfr_4d_distance"]


def _hk_cost(x: torch.Tensor, y: torch.Tensor, ell: float) -> torch.Tensor:
    ang = torch.clamp(torch.cdist(x, y, p=2.0) / (2.0 * ell), max=0.49 * math.pi)
    return -2.0 * torch.log(torch.cos(ang).clamp_min(1e-6))


def _unbalanced_sinkhorn_cost(
    x: torch.Tensor, a: torch.Tensor, y: torch.Tensor, b: torch.Tensor,
    ell: float, eps: float, iters: int,
) -> float:
    ma, mb = a > 0.0, b > 0.0
    if not bool(ma.any().item()) or not bool(mb.any().item()):
        return float(a.sum().item() + b.sum().item())
    xa, aa, yb, bb = x[ma], a[ma], y[mb], b[mb]
    c = _hk_cost(xa, yb, ell)
    log_a, log_b = torch.log(aa), torch.log(bb)
    tau = 1.0 / (1.0 + eps)
    f, g = torch.zeros_like(aa), torch.zeros_like(bb)
    for _ in range(iters):
        f = -tau * eps * torch.logsumexp((g.unsqueeze(0) - c) / eps + log_b.unsqueeze(0), dim=1)
        g = -tau * eps * torch.logsumexp((f.unsqueeze(1) - c) / eps + log_a.unsqueeze(1), dim=0)
    log_pi = log_a.unsqueeze(1) + log_b.unsqueeze(0) + (f.unsqueeze(1) + g.unsqueeze(0) - c) / eps
    pi_sum = float(torch.exp(log_pi).sum().item())
    term_a = float((aa * (1.0 - torch.exp(-f))).sum().item())
    term_b = float((bb * (1.0 - torch.exp(-g))).sum().item())
    return term_a + term_b - eps * pi_sum


def wfr_4d_distance(
    x: torch.Tensor, m_x: torch.Tensor, y: torch.Tensor, m_y: torch.Tensor,
    ell: float = 2.0, eps: float = 0.1, iters: int = 40,
) -> float:
    """Debiased log-domain unbalanced Wasserstein-Fisher-Rao distance with D(a, a) == 0."""
    xf = check_finite(x, "x").detach().to(torch.float64)
    yf = check_finite(y, "y").detach().to(device=xf.device, dtype=torch.float64)
    ax = check_finite(m_x, "m_x").detach().to(device=xf.device, dtype=torch.float64).reshape(-1)
    by = check_finite(m_y, "m_y").detach().to(device=xf.device, dtype=torch.float64).reshape(-1)
    if xf.ndim != 2 or yf.ndim != 2 or xf.size(1) != yf.size(1):
        raise ValueError("x and y must be 2D tensors with matching spatial dimension")
    if ax.numel() != xf.size(0) or by.numel() != yf.size(0):
        raise ValueError("mass vectors must match point counts")
    if bool((ax < 0.0).any().item()) or bool((by < 0.0).any().item()):
        raise ValueError("masses must be non-negative")
    if ell <= 0.0 or eps <= 0.0 or iters < 1:
        raise ValueError("ell > 0, eps > 0, and iters >= 1 are required")
    c_ab = 0.5 * (
        _unbalanced_sinkhorn_cost(xf, ax, yf, by, float(ell), float(eps), int(iters))
        + _unbalanced_sinkhorn_cost(yf, by, xf, ax, float(ell), float(eps), int(iters))
    )
    c_aa = _unbalanced_sinkhorn_cost(xf, ax, xf, ax, float(ell), float(eps), int(iters))
    c_bb = _unbalanced_sinkhorn_cost(yf, by, yf, by, float(ell), float(eps), int(iters))
    return math.sqrt(max(c_ab - 0.5 * (c_aa + c_bb), 0.0))


def _median_list(vals: list[float]) -> float:
    s = sorted(vals)
    mid = len(s) // 2
    return s[mid] if (len(s) % 2 == 1) else 0.5 * (s[mid - 1] + s[mid])


@dataclass(frozen=True)
class SheafFusionResult:
    """Output of O(n) Sheaf-Laplacian consistency check & MAD outlier quarantine."""

    fused: float
    sheaf_energy: float
    quorum_ok: bool
    valid_indices: tuple[int, ...]
    quarantined_indices: tuple[int, ...]
    median: float
    mad: float


@PUZZLE_REGISTRY.register("qarzite_governors", "sheaf_laplacian_fuser")
class SheafLaplacianFuser:
    """O(n) Sheaf-Laplacian replica consensus with MAD quarantine & bimodal split guard."""

    def __init__(self, mad_z_thresh: float = 3.5, split_rel_tol: float = 0.35) -> None:
        self.mad_z_thresh = float(mad_z_thresh)
        self.split_rel_tol = float(split_rel_tol)

    def fuse(self, values: Sequence[float] | torch.Tensor, s0: float = 1e-6) -> SheafFusionResult:
        xs = (
            values.detach().to(torch.float64).reshape(-1).tolist()
            if isinstance(values, torch.Tensor)
            else [float(v) for v in values]
        )
        n = len(xs)
        if n == 0:
            raise ValueError("values must be non-empty")
        fin_vals = [x for x in xs if math.isfinite(x)]
        if not fin_vals:
            return SheafFusionResult(
                float("nan"), float("inf"), False, (), tuple(range(n)), float("nan"), float("nan")
            )
        med = _median_list(fin_vals)
        mad = _median_list([abs(x - med) for x in fin_vals])
        scale = max(1.4826 * mad, float(s0))
        v_idx, v_vals, q_idx = [], [], []
        for i, x in enumerate(xs):
            if math.isfinite(x) and (abs(x - med) / scale <= self.mad_z_thresh):
                v_idx.append(i)
                v_vals.append(x)
            else:
                q_idx.append(i)
        m = len(v_vals)
        if m >= 2:
            dx = [v - med for v in v_vals]
            e_sheaf = max(0.0, (float(m) * sum(v * v for v in dx) - sum(dx) ** 2) / float(m - 1))
        else:
            e_sheaf = 0.0
        spread = (max(v_vals) - min(v_vals)) if m >= 2 else 0.0
        quorum_ok = (m >= math.ceil((n + 1) / 2)) and (
            spread <= max(6.0 * float(s0), self.split_rel_tol * abs(med))
        )
        fused = (sum(v_vals) / float(m)) if m > 0 else med
        return SheafFusionResult(
            fused, e_sheaf, quorum_ok, tuple(v_idx), tuple(q_idx), med, mad
        )
