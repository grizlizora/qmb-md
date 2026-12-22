"""Conformational barrier tunneling (Citardauq quartic), ESS-Gibbs beta & DPP replica diversity."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

__all__ = [
    "barrier_safe_affine_merge", "citardauq_quartic_tunnel",
    "solve_ess_beta", "tangential_dpp_forces",
]


def _newton_polish(gv: float, lam: float, tau3: float, kap4: float, t0: float) -> float:
    t = t0
    for _ in range(4):
        f = gv + lam * t + 0.5 * tau3 * t * t + (kap4 / 6.0) * (t**3)
        df = lam + tau3 * t + 0.5 * kap4 * t * t
        if abs(df) < 1e-14: break  # noqa: E701
        step = max(-1.0, min(1.0, f / df))
        t -= step
        if abs(step) < 1e-12: break  # noqa: E701
    return t


def citardauq_quartic_tunnel(
    energy_grad_fn: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
    x0: torch.Tensor,
    v_dir: torch.Tensor,
    *,
    h: float = 1e-2,
) -> dict[str, float | torch.Tensor]:
    """3-extra-eval exact 1D quartic Taylor fit & Citardauq barrier/far-well tunneling."""
    x0f = x0.detach().to(torch.float64)
    vf = v_dir.detach().to(device=x0f.device, dtype=torch.float64)
    v = vf / vf.norm().clamp_min(1e-15)
    hf = max(1e-5, float(h))
    e0, g0 = energy_grad_fn(x0f)
    _, gm = energy_grad_fn(x0f - hf * v)
    _, gp = energy_grad_fn(x0f + hf * v)
    _, g2 = energy_grad_fn(x0f + 2.0 * hf * v)
    p0 = float((g0.to(torch.float64) * v).sum().item())
    pm = float((gm.to(torch.float64) * v).sum().item())
    pp = float((gp.to(torch.float64) * v).sum().item())
    p2 = float((g2.to(torch.float64) * v).sum().item())
    kap4 = (p2 - 3.0 * pp + 3.0 * p0 - pm) / (hf**3)
    tau3 = (pp - 2.0 * p0 + pm) / (hf * hf)
    lam = (pp - pm) / (2.0 * hf) - (kap4 * hf * hf) / 6.0
    gv = p0
    if tau3 > 0.0 and kap4 > 0.0 and lam >= 0.0:
        v, gv, tau3 = -v, -gv, -tau3
    found, t_bar, t_well = 0.0, 0.0, 0.0
    if kap4 > 1e-12:
        a, b, c = kap4 / 6.0, 0.5 * tau3, lam
        disc = b * b - 4.0 * a * c
        if lam < 0.0 and disc > 0.0:
            found = 1.0
            t_bar = 0.0
            t_well = _newton_polish(gv, lam, tau3, kap4, (-b + math.sqrt(disc)) / (2.0 * a))
        elif tau3 < 0.0 and disc > 0.0:
            sd = math.sqrt(disc)
            denom = -b + sd
            if denom > 1e-14:
                found = 1.0
                t_bar = _newton_polish(gv, lam, tau3, kap4, (2.0 * c) / denom)
                t_well = _newton_polish(gv, lam, tau3, kap4, denom / (2.0 * a))
    e_bar = gv * t_bar + 0.5 * lam * t_bar**2 + (tau3 / 6.0) * t_bar**3 + (kap4 / 24.0) * t_bar**4
    return {
        "found": found, "lambda": lam, "tau3": tau3, "kappa4": kap4,
        "t_barrier": t_bar, "t_well": t_well, "barrier_height": max(0.0, e_bar),
        "x_barrier": (x0f + t_bar * v).to(x0.dtype), "x_well": (x0f + t_well * v).to(x0.dtype),
    }


def solve_ess_beta(
    energies: torch.Tensor, *, min_ess_ratio: float = 0.5, max_beta: float = 100.0
) -> tuple[float, torch.Tensor, float]:
    """64-step bisection for Gibbs beta enforcing ESS(beta) >= max(sqrt(M), min_ess_ratio * M)."""
    e = energies.detach().to(torch.float64).reshape(-1)
    m = int(e.numel())
    if m == 0: raise ValueError("energies must be non-empty")  # noqa: E701
    e_shift = e - e.min()
    target = min(float(m), max(math.sqrt(float(m)), float(min_ess_ratio) * float(m)))

    def _eval(b: float) -> tuple[torch.Tensor, float]:
        w = torch.softmax(-b * e_shift, dim=0)
        return w, 1.0 / max(float(w.square().sum().item()), 1e-30)

    w_hi, ess_hi = _eval(float(max_beta))
    if ess_hi >= target: return float(max_beta), w_hi, ess_hi  # noqa: E701
    lo, hi = 0.0, float(max_beta)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _eval(mid)[1] >= target: lo = mid  # noqa: E701
        else: hi = mid  # noqa: E701
    w_lo, ess_lo = _eval(lo)
    return lo, w_lo, ess_lo


def tangential_dpp_forces(
    coords: torch.Tensor, weights: torch.Tensor, *, reg: float | None = None
) -> torch.Tensor:
    """Tangential repulsive DPP forces from -0.5 logdet(C + eps I) strictly perp to u_i."""
    x = coords.detach().to(torch.float64)
    w = weights.detach().to(device=x.device, dtype=torch.float64).reshape(-1)
    x_bar = (w.unsqueeze(-1) * x).sum(dim=0, keepdim=True) / w.sum().clamp_min(1e-12)
    dx = x - x_bar
    r = dx.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u = dx / r
    m = int(x.size(0))
    eps = float(reg) if reg is not None else max(1e-3, 1.0 / float(max(1, m)))
    k_mat = u @ u.T + eps * torch.eye(m, device=x.device, dtype=torch.float64)
    f_u: torch.Tensor = torch.linalg.solve(k_mat, u)
    f_tan: torch.Tensor = f_u - (f_u * u).sum(dim=-1, keepdim=True) * u
    return f_tan.to(coords.dtype)


def barrier_safe_affine_merge(coords: torch.Tensor, energies: torch.Tensor) -> torch.Tensor:
    """Energy-gated affine hull merge anchored at x_best avoiding high-energy barriers."""
    x = coords.detach().to(torch.float64)
    e = energies.detach().to(device=x.device, dtype=torch.float64).reshape(-1)
    i_best = int(torch.argmin(e).item())
    x_best, e_best = x[i_best], e[i_best]
    e_scale = max(float(e.std(unbiased=False).item()), 1e-6) if e.numel() > 1 else 1e-6
    theta = torch.exp(-2.0 * ((e - e_best) / e_scale).square()) / float(e.numel())
    merged = x_best + (theta.unsqueeze(-1) * (x - x_best.unsqueeze(0))).sum(dim=0)
    return merged.to(coords.dtype)
