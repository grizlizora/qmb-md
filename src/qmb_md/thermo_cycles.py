"""Thermodynamic cycle closure (Hodge H1), CRN-SLQ logdet entropy & quartic free energy."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch

from qmb_md import PUZZLE_REGISTRY

__all__ = ["crn_slq_logdet", "hodge_decompose_cycle", "quartic_bessel_minorant"]


@PUZZLE_REGISTRY.register("free_energy_samplers", "hodge_cycle_closure")
def hodge_decompose_cycle(
    edge_dg: Sequence[float] | np.ndarray,
    edge_var: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted discrete Hodge H1 decomposition: f = f_grad + f_harm on a closed cycle."""
    f = np.asarray(edge_dg, dtype=np.float64).reshape(-1)
    v = np.asarray(edge_var, dtype=np.float64).reshape(-1)
    if f.size == 0 or v.size != f.size:
        raise ValueError("edge_dg and edge_var must be non-empty arrays of identical length")
    if not (bool(np.all(np.isfinite(f))) and bool(np.all(np.isfinite(v)))):
        raise ValueError("edge_dg and edge_var must be finite")
    inv_w = np.maximum(v, 1e-12)
    w = 1.0 / inv_w
    c = float(np.sum(f)) / float(np.sum(inv_w))
    f_harm = c * inv_w
    f_grad = f - f_harm
    h1_norm = math.sqrt(max(0.0, float(np.sum(w * f_harm * f_harm))))
    return f_grad, f_harm, h1_norm


def crn_slq_logdet(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    *,
    n_probes: int = 16,
    lanczos_steps: int = 12,
    alpha: float = 1.0,
    seed: int = 2026,
) -> float:
    """Matrix-free MGS-Lanczos CRN-SLQ estimator for logdet(I + alpha * A) in FP64."""
    d = int(dim)
    if d < 1 or int(n_probes) < 1 or int(lanczos_steps) < 1:
        raise ValueError("dim, n_probes, and lanczos_steps must be >= 1")
    m_max = min(int(lanczos_steps), d)
    gen = torch.Generator().manual_seed(int(seed))
    total = 0.0
    for _ in range(int(n_probes)):
        z = 2.0 * torch.randint(0, 2, (d,), generator=gen, dtype=torch.float64) - 1.0
        q_cur = z / z.norm().clamp_min(1e-15)
        qs: list[torch.Tensor] = [q_cur]
        alphas: list[float] = []
        betas: list[float] = []
        beta_prev = 0.0
        for j in range(m_max):
            w = matvec(q_cur).detach().to(dtype=torch.float64).reshape(d)
            if j > 0:
                w = w - beta_prev * qs[j - 1]
            a_j = float(torch.dot(q_cur, w).item())
            alphas.append(a_j)
            w = w - a_j * q_cur
            for _ in range(2):
                for qk in qs:
                    w = w - torch.dot(qk, w) * qk
            b_j = float(w.norm().item())
            if j + 1 >= m_max or b_j < 1e-12:
                break
            betas.append(b_j)
            q_cur = w / b_j
            qs.append(q_cur)
            beta_prev = b_j
        k = len(alphas)
        t_mat = torch.diag(torch.tensor(alphas, dtype=torch.float64))
        if k > 1:
            off = torch.tensor(betas[: k - 1], dtype=torch.float64)
            t_mat = t_mat + torch.diag(off, 1) + torch.diag(off, -1)
        eigs, vecs = torch.linalg.eigh(t_mat)
        tau = vecs[0].square()
        log_vals = torch.log((1.0 + float(alpha) * eigs).clamp_min(1e-30))
        total += float(d) * float((tau * log_vals).sum().item())
    return total / float(int(n_probes))


def quartic_bessel_minorant(k_harm: float, c_quartic: float, beta: float) -> float:
    """Exact 1D anharmonic Helmholtz free energy for U(x) = 0.5 k x^2 + c x^4 (c > 0)."""
    k, c, b = float(k_harm), float(c_quartic), float(beta)
    if not (math.isfinite(k) and math.isfinite(c) and math.isfinite(b)) or c <= 0.0 or b <= 0.0:
        raise ValueError("k_harm must be finite and c_quartic, beta must be strictly positive")
    u_min = (-k * k / (16.0 * c)) if k < 0.0 else 0.0
    x_quart = math.sqrt(max(0.0, -k / (4.0 * c)) + math.sqrt(42.0 / (b * c)))
    x_max = min(x_quart, math.sqrt(84.0 / (b * k))) if k > 0.0 else x_quart
    nodes, weights = np.polynomial.legendre.leggauss(64)
    xs = x_max * nodes
    ws = x_max * weights
    u_vals = 0.5 * k * (xs * xs) + c * (xs * xs) ** 2
    z_shift = float(np.sum(ws * np.exp(-b * (u_vals - u_min))))
    return u_min - math.log(max(z_shift, 1e-300)) / b
