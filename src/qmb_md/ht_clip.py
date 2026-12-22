"""Analytical MSE-optimal Horvitz-Thompson propensity clip floor (causal-sheaf)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["mse_optimal_e_clip"]


def mse_optimal_e_clip(
    propensities: Sequence[float] | np.ndarray,
    losses: Sequence[float] | np.ndarray,
) -> float:
    """Minimize analytical Bias^2(c) + Var(c) of clipped HT estimator over geomspace [1e-3, 0.5]."""
    p = np.asarray(propensities, dtype=np.float64).reshape(-1)
    ell = np.asarray(losses, dtype=np.float64).reshape(-1)
    if p.size < 4 or ell.size != p.size:
        return 0.05
    p_s = np.clip(p, 1e-6, 1.0)
    p_sum = float(np.sum(p_s))
    if p_sum <= 1e-12:
        return 0.05
    mu = float(np.sum(ell)) / p_sum
    m2 = max(float(np.sum(ell * ell)) / p_sum, mu * mu)
    n_sq = float(p_s.size) ** 2
    best_c, best_mse = 0.05, float("inf")
    for c in np.geomspace(1e-3, 0.5, 32):
        cf = float(c)
        m = np.maximum(p_s, cf)
        bias = mu * float(np.mean(p_s / m - 1.0))
        var = float(np.sum(np.maximum(p_s * m2 - (p_s * mu) ** 2, 0.0) / (m * m))) / n_sq
        mse = bias * bias + var
        if mse < best_mse:
            best_mse, best_c = mse, cf
    return best_c
