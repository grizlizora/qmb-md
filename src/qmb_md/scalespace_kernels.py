"""Composite Gauss-Legendre 1/r quadrature, Tang-Toennies f6 & CSR multipoles."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md.contracts import KE_EV_ANG
from qmb_md.m13_tables import INV_SQRT2, INV_SQRT6, q_basis

_QuadKey = tuple[float, float, int, torch.device, torch.dtype]
_QUAD_CACHE: dict[_QuadKey, tuple[torch.Tensor, torch.Tensor]] = {}


def scale_space_gaussian_quadrature(
    u_min: float = 0.0, u_max: float = 7.5, n_slices: int = 20,
    device: torch.device | None = None, dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Composite Gauss-Legendre quadrature for 1/r = (2/sqrt(pi)) int exp(-r^2 u^2) du (w_k > 0)."""
    dev = torch.device("cpu") if device is None else device
    key = (float(u_min), float(u_max), int(n_slices), dev, dtype)
    cached = _QUAD_CACHE.get(key)
    if cached is not None:
        return cached
    n_sub = max(4, min(6, int(n_slices) // 5))
    n_per = max(5, (int(n_slices) + n_sub - 1) // n_sub)
    u0 = max(0.03, min(0.07, float(u_min) * 50.0 if u_min > 0.0 else 0.06))
    edges = np.concatenate([[0.0], np.geomspace(u0, max(float(u_max), 2.0), n_sub)])
    xg, wg = np.polynomial.legendre.leggauss(n_per)
    us, ws = [], []
    pref = 2.0 / math.sqrt(math.pi)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        us.append(0.5 * (b - a) * xg + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * wg * pref)
    u_t = torch.tensor(np.concatenate(us), device=dev, dtype=dtype)
    w_t = torch.tensor(np.concatenate(ws), device=dev, dtype=dtype)
    _QUAD_CACHE[key] = (w_t, u_t * u_t)
    return _QUAD_CACHE[key]


def tang_toennies_f6(x: torch.Tensor) -> torch.Tensor:
    """Exact C^inf Tang-Toennies damping f6(x) = 1 - exp(-x) * sum_{m=0}^6 x^m / m!."""
    x2, x3 = x * x, x * x * x
    ex = torch.exp(-x)
    poly = 1.0 + x + x2 / 2.0 + x3 / 6.0 + x2 * x2 / 24.0 + x3 * x2 / 120.0 + x3 * x3 / 720.0
    taylor = ex * (x3 * x3 * x / 5040.0) * (1.0 + x / 8.0 + x2 / 72.0 + x3 / 720.0)
    return torch.where(x < 0.05, taylor, 1.0 - ex * poly)


def ewald_csr_derivatives(
    r: torch.Tensor, r2: torch.Tensor, alpha: float | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 1/r (alpha=None or <=0) or erfc(alpha*r)/r radial basis g0..g4."""
    ir2 = 1.0 / r2.clamp_min(1e-18)
    ir4 = ir2 * ir2
    if alpha is None or alpha <= 0.0:
        g0 = 1.0 / r
        return (
            g0, -0.5 * g0 * ir2, 0.75 * g0 * ir4,
            -1.875 * g0 * ir4 * ir2, 6.5625 * g0 * ir4 * ir4,
        )
    ar = alpha * r
    ar2 = ar * ar
    g0 = torch.erfc(ar) / r
    t = (2.0 * alpha / math.sqrt(math.pi)) * torch.exp(-ar2)
    g1 = -0.5 * (g0 + t) * ir2
    g2 = 0.25 * (3.0 * g0 + (3.0 + 2.0 * ar2) * t) * ir4
    g3 = -0.125 * (15.0 * g0 + (15.0 + 10.0 * ar2 + 4.0 * ar2 * ar2) * t) * (ir4 * ir2)
    p4 = 105.0 + ar2 * (70.0 + ar2 * (28.0 + 8.0 * ar2))
    g4 = 0.0625 * (105.0 * g0 + p4 * t) * (ir4 * ir4)
    return g0, g1, g2, g3, g4


def _quad_mv(q5: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    q0, q1, q2, q3, q4 = q5[:, 0], q5[:, 1], q5[:, 2], q5[:, 3], q5[:, 4]
    return torch.stack([
        (INV_SQRT2 * q0 - INV_SQRT6 * q1) * dx + INV_SQRT2 * (q2 * dy + q3 * dz),
        (-INV_SQRT2 * q0 - INV_SQRT6 * q1) * dy + INV_SQRT2 * (q2 * dx + q4 * dz),
        (2.0 * INV_SQRT6 * q1) * dz + INV_SQRT2 * (q3 * dx + q4 * dy),
    ], dim=-1)


def multipole_csr_terms(
    n: int, u: torch.Tensor, v: torch.Tensor, disp: torch.Tensor,
    dipoles: torch.Tensor, quads: torch.Tensor,
    g1: torch.Tensor, g2: torch.Tensor, g3: torch.Tensor, g4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact undirected (u < v) CSR permanent multipole potential, quadrupole field & energy."""
    dev, dt = disp.device, disp.dtype
    pu, pv = dipoles.index_select(0, u), dipoles.index_select(0, v)
    qu5, qv5 = quads.index_select(0, u), quads.index_select(0, v)
    pu_d, pv_d = (pu * disp).sum(-1), (pv * disp).sum(-1)
    q_m = (quads @ q_basis(dev, dt)).view(n, 3, 3)
    d_u = disp.unsqueeze(-1)
    qu_d = torch.bmm(q_m.index_select(0, u), d_u).squeeze(-1)
    qv_d = torch.bmm(q_m.index_select(0, v), d_u).squeeze(-1)
    dq_u, dq_v = (disp * qu_d).sum(-1), (disp * qv_d).sum(-1)
    phi_u = ((2.0 * KE_EV_ANG) * (g1 * pv_d + g2 * dq_v)).unsqueeze(-1)
    phi_v = ((2.0 * KE_EV_ANG) * (-g1 * pu_d + g2 * dq_u)).unsqueeze(-1)
    ef_u = 4.0 * ((g3 * dq_v).unsqueeze(-1) * disp + g2.unsqueeze(-1) * qv_d)
    ef_v = -4.0 * ((g3 * dq_u).unsqueeze(-1) * disp + g2.unsqueeze(-1) * qu_d)
    u_pp = -(g1 * (pu * pv).sum(-1) + 2.0 * g2 * pu_d * pv_d)
    u_pq = 2.0 * (g3 * (pv_d * dq_u - pu_d * dq_v) + g2 * ((pv * qu_d).sum(-1) - (pu * qv_d).sum(-1)))  # noqa: E501
    u_qq = g2 * (qu5 * qv5).sum(-1) + 4.0 * g3 * (qu_d * qv_d).sum(-1) + 2.0 * g4 * dq_u * dq_v
    eu = (KE_EV_ANG * (u_pp + u_pq + u_qq)).unsqueeze(-1)
    acc = torch.zeros((n, 5), device=dev, dtype=dt)
    acc = acc.index_add(0, u, torch.cat([phi_u, ef_u, eu], -1))
    acc = acc.index_add(0, v, torch.cat([phi_v, ef_v, eu], -1))
    return acc[:, 0], acc[:, 1:4], acc[:, 4]
