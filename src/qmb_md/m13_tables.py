"""Cached Cl(3,0) Cayley table, Sym0^2 basis & 13x13x13 M13 structure tensor (SPLIT-FIRST)."""

from __future__ import annotations

import math

import torch

SQRT2, SQRT6 = math.sqrt(2.0), math.sqrt(6.0)
INV_SQRT2, INV_SQRT6 = 1.0 / SQRT2, 1.0 / SQRT6


def _build_cl3_table() -> list[list[tuple[int, float]]]:
    """Exact 8x8 Cayley table for Cl(3,0): [1, e1, e2, e3, e23, e31, e12, e123]."""
    basis = [(1, 0), (1, 1), (1, 2), (1, 4), (1, 6), (-1, 5), (1, 3), (1, 7)]
    m_map = {m: (idx, s) for idx, (s, m) in enumerate(basis)}
    table: list[list[tuple[int, float]]] = []
    for s_a, m_a in basis:
        row: list[tuple[int, float]] = []
        for s_b, m_b in basis:
            sw = sum(
                1 for ba in range(3) if (m_a >> ba) & 1 for bb in range(ba) if (m_b >> bb) & 1
            )
            sign = s_a * s_b * (-1 if (sw & 1) else 1)
            out_idx, out_sign = m_map[m_a ^ m_b]
            row.append((out_idx, float(sign * out_sign)))
        table.append(row)
    return table


_CL3_TABLE = _build_cl3_table()
_CAYLEY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_QBASIS_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_T13_CACHE: dict[tuple[torch.device, torch.dtype, bool], torch.Tensor] = {}
_T9_CACHE: dict[tuple[torch.device, torch.dtype, bool], torch.Tensor] = {}
_T9_SB_CACHE: dict[tuple[torch.device, torch.dtype, bool], tuple[torch.Tensor, torch.Tensor]] = {}
_IDX9: tuple[int, ...] = (0, 1, 2, 3, 8, 9, 10, 11, 12)


def q_basis(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    if key not in _QBASIS_CACHE:
        b = torch.zeros(5, 9, device=device, dtype=dtype)
        b[0, 0], b[0, 4], b[1, 0], b[1, 4], b[1, 8] = (
            INV_SQRT2, -INV_SQRT2, -INV_SQRT6, -INV_SQRT6, 2.0 * INV_SQRT6,
        )
        b[2, 1], b[2, 3], b[3, 2], b[3, 6], b[4, 5], b[4, 7] = (INV_SQRT2,) * 6
        _QBASIS_CACHE[key] = b
    return _QBASIS_CACHE[key]


def cl3_cayley_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    if key not in _CAYLEY_CACHE:
        c = torch.zeros(8, 8, 8, device=device, dtype=dtype)
        for i, row in enumerate(_CL3_TABLE):
            for j, (k, val) in enumerate(row):
                c[i, j, k] = val
        _CAYLEY_CACHE[key] = c
    return _CAYLEY_CACHE[key]


def vec_outer_sym0(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Orthonormal traceless symmetric outer product sym0(v1 (x) v2) -> [..., 5]."""
    x1, y1, z1 = v1[..., 0], v1[..., 1], v1[..., 2]
    if v1 is v2:
        x2, y2, z2 = x1 * x1, y1 * y1, z1 * z1
        return torch.stack([INV_SQRT2 * (x2 - y2), INV_SQRT6 * (2.0 * z2 - x2 - y2), SQRT2 * x1 * y1, SQRT2 * x1 * z1, SQRT2 * y1 * z1], dim=-1)  # noqa: E501
    x2, y2, z2 = v2[..., 0], v2[..., 1], v2[..., 2]
    return torch.stack([
        INV_SQRT2 * (x1 * x2 - y1 * y2), INV_SQRT6 * (2.0 * z1 * z2 - x1 * x2 - y1 * y2),
        INV_SQRT2 * (x1 * y2 + y1 * x2), INV_SQRT2 * (x1 * z2 + z1 * x2),
        INV_SQRT2 * (y1 * z2 + z1 * y2),
    ], dim=-1)


def m13_structure_flat(
    device: torch.device, dtype: torch.dtype, include_quad: bool
) -> torch.Tensor:
    """Return exact cached [13, 169] flattened M13 structure tensor."""
    key = (device, dtype, include_quad)
    cached = _T13_CACHE.get(key)
    if cached is not None: return cached  # noqa: E701
    eye = torch.eye(13, device=device, dtype=dtype)
    d1, d2 = eye[:, None, :].expand(13, 13, 13), eye[None, :, :].expand(13, 13, 13)
    c8 = cl3_cayley_tensor(device, dtype)
    cl = torch.einsum("...i,...j,ijk->...k", d1[..., :8], d2[..., :8], c8)
    if not include_quad:
        t13 = torch.cat([cl, torch.zeros((13, 13, 5), device=device, dtype=dtype)], dim=-1)
    else:
        qb = q_basis(device, dtype)
        q1, q2 = d1[..., 8:], d2[..., 8:]
        qm1, qm2 = (q1 @ qb).reshape(13, 13, 3, 3), (q2 @ qb).reshape(13, 13, 3, 3)
        mp = qm1 @ qm2
        comm = 0.5 * (mp - mp.transpose(-1, -2))
        s_q = (q1 * q2).sum(-1, keepdim=True)
        v_q = (qm1 @ d2[..., 1:4].unsqueeze(-1) + qm2 @ d1[..., 1:4].unsqueeze(-1)).squeeze(-1)
        b_q = torch.stack([comm[..., 1, 2], comm[..., 2, 0], comm[..., 0, 1]], dim=-1)
        sym_mp = (0.5 * (mp + mp.transpose(-1, -2))).flatten(-2) @ qb.T
        q_o = (
            d1[..., 0:1] * q2 + d2[..., 0:1] * q1 + vec_outer_sym0(d1[..., 1:4], d2[..., 1:4])
            + vec_outer_sym0(d1[..., 4:7], d2[..., 4:7]) + sym_mp
        )
        t13 = torch.cat(
            [cl[..., 0:1] + s_q, cl[..., 1:4] + v_q, cl[..., 4:7] + b_q, cl[..., 7:8], q_o], -1
        )
    _T13_CACHE[key] = t13.reshape(13, 169).contiguous()
    return _T13_CACHE[key]


def m13_structure_9x9(
    device: torch.device, dtype: torch.dtype, include_quad: bool
) -> torch.Tensor:
    """Return cached [9, 117] slice of M13 structure tensor for zero-biv/trivector inputs."""
    key = (device, dtype, include_quad)
    cached = _T9_CACHE.get(key)
    if cached is not None: return cached  # noqa: E701
    t13 = m13_structure_flat(device, dtype, include_quad).reshape(13, 13, 13)
    ix = torch.tensor(_IDX9, device=device, dtype=torch.int64)
    _T9_CACHE[key] = t13[ix][:, ix, :].reshape(9, 117).contiguous()
    return _T9_CACHE[key]


def m13_structure_9_sb(
    device: torch.device, dtype: torch.dtype, include_quad: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return slim ([9, 81] sym9, [9, 27] biv3) slices of M13 structure tensor (2.2x smaller)."""
    key = (device, dtype, include_quad)
    cached = _T9_SB_CACHE.get(key)
    if cached is not None: return cached  # noqa: E701
    t9 = m13_structure_9x9(device, dtype, include_quad).reshape(9, 9, 13)
    ix = torch.tensor(_IDX9, device=device, dtype=torch.int64)
    res = (t9[:, :, ix].reshape(9, 81).contiguous(), t9[:, :, 4:7].reshape(9, 27).contiguous())
    _T9_SB_CACHE[key] = res; return res  # noqa: E702
