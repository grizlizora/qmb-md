"""Exact 13D physical multivector algebra M13 = Cl(3,0) (+) Sym0^2(R^3) (Puzzle A, L3)."""

from __future__ import annotations

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import Multivector13
from qmb_md.m13_tables import (
    INV_SQRT2,
    INV_SQRT6,
    SQRT2,
    SQRT6,
    cl3_cayley_tensor,
    m13_structure_flat,
    q_basis,
    vec_outer_sym0,
)

__all__ = [
    "INV_SQRT2", "INV_SQRT6", "SQRT2", "SQRT6",
    "cl3_cayley_tensor", "cl3_product", "m13_invariants", "m13_product", "m13_product_pair",
    "mat_to_quad", "quad_act_vec", "quad_commutator_bivector", "quad_inner",
    "quad_to_mat", "vec_outer_sym0",
]


def cl3_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact O(3)-equivariant Cl(3,0) geometric product for [..., 8] tensors (zero CG tables)."""
    a, b = torch.broadcast_tensors(a, b)  # type: ignore[no-untyped-call]
    n_f = a.numel() // 8
    c_flat = cl3_cayley_tensor(a.device, a.dtype).reshape(8, 64)
    out = torch.bmm(b.reshape(n_f, 1, 8), (a.reshape(n_f, 8) @ c_flat).reshape(n_f, 8, 8))
    return out.reshape(*a.shape[:-1], 8)


def quad_to_mat(q5: torch.Tensor) -> torch.Tensor:
    return (q5 @ q_basis(q5.device, q5.dtype)).reshape(*q5.shape[:-1], 3, 3)


def mat_to_quad(mat: torch.Tensor) -> torch.Tensor:
    return mat.flatten(-2) @ q_basis(mat.device, mat.dtype).T


def quad_act_vec(q5: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (quad_to_mat(q5) @ v.unsqueeze(-1)).squeeze(-1)


def quad_inner(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    return (q1 * q2).sum(dim=-1, keepdim=True)


def quad_commutator_bivector(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Exact commutator torque 0.5 * [Q1, Q2] mapped into axial bivector [e23, e31, e12]."""
    mp = quad_to_mat(q1) @ quad_to_mat(q2)
    comm = 0.5 * (mp - mp.transpose(-1, -2))
    return torch.stack([comm[..., 1, 2], comm[..., 2, 0], comm[..., 0, 1]], dim=-1)


@PUZZLE_REGISTRY.register("multivector_couplings", "m13_product")
def m13_product(
    m1: Multivector13, m2: Multivector13, *, include_quad: bool = True
) -> Multivector13:
    """Exact O(3)-equivariant coupled product on M13 via cached 13x13x13 structure tensor."""
    d1, d2 = torch.broadcast_tensors(m1.data, m2.data)  # type: ignore[no-untyped-call]
    n_f = d1.numel() // 13
    t_f = m13_structure_flat(d1.device, d1.dtype, include_quad)
    out = torch.bmm(d2.reshape(n_f, 1, 13), (d1.reshape(n_f, 13) @ t_f).reshape(n_f, 13, 13))
    return Multivector13(out.reshape(*d1.shape[:-1], 13))


def m13_product_pair(
    m1: Multivector13, m2_a: Multivector13, m2_b: Multivector13, *, include_quad: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (m1*m2_a, m1*m2_b) data tensors sharing a single left contraction (m1 @ T13)."""
    d1 = m1.data
    n_f = d1.numel() // 13
    t_f = m13_structure_flat(d1.device, d1.dtype, include_quad)
    op = (d1.reshape(n_f, 13) @ t_f).reshape(n_f, 13, 13)
    rhs = torch.stack([m2_a.data.reshape(n_f, 13), m2_b.data.reshape(n_f, 13)], dim=1)
    both = torch.bmm(rhs, op)
    return both[:, 0].reshape(*d1.shape), both[:, 1].reshape(*d1.shape)


def m13_invariants(m: Multivector13, *, include_quad: bool = True) -> torch.Tensor:
    """Return 8 O(3)-invariant scalar contractions [..., 8] from an M13 state."""
    d = m.data
    s, v, b, t = d[..., 0:1], d[..., 1:4], d[..., 4:7], d[..., 7:8]
    v2, b2, t2 = (v * v).sum(-1, keepdim=True), (b * b).sum(-1, keepdim=True), t * t
    vbt = (v * b).sum(-1, keepdim=True) * t
    if not include_quad:
        z = torch.zeros_like(s)
        return torch.cat([s, v2, b2, t2, vbt, z, z, z], dim=-1)
    q = d[..., 8:]
    q2 = (q * q).sum(-1, keepdim=True)
    q0, q1, q2c, q3c, q4c = q[..., 0], q[..., 1], q[..., 2], q[..., 3], q[..., 4]
    qxx = INV_SQRT2 * q0 - INV_SQRT6 * q1
    qyy = -INV_SQRT2 * q0 - INV_SQRT6 * q1
    qzz = 2.0 * INV_SQRT6 * q1
    qxy, qxz, qyz = INV_SQRT2 * q2c, INV_SQRT2 * q3c, INV_SQRT2 * q4c
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    vqv = (
        qxx * vx * vx + qyy * vy * vy + qzz * vz * vz
        + 2.0 * (qxy * vx * vy + qxz * vx * vz + qyz * vy * vz)
    ).unsqueeze(-1)
    q3 = (
        3.0 * (
            qxx * qyy * qzz + 2.0 * qxy * qxz * qyz
            - qxx * qyz * qyz - qyy * qxz * qxz - qzz * qxy * qxy
        )
    ).unsqueeze(-1)
    return torch.cat([s, v2, b2, t2, vbt, q2, vqv, q3], dim=-1)
