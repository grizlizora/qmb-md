"""Molecular-grouped M13 inclusion-exclusion & 3-body ATM dispersion helper (SPLIT-FIRST)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from qmb_md.contracts import Multivector13
from qmb_md.m13_tables import m13_structure_9_sb, m13_structure_9x9
from qmb_md.topology import MolecularTopology


def pack_m13_shell(
    n: int, idx: torch.Tensor, u: torch.Tensor, w: torch.Tensor,
    qe: torch.Tensor, dev: torch.device, dt: torch.dtype,
    *, e9: torch.Tensor | None = None,
) -> Multivector13:
    out = torch.zeros((n, 13), device=dev, dtype=dt)
    if idx.numel() == 0:
        return Multivector13(out)
    b9 = torch.cat([w.new_ones((idx.shape[0], 1)), u, qe], dim=-1) if e9 is None else e9
    acc = torch.zeros((n, 9), device=dev, dtype=dt).index_add_(0, idx, w.unsqueeze(-1) * b9)
    out[:, 0:4] = acc[:, 0:4]
    out[:, 8:13] = acc[:, 4:9]
    return Multivector13(out)


def pack_m13_shell_half(
    n: int, u: torch.Tensor, v: torch.Tensor, u_h: torch.Tensor, w_h: torch.Tensor,
    q_h: torch.Tensor, dev: torch.device, dt: torch.dtype,
) -> Multivector13:
    """Pack symmetric undirected (u < v) edges into [n, 13] M13 shell (exact)."""
    out = torch.zeros((n, 13), device=dev, dtype=dt)
    if u.numel() == 0:
        return Multivector13(out)
    ws, wv, wq = w_h.unsqueeze(-1), w_h.unsqueeze(-1) * u_h, w_h.unsqueeze(-1) * q_h
    acc = torch.zeros((n, 9), device=dev, dtype=dt)
    acc.index_add_(0, u, torch.cat([ws, wv, wq], dim=-1))
    acc.index_add_(0, v, torch.cat([ws, -wv, wq], dim=-1))
    out[:, 0:4] = acc[:, 0:4]
    out[:, 8:13] = acc[:, 4:9]
    return Multivector13(out)


def _expand_9_to_13(x9: torch.Tensor) -> torch.Tensor:
    out = x9.new_zeros((x9.shape[0], 13))
    out[:, 0:4] = x9[:, 0:4]
    out[:, 8:13] = x9[:, 4:9]
    return out


def mol_grouped_shells_and_atm(
    n: int, tp: MolecularTopology, si: torch.Tensor, di: torch.Tensor,
    b9: torch.Tensor, qi: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    wa: torch.Tensor, a0: torch.Tensor, c_atm_raw: torch.Tensor, *, include_quad: bool,
    need_full: bool = True,
) -> tuple[Multivector13, Multivector13, Multivector13, torch.Tensor]:
    """Compute (a1, b2_s, b2_c, e_atm) in one fused 9D molecular-grouped pass (0.0 dimer)."""
    dev, dt = a0.device, a0.dtype
    z13 = torch.zeros((n, 13), device=dev, dtype=dt)
    e_atm = torch.zeros(n, device=dev, dtype=dt)
    if si.numel() == 0:
        return Multivector13(z13), Multivector13(z13.clone()), Multivector13(z13.clone()), e_atm
    uniq, inv = torch.unique(si * tp.n_mols + tp.mol_ids.index_select(0, di), return_inverse=True)
    p_n = int(uniq.numel())
    p_at = torch.div(uniq, tp.n_mols, rounding_mode="floor")
    b6 = torch.cat([b9[:, 0:1], qi], dim=-1)
    edge24 = torch.cat([w1.unsqueeze(-1) * b9, w2.unsqueeze(-1) * b9, wa.unsqueeze(-1) * b6], -1)
    p24 = torch.zeros((p_n, 24), device=dev, dtype=dt).index_add_(0, inv, edge24)
    m1_9, m2_9, aq = p24[:, 0:9], p24[:, 9:18], p24[:, 18:24]
    sm, qm = aq[:, 0], aq[:, 1:6]
    if not need_full:
        ts, tb = m13_structure_9_sb(dev, dt, include_quad)
        s_p = torch.bmm(m1_9.unsqueeze(1), (m1_9 @ ts).reshape(p_n, 9, 9)).squeeze(1)
        b_p = torch.bmm(m2_9.unsqueeze(1), (m1_9 @ tb).reshape(p_n, 9, 3)).squeeze(1)
        per_p = torch.cat([m1_9, m2_9, s_p, b_p, aq, (sm * sm).unsqueeze(-1), (qm * qm).sum(-1, keepdim=True)], -1)  # noqa: E501
        agg = torch.zeros((n, 38), device=dev, dtype=dt).index_add_(0, p_at, per_p)
        a1_9, a2_9, ss9, sb3 = agg[:, 0:9], agg[:, 9:18], agg[:, 18:27], agg[:, 27:30]
        bs9 = torch.bmm(a1_9.unsqueeze(1), (a1_9 @ ts).reshape(n, 9, 9)).squeeze(1) - ss9
        bc3 = torch.bmm(a2_9.unsqueeze(1), (a1_9 @ tb).reshape(n, 9, 3)).squeeze(1) - sb3
        st, qt, s2_s, q2_s = agg[:, 30], agg[:, 31:36], agg[:, 36], agg[:, 37]
        e_atm = F.softplus(c_atm_raw) * a0 * ((st * st - s2_s) - 0.5 * ((qt * qt).sum(-1) - q2_s))
        bc13 = z13.clone(); bc13[:, 4:7] = bc3  # noqa: E702
        return Multivector13(z13), Multivector13(_expand_9_to_13(bs9)), Multivector13(bc13), e_atm
    t9 = m13_structure_9x9(dev, dt, include_quad)
    op = (m1_9 @ t9).reshape(p_n, 9, 13)
    both = torch.bmm(torch.stack([m1_9, m2_9], dim=1), op)
    per_p = torch.cat([m1_9, m2_9, both[:, 0], both[:, 1], aq, (sm * sm).unsqueeze(-1), (qm * qm).sum(-1, keepdim=True)], -1)  # noqa: E501
    agg = torch.zeros((n, 52), device=dev, dtype=dt).index_add_(0, p_at, per_p)
    a1_9, a2_9, self_s, self_c = agg[:, 0:9], agg[:, 9:18], agg[:, 18:31], agg[:, 31:44]
    b_a = torch.bmm(torch.stack([a1_9, a2_9], dim=1), (a1_9 @ t9).reshape(n, 9, 13))
    b2_s, b2_c = Multivector13(b_a[:, 0] - self_s), Multivector13(b_a[:, 1] - self_c)
    st, qt, s2_self, q2_self = agg[:, 44], agg[:, 45:50], agg[:, 50], agg[:, 51]
    e_atm = F.softplus(c_atm_raw) * a0 * ((st * st - s2_self) - 0.5 * ((qt * qt).sum(-1) - q2_self))
    return Multivector13(_expand_9_to_13(a1_9)), b2_s, b2_c, e_atm
