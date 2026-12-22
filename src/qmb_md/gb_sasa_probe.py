"""Multi-directional 3D H-bond donor & dual-probe lone-pair COSMO shell."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from qmb_md.gb_sasa_helpers import probe_potential
from qmb_md.pair_helpers import polar_h_donor_index
from qmb_md.topology import MolecularTopology


def _steric_transmission(
    s_pts: torch.Tensor, pos: torch.Tensor, r_vdw: torch.Tensor,
    w_skip: torch.Tensor,
) -> torch.Tensor:
    """Smooth C^inf steric transmission prod_j (w_skip_ij + (1 - w_skip_ij) * sig_ij)."""
    dp = s_pts.unsqueeze(1) - pos.unsqueeze(0)
    dist = torch.sqrt((dp * dp).sum(dim=-1) + 1e-12)
    sig = torch.sigmoid(8.0 * (dist - (r_vdw.unsqueeze(0) + 0.65)))
    t_ij = (w_skip + (1.0 - w_skip) * sig).clamp_min(1e-12)
    return torch.exp(torch.log(t_ij).sum(dim=1))


def compute_cosmo_hbond_terms(
    pos: torch.Tensor, sp: torch.Tensor, topo: MolecularTopology, deg: torch.Tensor,
    r_safe: torch.Tensor, r_vdw: torch.Tensor, w_cov: torch.Tensor,
    q_solv: torch.Tensor, s_probe: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (don_oh, don_nh, acc_o, acc_n) differentiable 3D COSMO shell features."""
    n, dev, dt = pos.shape[0], pos.device, pos.dtype
    z0 = torch.zeros((), device=dev, dtype=dt)
    if n == 0:
        return z0, z0, z0, z0
    eye = torch.eye(n, device=dev, dtype=dt)
    bu = topo.bonds[:, 0] if topo.bonds.shape[0] > 0 else torch.zeros(0, device=dev, dtype=torch.int64)  # noqa: E501
    bv = topo.bonds[:, 1] if topo.bonds.shape[0] > 0 else bu

    # Conjugation / unsaturation flags on heavy atoms (for N-H saturation & N acceptor gating)
    is_term_o = (sp == 8) & (deg == 1)
    bonded_term_o = torch.zeros(n, device=dev, dtype=torch.bool)
    if bu.numel() > 0:
        bonded_term_o.index_put_((bu,), is_term_o[bv], accumulate=True)
        bonded_term_o.index_put_((bv,), is_term_o[bu], accumulate=True)
    is_unsat_h = (
        ((sp == 6) & (deg <= 3)) | ((sp == 7) & (deg <= 2))
        | (sp == 15) | ((sp == 16) & (bonded_term_o | (deg <= 2)))
    )
    n_adj_unsat = torch.zeros(n, device=dev, dtype=torch.bool)
    if bu.numel() > 0:
        n_adj_unsat.index_put_((bu,), is_unsat_h[bv], accumulate=True)
        n_adj_unsat.index_put_((bv,), is_unsat_h[bu], accumulate=True)
    is_conj_n = (sp == 7) & ((deg <= 2) | n_adj_unsat)

    # 1. Directional donor probe s_don = r_H + 1.00 * u_DH (O-H chelation + N-H saturation)
    don_idx = polar_h_donor_index(n, sp, topo.bonds)
    ph_idx = torch.nonzero(don_idx >= 0, as_tuple=False).reshape(-1)
    don_oh, don_nh = z0, z0
    if ph_idx.numel() > 0:
        d_idx = don_idx.index_select(0, ph_idx)
        v_dh = pos.index_select(0, ph_idx) - pos.index_select(0, d_idx)
        u_dh = v_dh / torch.sqrt((v_dh * v_dh).sum(dim=-1, keepdim=True) + 1e-12)
        s_don = pos.index_select(0, ph_idx) + 1.00 * u_dh
        phi_don = probe_potential(s_don, pos, r_vdw, q_solv)
        m_p = ph_idx.shape[0]
        skip_d = (sp == 1).to(dt).unsqueeze(0).expand(m_p, n).clone()
        ar_p = torch.arange(m_p, device=dev, dtype=torch.int64)
        skip_d[ar_p, ph_idx] = 1.0
        skip_d[ar_p, d_idx] = 1.0
        t_don = _steric_transmission(s_don, pos, r_vdw, skip_d)
        h_act = (F.softplus(6.0 * (phi_don - 0.10)) / 6.0) * t_don

        is_oh = sp.index_select(0, d_idx) == 8
        if bool(is_oh.any()):
            oh_sel = torch.nonzero(is_oh, as_tuple=False).reshape(-1)
            d_oh = d_idx.index_select(0, oh_sel)
            # Smooth exocyclic O-H ... O=X chelation damping
            is_ox = ((sp == 8) & (deg == 1)).to(dt).unsqueeze(0)
            r_da = r_safe.index_select(0, d_oh)
            not_self = 1.0 - eye.index_select(0, d_oh)
            chelate = (1.0 - 0.70 * torch.sigmoid(6.0 * (2.95 - r_da)) * is_ox * not_self).clamp_min(1e-6)  # noqa: E501
            damp_oh = torch.exp(torch.log(chelate).sum(dim=1))
            don_oh = (h_act.index_select(0, oh_sel) * damp_oh).sum()

        is_nh = sp.index_select(0, d_idx) == 7
        if bool(is_nh.any()):
            nh_sel = torch.nonzero(is_nh, as_tuple=False).reshape(-1)
            per_n = torch.zeros(n, device=dev, dtype=dt).index_add(
                0, d_idx.index_select(0, nh_sel), h_act.index_select(0, nh_sel)
            )
            k_sat = torch.where(is_conj_n, 0.35, 2.50)
            don_nh = (per_n / (1.0 + k_sat * per_n)).sum()

    # 2. Dual-direction acceptor shell: outward s_probe + anti-bond lone-pair bisector s_lp
    b_vec = torch.zeros((n, 3), device=dev, dtype=dt)
    if bu.numel() > 0:
        dv_b = pos.index_select(0, bv) - pos.index_select(0, bu)
        u_b = dv_b / torch.sqrt((dv_b * dv_b).sum(dim=-1, keepdim=True) + 1e-12)
        b_vec = b_vec.index_add(0, bu, u_b).index_add(0, bv, -u_b)
    b_hat = b_vec / torch.sqrt((b_vec * b_vec).sum(dim=-1, keepdim=True) + 1e-4)
    s_lp = pos - (r_vdw + 0.35).unsqueeze(-1) * b_hat

    w_skip_a = (eye + (1.0 - eye) * w_cov).clamp(0.0, 1.0)
    a_list: list[torch.Tensor] = []
    for s_m in (s_probe, s_lp):
        phi_m = probe_potential(s_m, pos, r_vdw, q_solv)
        t_m = _steric_transmission(s_m, pos, r_vdw, w_skip_a)
        p_act = F.softplus(6.0 * (-phi_m - 0.12)) / 6.0
        a_list.append(t_m * p_act * (0.3 + p_act))
    a_comb = torch.logsumexp(12.0 * torch.stack(a_list, dim=-1), dim=-1) / 12.0 - math.log(2.0) / 12.0  # noqa: E501
    g_lp = torch.sigmoid(14.0 * (-q_solv - 0.05))
    acc_o = ((sp == 8).to(dt) * g_lp * a_comb).sum()
    sp3_aliph_n = ((sp == 7) & (deg == 3) & (~is_conj_n)).to(dt)
    sp2_imine_n = ((sp == 7) & (deg <= 2)).to(dt)
    acc_n = ((2.6 * sp3_aliph_n + sp2_imine_n) * g_lp * a_comb).sum()
    return don_oh, don_nh, acc_o, acc_n
