"""Strictly NSD Gaussian-GB Gram kernel, HHS SASA, outward probe & valence/resonance SQE."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from qmb_md.constants import KE_EV_ANG, quintic_band
from qmb_md.contracts import AtomState
from qmb_md.pair_helpers import pi_sqe_mask
from qmb_md.periodic_table import chi_ev, eta_ev, rcov_ang, rvdw_ang
from qmb_md.pol_helpers import fragment_base_charges
from qmb_md.topology import MolecularTopology


def gaussian_gb_kernel(r2: torch.Tensor, born_r: torch.Tensor, g0: float) -> torch.Tensor:
    """Strictly NSD Gaussian-GB Gram matrix J_Gauss = -Ke*g0*erf(r/sqrt(a_i^2+a_j^2))/r."""
    a = math.sqrt(2.0 / math.pi) * born_r.clamp_min(1e-4)
    a2 = a * a
    s = torch.sqrt(a2.unsqueeze(1) + a2.unsqueeze(0))
    small = r2 < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
    u2 = r2 / (s * s)
    k_small = (2.0 / math.sqrt(math.pi)) / s * (1.0 - u2 / 3.0 + 0.1 * u2 * u2)
    k_big = torch.erf(r_safe / s) / r_safe
    return (-KE_EV_ANG * float(g0)) * torch.where(small, k_small, k_big)


def obc2_born_radii(
    r_safe: torch.Tensor, off: torch.Tensor, r_vdw: torch.Tensor
) -> torch.Tensor:
    """Smooth OBC-II effective Born radii R_B (zero softplus bias on distant pairs)."""
    rho = r_vdw.clamp_min(0.8)
    rho_i, s_j = rho.unsqueeze(1), (0.80 * rho).unsqueeze(0)
    l_ij = rho_i + F.softplus(40.0 * (r_safe - s_j - rho_i)) / 40.0
    u_ij = l_ij + F.softplus(40.0 * (r_safe + s_j - l_ij)) / 40.0
    inv_l, inv_u = 1.0 / l_ij, 1.0 / u_ij
    inv_l2, inv_u2 = inv_l * inv_l, inv_u * inv_u
    h_ij = 0.5 * (
        (inv_l - inv_u) + 0.25 * r_safe * (inv_u2 - inv_l2)
        + (0.5 / r_safe) * torch.log(l_ij / u_ij)
        + (0.25 * s_j * s_j / r_safe) * (inv_l2 - inv_u2)
    )
    psi = rho * (off * h_ij).sum(dim=1)
    obc = torch.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi)
    return 1.0 / ((1.0 / rho) - obc / (rho + 0.09)).clamp_min(1e-6)


def smooth_hhs_sasa_and_probe(
    pos: torch.Tensor, species: torch.Tensor,
    diff: torch.Tensor, r_safe: torch.Tensor, off: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth bonded/nonbonded HHS SASA (A_i, f_exp), r_vdw, outward probe s_i & w_cov."""
    dt = pos.dtype
    r_vdw, r_cov = rvdw_ang(species, dt), rcov_ang(species, dt)
    w_cov = torch.sigmoid(18.0 * (1.25 * (r_cov.unsqueeze(1) + r_cov.unsqueeze(0)) - r_safe)) * off
    p_ij = 0.3516 + 0.5359 * w_cov
    r_s = r_vdw + 1.4
    s_area = 4.0 * math.pi * r_s * r_s
    rs_i, rs_j = r_s.unsqueeze(1), r_s.unsqueeze(0)
    sw_out = quintic_band(r_safe / (rs_i + rs_j), 0.85, 1.0)
    f_raw = (rs_j * rs_j - (r_safe - rs_i).pow(2)) / (4.0 * rs_i * r_safe)
    f_ov = off * sw_out * (F.softplus(25.0 * f_raw) - F.softplus(25.0 * (f_raw - 1.0))) / 25.0
    fac = (1.0 - p_ij * f_ov).clamp_min(1e-6)
    f_exp = torch.exp(torch.log(fac).sum(dim=1))
    a_i = s_area * f_exp
    n_vec = ((f_ov / r_safe).unsqueeze(-1) * diff).sum(dim=1)
    n_hat = n_vec / torch.sqrt((n_vec * n_vec).sum(dim=-1, keepdim=True) + 2.5e-3)
    s_probe = pos + (r_vdw + 0.35).unsqueeze(-1) * n_hat
    return a_i, f_exp, r_vdw, s_probe, w_cov


def solve_solvation_sqe(
    state: AtomState, topo: MolecularTopology,
    r2: torch.Tensor, born_r: torch.Tensor, g0: float,
) -> torch.Tensor:
    """Differentiable FP64 valence/resonance-aware bond-space solvation-SQE charge solve."""
    pos, sp = state.positions, state.species
    n, dev, dt = state.n_atoms, pos.device, pos.dtype
    q0 = fragment_base_charges(state, topo)
    n_b = int(topo.bonds.shape[0])
    if n_b == 0:
        return q0
    eta, chi = eta_ev(sp, dt), chi_ev(sp, dt).clone()
    bu, bv = topo.bonds[:, 0], topo.bonds[:, 1]
    deg = torch.zeros(n, device=dev, dtype=torch.int64).index_add(0, bu, torch.ones_like(bu)).index_add(0, bv, torch.ones_like(bv))  # noqa: E501
    su, sv = sp.index_select(0, bu), sp.index_select(0, bv)
    is_term_o = (sp == 8) & (deg == 1)
    has_term_o = torch.zeros(n, device=dev, dtype=torch.bool).index_put_((bu,), is_term_o[bv], accumulate=True).index_put_((bv,), is_term_o[bu], accumulate=True)  # noqa: E501
    has_c = torch.zeros(n, device=dev, dtype=torch.bool).index_put_((bu,), sp[bv] == 6, accumulate=True).index_put_((bv,), sp[bu] == 6, accumulate=True)  # noqa: E501
    has_n = torch.zeros(n, device=dev, dtype=torch.bool).index_put_((bu,), sp[bv] == 7, accumulate=True).index_put_((bv,), sp[bu] == 7, accumulate=True)  # noqa: E501
    is_co_c = (sp == 6) & has_term_o
    is_amide_b = ((su == 7) & is_co_c[bv]) | ((sv == 7) & is_co_c[bu])
    is_amide_n = torch.zeros(n, device=dev, dtype=torch.bool).index_put_((bu,), is_amide_b & (su == 7), accumulate=True).index_put_((bv,), is_amide_b & (sv == 7), accumulate=True)  # noqa: E501
    amide_c = is_co_c & has_n
    is_amide_o = is_term_o & torch.zeros(n, device=dev, dtype=torch.bool).index_put_((bu,), amide_c[bv], accumulate=True).index_put_((bv,), amide_c[bu], accumulate=True)  # noqa: E501
    semi_ctr = (sp == 15) | ((sp == 16) & has_c)
    is_semi_o = is_term_o & torch.zeros(n, device=dev, dtype=torch.bool).index_put_((bu,), semi_ctr[bv], accumulate=True).index_put_((bv,), semi_ctr[bu], accumulate=True)  # noqa: E501
    chi = chi - 1.5 * is_amide_n.to(dt) + 1.5 * is_amide_o.to(dt) + 1.8 * is_semi_o.to(dt) + 0.5 * ((sp == 7) & (deg == 2)).to(dt)  # noqa: E501

    bw = torch.where(pi_sqe_mask(sp, bu, bv, n) | is_amide_b, math.sqrt(2.0), 1.0).to(dt)
    b_mat = torch.zeros((n, n_b), device=dev, dtype=dt)
    e_idx = torch.arange(n_b, device=dev, dtype=torch.int64)
    b_mat[bu, e_idx] = bw
    b_mat[bv, e_idx] = -bw
    k_vac = -gaussian_gb_kernel(r2, KE_EV_ANG / eta, 1.0)
    rho_fl = 1.05 * KE_EV_ANG / eta
    r_spd = rho_fl + F.softplus(25.0 * (born_r - rho_fl)) / 25.0
    a_q = k_vac + gaussian_gb_kernel(r2, r_spd, g0)

    is_cx = ((su == 6) & ((sv == 9) | (sv == 17) | (sv == 35) | (sv == 53))) | ((sv == 6) & ((su == 9) | (su == 17) | (su == 35) | (su == 53)))  # noqa: E501
    is_ch = ((su == 6) & (sv == 1)) | ((sv == 6) & (su == 1))
    is_cn = ((su == 6) & (sv == 7)) | ((sv == 6) & (su == 7))
    is_co = ((su == 6) & (sv == 8)) | ((sv == 6) & (su == 8))
    eta_b = (
        10.5 + 32.0 * is_cx.to(dt) + 16.0 * is_ch.to(dt)
        - 3.5 * is_cn.to(dt) - 1.5 * is_co.to(dt) - 4.5 * is_amide_b.to(dt)
    ).clamp_min(1.5)
    m_b = b_mat.T @ a_q @ b_mat + torch.diag(eta_b)
    rhs = -(b_mat.T @ (chi + a_q @ q0))
    p_sol: torch.Tensor = torch.linalg.solve(m_b, rhs)
    return q0 + b_mat @ p_sol


def probe_potential(
    s_probe: torch.Tensor, pos: torch.Tensor, r_vdw: torch.Tensor, q_solv: torch.Tensor
) -> torch.Tensor:
    """Outward 1st-shell water-probe electrostatic potential phi_probe_i (eV)."""
    dp = s_probe.unsqueeze(1) - pos.unsqueeze(0)
    d2 = (dp * dp).sum(dim=-1)
    soft2 = (0.75 * r_vdw).pow(2).unsqueeze(0)
    return KE_EV_ANG * (q_solv.unsqueeze(0) / torch.sqrt(d2 + soft2)).sum(dim=1)
