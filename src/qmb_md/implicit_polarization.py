"""Matrix-free O(N log N) Hellmann-Feynman SQE + Thole polarization via Rust/PME PCG."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md import pol_helpers as _ph
from qmb_md.aspc_predictor import ASPCPredictor
from qmb_md.contracts import KE_EV_ANG, AtomState
from qmb_md.longrange_scalespace import ScaleSpaceKernel
from qmb_md.pair_helpers import pi_sqe_mask
from qmb_md.pair_pen import apply_pi_gated_thole
from qmb_md.periodic_table import chi_ev, eta_ev
from qmb_md.pol_helpers import fragment_base_charges, thole_damping
from qmb_md.rust_bridge import reconcile_charges_exact
from qmb_md.topology import MolecularTopology, infer_topology

__all__ = ["ImplicitPolarizationSolver", "PolarizationOutput", "fragment_base_charges", "thole_damping"]  # noqa: E501

@dataclass(frozen=True)
class PolarizationOutput:
    e_elec_pol: torch.Tensor; e_elec_pol_atoms: torch.Tensor  # noqa: E702
    charges: torch.Tensor; induced_dipoles: torch.Tensor  # noqa: E702


@PUZZLE_REGISTRY.register("long_range_fields", "implicit_thole_qeq")
class ImplicitPolarizationSolver(nn.Module):
    """Matrix-free Hellmann-Feynman SQE + Thole solver wired to Rust/3D-PME PCG."""

    def __init__(self, thole_a: float = 0.55, kappa_sqe: float = 10.5, *, use_aspc: bool = False) -> None:  # noqa: E501
        super().__init__()
        self.thole_a, self.kappa_sqe = float(thole_a), float(kappa_sqe)
        self.use_aspc, self.aspc, self.last_pcg_iters = bool(use_aspc), ASPCPredictor(), 0
        self.pi_sqe_scale = nn.Parameter(torch.tensor(math.sqrt(2.0), dtype=torch.float64))

    def set_aspc(self, enabled: bool) -> None: self.use_aspc = bool(enabled); self.aspc.reset()  # noqa: E501,E701,E702
    def reset_aspc(self) -> None: self.aspc.reset()  # noqa: E701

    def forward(
        self, state: AtomState, kernel: ScaleSpaceKernel, alpha_eff: torch.Tensor,
        chi_shift: torch.Tensor, dipoles_perm: torch.Tensor,
        *, topo: MolecularTopology | None = None, ml_weights: torch.Tensor | None = None,
        mm_charges: torch.Tensor | None = None, use_longrange: bool = True,
        onsager: tuple[torch.Tensor, torch.Tensor] | None = None,
        reconcile_charges: bool = True, unsat: torch.Tensor | None = None,
    ) -> PolarizationOutput:
        dt, dev, n = state.positions.dtype, state.positions.device, state.n_atoms
        tp = infer_topology(state) if topo is None else topo
        u, v, disp, r, f_cut = kernel.src, kernel.dst, kernel.disp, kernel.r, kernel.f_cut
        j_edge = kernel.j_edge if use_longrange else torch.zeros_like(kernel.j_edge)
        pme = kernel.pme if use_longrange else None
        phi_p = kernel.phi_perm if use_longrange else torch.zeros(n, device=dev, dtype=dt)
        chi_eff = chi_ev(state.species, dt) + chi_shift + phi_p
        eta = eta_ev(state.species, dt)
        if use_longrange and u.numel() > 0:
            sig = (KE_EV_ANG * math.sqrt(2.0 / math.pi)) / eta
            j_edge = j_edge - KE_EV_ANG * torch.erfc(r / torch.sqrt(sig.index_select(0, u) ** 2 + sig.index_select(0, v) ** 2)) / r * f_cut  # noqa: E501
        s_w = torch.ones(n, device=dev, dtype=dt) if ml_weights is None else ml_weights
        q0_ml = fragment_base_charges(state, tp)
        q0 = q0_ml if mm_charges is None else (1.0 - s_w) * mm_charges + s_w * q0_ml
        n_e = int(tp.bonds.shape[0])
        bu, bv = (tp.bonds[:, 0], tp.bonds[:, 1]) if n_e > 0 else (u[:0], u[:0])
        if n_e > 0:
            bw = 0.5 * (s_w.index_select(0, bu) + s_w.index_select(0, bv))
            bw = torch.where(pi_sqe_mask(state.species, bu, bv, n), bw * self.pi_sqe_scale, bw)
        else: bw = torch.zeros(0, device=dev, dtype=dt)  # noqa: E701
        if u.numel() > 0:
            excl = _ph.exclusion_mask_12_13(n, tp, u, v, dt)
            ap6 = (alpha_eff.index_select(0, u) * alpha_eff.index_select(0, v)).clamp_min(1e-8).pow(1.0 / 6.0)  # noqa: E501
            u_th = r / ap6; _, f_e, f_t = thole_damping(u_th, self.thole_a)  # noqa: E702
            f_e, f_t = apply_pi_gated_thole(state.species, tp, u, v, u_th, f_e, f_t, unsat)
            r_s = r.clamp_min(1e-3); r2 = r_s * r_s; r3 = r2 * r_s  # noqa: E702
            c_e, c_t = f_e * f_cut * excl / r3, 3.0 * f_t * f_cut * excl / (r3 * r2)
            pu_d, pv_d = (disp * dipoles_perm.index_select(0, u)).sum(-1), (disp * dipoles_perm.index_select(0, v)).sum(-1)  # noqa: E501
        else: c_e = c_t = pu_d = pv_d = torch.zeros(0, device=dev, dtype=dt)  # noqa: E701
        with torch.no_grad():
            q0_d, jd, ced, ctd, dd, dp_d = q0.detach(), j_edge.detach(), c_e.detach(), c_t.detach(), disp.detach(), dipoles_perm.detach()  # noqa: E501
            e_perm_d = torch.zeros((n, 3), device=dev, dtype=dt)
            if u.numel() > 0:
                e_perm_d.index_add_(0, u, (ctd * pv_d.detach()).unsqueeze(-1) * dd - ced.unsqueeze(-1) * dp_d.index_select(0, v))  # noqa: E501
                e_perm_d.index_add_(0, v, (ctd * pu_d.detach()).unsqueeze(-1) * dd - ced.unsqueeze(-1) * dp_d.index_select(0, u))  # noqa: E501
            if use_longrange: e_perm_d = e_perm_d + kernel.e_field_quad.detach()  # noqa: E701
            has_q0 = mm_charges is not None or state.charges is not None or state.total_charge != 0
            jq0, e_q0 = (eta.detach() * q0_d if has_q0 else torch.zeros(n, device=dev, dtype=dt)), torch.zeros((n, 3), device=dev, dtype=dt)  # noqa: E501
            if has_q0 and u.numel() > 0:
                q0u, q0v = q0_d.index_select(0, u), q0_d.index_select(0, v)
                jq0.index_add_(0, u, jd * q0v).index_add_(0, v, jd * q0u)
                e_q0.index_add_(0, v, (ced * q0u).unsqueeze(-1) * dd).index_add_(0, u, -(ced * q0v).unsqueeze(-1) * dd)  # noqa: E501
            if has_q0 and pme is not None: jq0 = jq0 + pme.apply_j(q0_d)  # noqa: E701
            pot0 = chi_eff.detach() + jq0
            rr_d, ok_f = (onsager[0].detach(), float(onsager[1].detach().item())) if onsager is not None else (None, 0.0)  # noqa: E501
            if rr_d is not None and ok_f > 0.0:
                m0_d = (q0_d.unsqueeze(-1) * rr_d + dp_d).sum(0)
                e_perm_d = e_perm_d + ok_f * m0_d; pot0 = pot0 - KE_EV_ANG * ok_f * (rr_d @ m0_d)  # noqa: E702
            elif rr_d is not None and ok_f < 0.0 and has_q0:
                pot0 = pot0 + rr_d @ q0_d
            rhs_p = -bw.detach() * (pot0.index_select(0, bu) - pot0.index_select(0, bv)) if n_e > 0 else bw.detach()  # noqa: E501
            rhs_v = KE_EV_ANG * (s_w.detach().unsqueeze(-1) * (e_perm_d + e_q0)).reshape(-1)
            rhs = torch.cat([rhs_p, rhs_v])
            x0 = self.aspc.predict(state.positions, rhs.numel()) if self.use_aspc else None
            sol, iters = _ph.solve_pol_matrix_free(n, tp, bw.detach(), eta.detach(), 1.0 / alpha_eff.detach().clamp_min(1e-6), s_w.detach(), u, v, jd, ced, ctd, dd, pme, self.kappa_sqe, KE_EV_ANG, rhs, x0=x0, onsager_r_rel=rr_d, onsager_k=ok_f)  # noqa: E501
            self.last_pcg_iters = iters
            if self.use_aspc: self.aspc.record(state.positions, sol)  # noqa: E701
            p_star, v_star = sol[:n_e], sol[n_e:].reshape(n, 3)
        q_star = q0.index_add(0, bu, bw * p_star).index_add(0, bv, -bw * p_star) if n_e > 0 else q0
        jq_s = torch.zeros(n, device=dev, dtype=dt)
        if u.numel() > 0: jq_s = jq_s.index_add(0, u, j_edge * q_star.index_select(0, v)).index_add(0, v, j_edge * q_star.index_select(0, u))  # noqa: E501,E701
        if pme is not None: jq_s = jq_s + pme.apply_j(q_star)  # noqa: E701
        e_sqe_a = chi_eff * q_star + 0.5 * eta * (q_star * q_star) + 0.5 * q_star * jq_s
        if n_e > 0:
            eb = 0.5 * self.kappa_sqe * (p_star * p_star)
            e_sqe_a = e_sqe_a.index_add(0, bu, 0.5 * eb).index_add(0, bv, 0.5 * eb)
        mu_eff, pol_e = s_w.unsqueeze(-1) * v_star, torch.zeros(n, device=dev, dtype=dt)
        if u.numel() > 0:
            mu_u, mu_v = mu_eff.index_select(0, u), mu_eff.index_select(0, v)
            mi_d, mj_d = (mu_u * disp).sum(-1), (mu_v * disp).sum(-1)
            mt = -0.5 * (c_t * mi_d * mj_d - c_e * (mu_u * mu_v).sum(-1))
            eu_p = -(c_t * pv_d * mi_d - c_e * (mu_u * dipoles_perm.index_select(0, v)).sum(-1)) + c_e * q_star.index_select(0, v) * mi_d  # noqa: E501
            ev_p = -(c_t * pu_d * mj_d - c_e * (mu_v * dipoles_perm.index_select(0, u)).sum(-1)) - c_e * q_star.index_select(0, u) * mj_d  # noqa: E501
            pol_e = pol_e.index_add(0, u, eu_p + mt).index_add(0, v, ev_p + mt)
        if use_longrange: pol_e = pol_e - (mu_eff * kernel.e_field_quad).sum(-1)  # noqa: E701
        self_i = 0.5 * (v_star * v_star).sum(-1) / alpha_eff.clamp_min(1e-6)
        e_tot_a = e_sqe_a + KE_EV_ANG * (self_i + pol_e)
        q_out = q_star
        if reconcile_charges and dev.type == "cpu":
            q_rec, _ = reconcile_charges_exact(q_star.detach().numpy().astype(np.float64), state.total_charge)  # noqa: E501
            q_out = q_star + (torch.tensor(q_rec, device=dev, dtype=dt) - q_star.detach())
        return PolarizationOutput(e_tot_a.sum(), e_tot_a, q_out, mu_eff)
