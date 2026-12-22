"""O(N*z) Rust-wired 3-shell M13 layer: 0.0 dimer leakage, bounded Prism & 3B ATM (W1/W2)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md import contracts as ct
from qmb_md.constants import quintic_cutoff
from qmb_md.contracts import AtomState, Multivector13
from qmb_md.manybody_coop import mol_grouped_shells_and_atm, pack_m13_shell, pack_m13_shell_half
from qmb_md.multivector_m13 import m13_invariants, m13_product, vec_outer_sym0
from qmb_md.neighbor_edges import build_differentiable_csr_edges, edge_distances_4d, soft_min
from qmb_md.pair_helpers import heavy_intra_rcut, nonwater_inter_pauli_env, water_atom_mask
from qmb_md.pair_pen import smooth_cn_unsat
from qmb_md.pair_terms import DifferentiablePairTerms
from qmb_md.periodic_table import alpha0_ang3, chi_ev, rcov_ang
from qmb_md.pol_helpers import exclusion_mask_12_13
from qmb_md.scalespace_kernels import tang_toennies_f6
from qmb_md.topology import MolecularTopology, infer_topology

__all__ = ["ManyBodyM13Layer", "ShortRangeReadout", "quintic_cutoff"]


@dataclass(frozen=True)
class ShortRangeReadout:
    e_sr: torch.Tensor; e_atoms: torch.Tensor; e_coop: torch.Tensor  # noqa: E702
    dipoles_perm: torch.Tensor; quads_perm: torch.Tensor; alpha_eff: torch.Tensor  # noqa: E702
    chi_shift: torch.Tensor; m13_state: Multivector13; inv16: torch.Tensor  # noqa: E702
    bivector_cross: torch.Tensor; chirality: torch.Tensor; topo: MolecularTopology  # noqa: E702
    csr_edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]  # noqa: E501
    unsat: torch.Tensor | None = None


@PUZZLE_REGISTRY.register("many_body_terms", "m13_density_2b3b4b")
class ManyBodyM13Layer(nn.Module):
    """Sparse O(N*z) molecular-grouped M13 layer with 0.0 dimer e_coop & 3B ATM repulsion."""

    def __init__(
        self, r_max: float = 5.5, *, use_m13_quadrupole: bool = True,
        adaptive_cutoff: bool = True, force_python_neighbors: bool = False,
    ) -> None:
        super().__init__()
        self.r_max, self.use_m13_quadrupole, self.adaptive_cutoff, self.force_python_neighbors = float(r_max), bool(use_m13_quadrupole), bool(adaptive_cutoff), bool(force_python_neighbors)  # noqa: E501
        self.pairs = DifferentiablePairTerms()
        self.w_coop3, self.w_quad, self.w_biv, self.w_chir = nn.Parameter(torch.tensor(-0.01971, dtype=torch.float64)), nn.Parameter(torch.tensor(-0.15935, dtype=torch.float64)), nn.Parameter(torch.tensor(-0.60302, dtype=torch.float64)), nn.Parameter(torch.tensor(-0.38490, dtype=torch.float64))  # noqa: E501
        self.rho0_raw, self.c_atm_raw = nn.Parameter(torch.tensor(0.63081, dtype=torch.float64)), nn.Parameter(torch.tensor(-2.64615, dtype=torch.float64))  # noqa: E501
        self.c_dip_cov, self.c_dip_ind = nn.Parameter(torch.tensor(0.065, dtype=torch.float64)), nn.Parameter(torch.tensor(0.014, dtype=torch.float64))  # noqa: E501
        self.c_quad_cov, self.c_quad_ind = nn.Parameter(torch.tensor(0.035, dtype=torch.float64)), nn.Parameter(torch.tensor(0.009, dtype=torch.float64))  # noqa: E501
        self.c_dip_org_scale, self.c_quad_org_scale, self.alpha_org_contract, self.chi_m13_org, self.c_quad_pi = nn.Parameter(torch.tensor(1.0, dtype=torch.float64)), nn.Parameter(torch.tensor(1.0, dtype=torch.float64)), nn.Parameter(torch.tensor(0.05, dtype=torch.float64)), nn.Parameter(torch.tensor(0.0, dtype=torch.float64)), nn.Parameter(torch.tensor(0.10, dtype=torch.float64))  # noqa: E501

    def forward(
        self, state: AtomState, topo: MolecularTopology | None = None,
        *, need_m13_state: bool = True, need_inv16: bool = True,
    ) -> ShortRangeReadout:
        dt, dev, n = state.positions.dtype, state.positions.device, state.n_atoms
        tp = infer_topology(state) if topo is None else topo
        r_pbc = ct.pbc_min_half_length(state.cell, state.pbc)
        r_cap = min(self.r_max, r_pbc) if r_pbc is not None else self.r_max
        u, v, d_h = build_differentiable_csr_edges(state, r_cap, force_python=self.force_python_neighbors, undirected=True)  # noqa: E501
        r2, r = edge_distances_4d(state, u, v, d_h)
        rho = torch.zeros(n, device=dev, dtype=dt)
        if u.numel() > 0:
            fc0 = quintic_cutoff(r, r_cap)
            rho = rho.index_add(0, u, fc0).index_add(0, v, fc0)
            if self.adaptive_cutoff:
                rcov = rcov_ang(state.species, dt)
                adapt = 0.80 + 0.20 * torch.sigmoid(0.35 * (6.0 - rho))
                p_sc = 0.88 + 0.12 * (rcov.index_select(0, u) + rcov.index_select(0, v)) / 1.32
                f_c = quintic_cutoff(r, soft_min(r_cap * 0.5 * (adapt.index_select(0, u) + adapt.index_select(0, v)) * p_sc, r_cap))  # noqa: E501
            else: f_c = fc0  # noqa: E701
        else: fc0 = f_c = r  # noqa: E701
        u_h, iq = d_h / r.unsqueeze(-1), self.use_m13_quadrupole
        q_h = vec_outer_sym0(u_h, u_h) if iq else d_h.new_zeros((r.numel(), 5))
        ib = tp.mol_ids.index_select(0, u) != tp.mol_ids.index_select(0, v) if u.numel() > 0 else u.new_zeros(0).bool()  # noqa: E501
        ib_i, ia_i = torch.nonzero(ib, as_tuple=False).reshape(-1), torch.nonzero(~ib, as_tuple=False).reshape(-1)  # noqa: E501
        ua, va = u.index_select(0, ia_i), v.index_select(0, ia_i)
        rc_in: torch.Tensor | float = 1.85 if (tp.all_hcno or ua.numel() == 0) else heavy_intra_rcut(state.species, ua, va, dt)  # noqa: E501
        a_in = pack_m13_shell_half(n, ua, va, u_h.index_select(0, ia_i), quintic_cutoff(r.index_select(0, ia_i), rc_in), q_h.index_select(0, ia_i), dev, dt)  # noqa: E501
        chi_n, a0 = chi_ev(state.species, dt) / 8.741, alpha0_ang3(state.species, dt)
        u_i, v_i, r_i, fc_i, uh_i, qh_i = u.index_select(0, ib_i), v.index_select(0, ib_i), r.index_select(0, ib_i), f_c.index_select(0, ib_i), u_h.index_select(0, ib_i), q_h.index_select(0, ib_i)  # noqa: E501
        si, di, ui, qi = torch.cat([u_i, v_i]), torch.cat([v_i, u_i]), torch.cat([uh_i, -uh_i]), torch.cat([qh_i, qh_i])  # noqa: E501
        e9_ib = torch.cat([si.new_ones((si.shape[0], 1), dtype=dt), ui, qi], dim=-1)
        e1, e2 = 0.34 * torch.exp(-0.55 * (r_i - 2.35).pow(2)) * fc_i, 0.32 * torch.exp(-0.50 * (r_i - 3.15).pow(2)) * fc_i  # noqa: E501
        e3, tt_i = 0.28 * torch.exp(-0.45 * (r_i - 3.85).pow(2)) * fc_i, tang_toennies_f6(1.95 * r_i)  # noqa: E501
        wa_b, chi_d = fc_i * tt_i / (r_i * r_i * r_i + 0.5), chi_n.index_select(0, di)
        w1, w2 = torch.cat([e1, e1]), torch.cat([e2, e2]) * (0.6 + 0.8 * chi_d)
        w3, wa = torch.cat([e3, e3]) * (1.2 - 0.5 * chi_d), torch.cat([wa_b, wa_b]) * a0.index_select(0, di).sqrt()  # noqa: E501
        a1, b2_s, b2_c, e_atm = mol_grouped_shells_and_atm(n, tp, si, di, e9_ib, qi, w1, w2, wa, a0, self.c_atm_raw, include_quad=iq, need_full=need_m13_state or need_inv16)  # noqa: E501
        if need_m13_state:
            b3_c = m13_product(b2_c, Multivector13(a_in.data + pack_m13_shell(n, si, ui, w3, qi, dev, dt, e9=e9_ib).data), include_quad=iq)  # noqa: E501
            chir = b3_c.trivector
        else:
            a3_v = torch.zeros((n, 3), device=dev, dtype=dt).index_add_(0, si, w3.unsqueeze(-1) * ui)  # noqa: E501
            chir, b3_c = (b2_c.bivector * (a_in.vector + a3_v)).sum(-1, keepdim=True), b2_c
        rho0, iv_c2, i3_t2 = F.softplus(self.rho0_raw), (b2_c.bivector * b2_c.bivector).sum(-1), chir.squeeze(-1).pow(2)  # noqa: E501
        iv_s5 = (b2_s.quadrupole * b2_s.quadrupole).sum(-1) if iq else torch.zeros(n, device=dev, dtype=dt)  # noqa: E501
        if need_inv16:
            iv4 = m13_invariants(Multivector13(torch.stack([b2_s.data, b2_c.data, a_in.data, a1.data])), include_quad=iq)  # noqa: E501
            vb_c, inv16 = (b2_c.vector * b2_c.bivector).sum(-1) * chir.squeeze(-1), torch.cat([iv4[0] + iv4[2], iv4[1] + iv4[3]], -1)  # noqa: E501
            inv16[:, 2], inv16[:, 3], inv16[:, 4], inv16[:, 11], inv16[:, 12] = iv_c2, i3_t2, vb_c, i3_t2, vb_c  # noqa: E501
            i0, i1, i5 = inv16[..., 0], inv16[..., 1], inv16[..., 5]
        else:
            i0, i1 = b2_s.scalar.squeeze(-1) + a_in.scalar.squeeze(-1), (b2_s.vector * b2_s.vector).sum(-1) + (a_in.vector * a_in.vector).sum(-1)  # noqa: E501
            i5, inv16 = iv_s5 + ((a_in.quadrupole * a_in.quadrupole).sum(-1) if iq else 0.0), torch.empty((n, 0), device=dev, dtype=dt)  # noqa: E501
        e_coop = self.w_coop3 * rho0 * torch.tanh(b2_s.scalar.squeeze(-1) / rho0) + self.w_quad * rho0 * torch.tanh(iv_s5 / rho0) + self.w_biv * rho0 * torch.tanh(iv_c2 / rho0) + self.w_chir * (i3_t2 / (1.0 + i3_t2)) + e_atm  # noqa: E501
        e_pair, fn_i = self.pairs.covalent_energy(state, tp), nonwater_inter_pauli_env(state.species, tp, u_i, v_i, r_i, fc_i, r_cap)  # noqa: E501
        un, vn, rn, fn, n_hb = u_i, v_i, r_i, fn_i, int(u_i.shape[0]); sw_nb: torch.Tensor | float = 1.0  # noqa: E501,E702
        if ia_i.numel() > 0 and not tp.all_water_3:
            m14_i = torch.nonzero(exclusion_mask_12_13(n, tp, ua, va, dt) > 0.5, as_tuple=False).reshape(-1)  # noqa: E501
            if m14_i.numel() > 0:
                g14 = ia_i.index_select(0, m14_i)
                is14 = torch.isin(u.index_select(0, g14) * n + v.index_select(0, g14), torch.minimum(tp.dihedrals[:, 0], tp.dihedrals[:, 3]) * n + torch.maximum(tp.dihedrals[:, 0], tp.dihedrals[:, 3])) if (tp.dihedrals is not None and tp.dihedrals.shape[0] > 0) else torch.zeros(g14.shape[0], device=dev, dtype=torch.bool)  # noqa: E501
                g_hi, g_lo = g14[~is14], g14[is14]; g_ord = torch.cat([g_hi, g_lo]); n_hb += int(g_hi.shape[0])  # noqa: E501,E702
                un, vn, rn, fn = torch.cat([u_i, u.index_select(0, g_ord)]), torch.cat([v_i, v.index_select(0, g_ord)]), torch.cat([r_i, r.index_select(0, g_ord)]), torch.cat([fn_i, fc0.index_select(0, g_ord)])  # noqa: E501
                sw_nb = torch.cat([torch.ones(n_hb, device=dev, dtype=dt), torch.full((g_lo.shape[0],), 0.5, device=dev, dtype=dt)])  # noqa: E501
        unsat, w_at = (None, None) if tp.all_water_3 else (smooth_cn_unsat(state.species, u, v, r, n)[1], water_atom_mask(state.species, tp))  # noqa: E501
        if un.numel() > 0:
            rho_hb = rho if (tp.all_water_3 or w_at is None) else torch.where(w_at, rho, torch.zeros(n, device=dev, dtype=dt).index_add(0, u_i, fc_i).index_add(0, v_i, fc_i) + 1.85)  # noqa: E501
            e_pair = e_pair + self.pairs.nonbonded_atoms_half(n, state.species, un, vn, rn, fn, rho_hb, tp.polar_h, steric_scale=sw_nb, all_hcno=tp.all_hcno, n_inter=n_hb, all_water_3=tp.all_water_3, state=state, topo=tp, unsat=unsat, r_cap=r_cap)  # noqa: E501
        chi_w, is_cn = (F.softplus(8.0 * (chi_n - 0.58)) / 3.4).unsqueeze(-1), ((state.species == 6) | (state.species == 7)).unsqueeze(-1)  # noqa: E501
        vn_s, qn_s = torch.sqrt(1.0 + (b2_s.vector * b2_s.vector).sum(-1, keepdim=True)), torch.sqrt(1.0 + (b2_s.quadrupole * b2_s.quadrupole).sum(-1, keepdim=True))  # noqa: E501
        dip = self.c_dip_cov * torch.where(is_cn, self.c_dip_org_scale, 1.0) * chi_w * a_in.vector + self.c_dip_ind * b2_s.vector / vn_s  # noqa: E501
        quad = (self.c_quad_cov * torch.where(is_cn, self.c_quad_org_scale, 1.0) * chi_w * a_in.quadrupole + self.c_quad_ind * b2_s.quadrupole / qn_s) if iq else torch.zeros((n, 5), device=dev, dtype=dt)  # noqa: E501
        if iq and not tp.all_hcno: quad = quad + 0.25 * torch.relu(a0 - 0.8).unsqueeze(-1) * (((state.species >= 15) & (state.species <= 54) & (chi_n * 8.741 >= 5.5)).to(dt).unsqueeze(-1)) * a_in.quadrupole  # noqa: E501,E701
        a_w, chi0 = a0 * (1.0 + 0.06 * torch.tanh(0.4 * i0)), 0.045 * torch.tanh(0.4 * i1 - 0.3 * i5)  # noqa: E501
        if iq and w_at is not None and unsat is not None: quad = quad + (self.c_quad_pi * unsat * (~w_at).to(dt)).unsqueeze(-1) * a_in.quadrupole  # noqa: E501,E701
        alpha_eff = a_w if w_at is None else torch.where(w_at, a_w, a0 * (1.0 - self.alpha_org_contract * torch.tanh(0.8 * a_in.scalar.squeeze(-1))))  # noqa: E501
        chi_shift = chi0 if w_at is None else chi0 + torch.where((~w_at) & is_cn.squeeze(-1), self.chi_m13_org * (a_in.quadrupole.pow(2).sum(-1) + 1e-12).sqrt(), torch.zeros_like(i1))  # noqa: E501
        e_atoms = e_pair + e_coop
        return ShortRangeReadout(e_atoms.sum(), e_atoms, e_coop, dip, quad, alpha_eff, chi_shift, b3_c, inv16, b2_c.bivector, chir, tp, (u, v, d_h, r_cap, r2, r, ib_i, tt_i), unsat)  # noqa: E501
