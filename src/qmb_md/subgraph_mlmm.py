"""Exact O(N_QM) conservative subgraph extractor & hybrid evaluator for ML/MM."""

from __future__ import annotations

import math

import torch

from qmb_md import classical_mm as cm
from qmb_md.contracts import KE_EV_ANG, AtomState, check_finite
from qmb_md.energy_head import QMBMDPotential
from qmb_md.periodic_table import chi_ev, eta_ev
from qmb_md.topology import MolecularTopology, infer_topology


def build_halo_subgraph(
    st: AtomState, tp: MolecularTopology, s_w: torch.Tensor, r_halo: float,
) -> tuple[AtomState, MolecularTopology, torch.Tensor, torch.Tensor] | None:
    """Extract whole-molecule halo H = Q U N_{r_halo}(Q) if |H| < 0.6*N and N >= 100."""
    n = st.n_atoms
    if n < 100:
        return None
    q_mask = s_w.detach() > 0.0
    if not bool(q_mask.any()):
        return None
    pos_d = st.positions.detach()
    q_pos = pos_d[q_mask]
    use_pbc = st.cell is not None and any(st.pbc)
    if use_pbc and st.cell is not None:
        c = st.cell.detach().to(dtype=pos_d.dtype, device=pos_d.device)
        ic = torch.linalg.inv(c)
        pm = torch.tensor(st.pbc, device=pos_d.device, dtype=pos_d.dtype)
        q_rel = q_pos - q_pos[0:1]
        q_unw = q_pos[0:1] + (q_rel - (torch.round(q_rel @ ic) * pm) @ c)
        q_ctr = q_unw.mean(dim=0, keepdim=True)
        q_rad = float((q_unw - q_ctr).norm(dim=-1).max().item()) + r_halo + 0.5
        d_ctr = pos_d - q_ctr
        d_ctr = d_ctr - (torch.round(d_ctr @ ic) * pm) @ c
    else:
        q_ctr = q_pos.mean(dim=0, keepdim=True)
        q_rad = float((q_pos - q_ctr).norm(dim=-1).max().item()) + r_halo + 0.5
        d_ctr = pos_d - q_ctr
    cand = torch.nonzero(q_mask | ((d_ctr * d_ctr).sum(dim=-1) <= q_rad * q_rad), as_tuple=False).reshape(-1)  # noqa: E501
    dc_cand, dc_q = d_ctr.index_select(0, cand), d_ctr[q_mask]
    diff = dc_cand.unsqueeze(1) - dc_q.unsqueeze(0)
    if use_pbc and st.cell is not None:
        diff = diff - (torch.round(diff @ ic) * pm) @ c
    d2_min = (diff * diff).sum(dim=-1).min(dim=1).values
    in_halo = q_mask.clone()
    in_halo[cand[d2_min <= (r_halo * r_halo)]] = True
    h_mols = torch.unique(tp.mol_ids[in_halo])
    mol_in = torch.zeros(tp.n_mols, device=pos_d.device, dtype=torch.bool)
    mol_in[h_mols] = True
    h_idx = torch.nonzero(mol_in[tp.mol_ids], as_tuple=False).reshape(-1)
    if int(h_idx.numel()) >= int(0.60 * n):
        return None
    n_h = int(h_idx.numel())
    g2l = torch.full((n,), -1, device=pos_d.device, dtype=torch.int64)
    g2l[h_idx] = torch.arange(n_h, device=pos_d.device, dtype=torch.int64)
    if tp.bonds.shape[0] > 0:
        bu, bv = g2l[tp.bonds[:, 0]], g2l[tp.bonds[:, 1]]
        bm = (bu >= 0) & (bv >= 0)
        bonds_h = torch.stack([bu[bm], bv[bm]], dim=-1)
    else:
        bonds_h = tp.bonds
    mol_g2l = torch.full((tp.n_mols,), -1, device=pos_d.device, dtype=torch.int64)
    mol_g2l[h_mols] = torch.arange(int(h_mols.numel()), device=pos_d.device, dtype=torch.int64)
    mol_h = mol_g2l[tp.mol_ids[h_idx]]
    ch_h = st.charges[h_idx] if st.charges is not None else None
    masses_h = st.masses[h_idx] if st.masses is not None else None
    q_tot_h = float(ch_h.sum().item()) if ch_h is not None else float(st.total_charge)
    st_h = AtomState(
        st.positions[h_idx], st.species[h_idx], charges=ch_h, masses=masses_h,
        cell=st.cell, pbc=st.pbc, mol_ids=mol_h, bonds=bonds_h, total_charge=q_tot_h,
    )
    return st_h, infer_topology(st_h), s_w[h_idx], h_idx


def evaluate_subgraph_mlmm(
    ml: QMBMDPotential, mm: cm.ClassicalWaterMM, water_ml_zero: float,
    st: AtomState, tp: MolecularTopology, s_w: torch.Tensor,
    st_h: AtomState, tp_h: MolecularTopology, s_wh: torch.Tensor, h_idx: torch.Tensor,
    *, surprise: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact conservative subtractive embedding: E_MM(full) + [E_HYB(H; s_w) - E_HYB(H; 0)]."""
    dt, dev = st.positions.dtype, st.positions.device
    z0 = torch.zeros((), device=dev, dtype=dt)
    e_mm_full = mm.energy_fast(st, topo=tp)
    q_mm_h = mm.mm_charges(st, tp).index_select(0, h_idx)

    sr = ml.short_range(st_h, topo=tp_h)
    dip_s, quad_s = sr.dipoles_perm * s_wh.unsqueeze(-1), sr.quads_perm * s_wh.unsqueeze(-1)
    kern = ml.long_range.build_kernel(
        st_h, dip_s, quad_s, sr.alpha_eff,
        include_multipoles=ml.use_longrange, include_dispersion=ml.use_dispersion,
        topo=tp_h, shared_edges=sr.csr_edges,
    )
    mm_loc_h, _ = mm.atomic_energies(st_h, topo=tp_h, include_coul=False)
    if ml.use_polarization:
        pol = ml.polarization(
            st_h, kern, sr.alpha_eff, sr.chi_shift, dip_s, topo=tp_h, ml_weights=s_wh,
            mm_charges=q_mm_h, use_longrange=ml.use_longrange, unsat=sr.unsat,
        )
        e_el_hyb = pol.e_elec_pol + kern.e_perm_atoms.sum()
        chi_h, eta_h = chi_ev(st_h.species, dt) + sr.chi_shift, eta_ev(st_h.species, dt)
        jq0 = torch.zeros(st_h.n_atoms, device=dev, dtype=dt)
        if ml.use_longrange and kern.src.numel() > 0:
            sig = (KE_EV_ANG * math.sqrt(2.0 / math.pi)) / eta_h
            u, v, r = kern.src, kern.dst, kern.r
            je = kern.j_edge - KE_EV_ANG * torch.erfc(r / torch.sqrt(sig[u] ** 2 + sig[v] ** 2)) / r * kern.f_cut  # noqa: E501
            jq0 = jq0.index_add(0, u, je * q_mm_h[v]).index_add(0, v, je * q_mm_h[u])
        if ml.use_longrange and kern.pme is not None:
            jq0 = jq0 + kern.pme.apply_j(q_mm_h)
        e_el_ref = (chi_h * q_mm_h + 0.5 * eta_h * (q_mm_h * q_mm_h) + 0.5 * q_mm_h * jq0).sum()
    elif ml.use_longrange:
        q_hyb = (1.0 - s_wh) * q_mm_h + s_wh * ml._baseline_charges(st_h, tp_h)
        e_el_hyb = ml.long_range.fixed_charge_energy(q_hyb, kern).sum()
        e_el_ref = (0.5 * q_mm_h * kern.apply_j(q_mm_h)).sum()
    else:
        e_el_hyb = e_el_ref = z0

    fa = ml.fast_adapter
    e_adapt = fa(sr.inv16 if fa.base.in_features == 16 else sr.m13_state.data, surprise=surprise).squeeze(-1) if fa is not None else torch.zeros_like(sr.e_atoms)  # noqa: E501
    act = s_wh.detach() > 0.0
    inv_act = sr.inv16[act]
    e_imm = ml.immune_guard.soft_wall_energy(inv_act) if (ml.immune_guard and inv_act.shape[0] > 0) else z0  # noqa: E501
    d_loc = (s_wh * (sr.e_atoms + kern.e_disp_atoms + e_adapt - mm_loc_h)).sum()
    e_zero = water_ml_zero * (s_wh * cm.water_oxygen_mask(st_h, tp_h)).sum()
    e_tot = check_finite(e_mm_full + d_loc + (e_el_hyb - e_el_ref) + e_imm - e_zero, "e_mlmm_sub")
    return e_tot, inv_act.detach()
