"""Water-safe angular H-bond gate & dispersion-balanced universal heavy-element Pauli."""

from __future__ import annotations

import torch

from qmb_md.periodic_table import c6_ev_ang6, eta_ev, rvdw_ang
from qmb_md.scalespace_kernels import tang_toennies_f6
from qmb_md.topology import MolecularTopology
from qmb_md.torsions import _mic_vec


def water_atom_mask(species: torch.Tensor, topo: MolecularTopology) -> torch.Tensor:
    """Boolean mask [N]: True iff atom belongs to a 3-atom H2O molecule (sum Z == 10)."""
    n, dev = species.shape[0], species.device
    if topo.all_water_3:
        return torch.ones(n, device=dev, dtype=torch.bool)
    if topo.n_mols == 0:
        return torch.zeros(n, device=dev, dtype=torch.bool)
    m_ids = topo.mol_ids
    cnt = torch.zeros(topo.n_mols, device=dev, dtype=torch.int64).index_add_(
        0, m_ids, torch.ones(n, device=dev, dtype=torch.int64)
    )
    z_sum = torch.zeros(topo.n_mols, device=dev, dtype=torch.int64).index_add_(
        0, m_ids, species.to(torch.int64)
    )
    return ((cnt == 3) & (z_sum == 10)).index_select(0, m_ids)


def polar_h_donor_index(n: int, species: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
    """Return [N] int64 mapping each polar H (bonded to N/O) to its donor heavy atom, else -1."""
    don = torch.full((n,), -1, device=species.device, dtype=torch.int64)
    if bonds.shape[0] == 0: return don  # noqa: E701
    bu, bv = bonds[:, 0], bonds[:, 1]
    su, sv = species.index_select(0, bu), species.index_select(0, bv)
    m_u, m_v = (su == 1) & ((sv == 7) | (sv == 8)), (sv == 1) & ((su == 7) | (su == 8))
    if bool(m_u.any()): don[bu[m_u]] = bv[m_u]  # noqa: E701
    if bool(m_v.any()): don[bv[m_v]] = bu[m_v]  # noqa: E701
    return don


def apply_universal_pauli(
    species: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
    rh: torch.Tensor, e_hcno: torch.Tensor,
) -> torch.Tensor:
    """Dispersion-balanced Born-Mayer Pauli repulsion on non-HCNO pairs (HCNO bit-identical)."""
    hcno = (species == 1) | (species == 6) | (species == 7) | (species == 8)
    both = hcno[u] & hcno[v]
    if bool(both.all()):
        return e_hcno
    dt = rh.dtype
    rv, c6, eta = rvdw_ang(species, dt), c6_ev_ang6(species, dt), eta_ev(species, dt)
    r0 = rv[u] + rv[v]
    c6_uv = (2.0 * c6[u] * c6[v]) / (c6[u] + c6[v]).clamp_min(1e-12)
    b_uv = 0.48 * (eta[u].sqrt() + eta[v].sqrt())
    amp = 1.8 * (6.0 * c6_uv / (b_uv * r0.pow(7))) * tang_toennies_f6(1.95 * r0)
    e_univ = amp * torch.exp((b_uv * (r0 - rh)).clamp_max(60.0))
    return torch.where(both, e_hcno, e_univ)


def angular_hb_scale(
    pos: torch.Tensor, species: torch.Tensor, cell: torch.Tensor | None,
    pbc: tuple[bool, bool, bool], topo: MolecularTopology,
    uh: torch.Tensor, vh: torch.Tensor, u_is_h: torch.Tensor,
    hb_org_scale: torch.Tensor, hb_n_scale: torch.Tensor,
) -> torch.Tensor:
    """C^inf angular gate ((1-cos(DHA))/2)^2 + donor-only N scale (1.0 on water-water pairs)."""
    dt = pos.dtype
    if topo.all_water_3:
        return torch.ones(uh.shape[0], device=pos.device, dtype=dt)
    w_mask = water_atom_mask(species, topo)
    ww = w_mask.index_select(0, uh) & w_mask.index_select(0, vh)
    if bool(ww.all()):
        return torch.ones(uh.shape[0], device=pos.device, dtype=dt)
    don = polar_h_donor_index(species.shape[0], species, topo.bonds)
    h_idx = torch.where(u_is_h, uh, vh)
    a_idx = torch.where(u_is_h, vh, uh)
    d_idx = don.index_select(0, h_idx)
    valid = d_idx >= 0
    d_safe = d_idx.clamp_min(0)
    v_hd = _mic_vec(pos.index_select(0, d_safe) - pos.index_select(0, h_idx), cell, pbc)
    v_ha = _mic_vec(pos.index_select(0, a_idx) - pos.index_select(0, h_idx), cell, pbc)
    u_hd = v_hd / torch.sqrt((v_hd * v_hd).sum(dim=-1, keepdim=True) + 1e-18)
    u_ha = v_ha / torch.sqrt((v_ha * v_ha).sum(dim=-1, keepdim=True) + 1e-18)
    g_ang = torch.where(valid, (0.5 * (1.0 - (u_hd * u_ha).sum(dim=-1))).pow(2), 1.0)
    is_n_don = valid & (species.index_select(0, d_safe) == 7)
    s_non_ww = g_ang * hb_org_scale * torch.where(is_n_don, hb_n_scale, 1.0)
    return torch.where(ww, torch.ones_like(s_non_ww), s_non_ww)


def pi_sqe_mask(species: torch.Tensor, bu: torch.Tensor, bv: torch.Tensor, n: int) -> torch.Tensor:
    """Boolean [E] mask for polar multiple bonds (C=O, C#N, S=O, P=O, P=S, N=O, sp2 C=N)."""
    dev = species.device
    deg = torch.zeros(n, device=dev, dtype=torch.int64).index_add(0, bu, torch.ones_like(bu)).index_add(0, bv, torch.ones_like(bv))  # noqa: E501
    is_ctr = (species == 6) | (species == 7) | (species == 15) | (species == 16)
    is_term = ((species == 7) | (species == 8) | (species == 16)) & (deg == 1)
    pi_term = (is_term[bu] & is_ctr[bv]) | (is_term[bv] & is_ctr[bu])
    pi_cn = ((species[bu] == 7) & (deg[bu] <= 2) & (species[bv] == 6) & (deg[bv] <= 3)) | ((species[bv] == 7) & (deg[bv] <= 2) & (species[bu] == 6) & (deg[bu] <= 3))  # noqa: E501
    return pi_term | pi_cn


def apply_cubic_thole_nonwater(
    species: torch.Tensor, topo: MolecularTopology, u: torch.Tensor, v: torch.Tensor,
    u_th: torch.Tensor, f_e: torch.Tensor, f_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep linear Thole on water-water edges; apply AMOEBA cubic Thole (a=0.39) elsewhere."""
    if topo.all_water_3: return f_e, f_t  # noqa: E701
    w_m = water_atom_mask(species, topo); ww = w_m.index_select(0, u) & w_m.index_select(0, v)  # noqa: E501,E702
    if bool(ww.all()): return f_e, f_t  # noqa: E701
    cu = 0.39 * u_th * u_th * u_th; ec = torch.exp(-cu)  # noqa: E702
    return torch.where(ww, f_e, 1.0 - ec), torch.where(ww, f_t, 1.0 - (1.0 + cu) * ec)


def heavy_intra_rcut(species: torch.Tensor, ua: torch.Tensor, va: torch.Tensor, dt: torch.dtype) -> torch.Tensor:  # noqa: E501
    """1.85 A cutoff for HCNO intramolecular pairs; 1.40*(r_cov_u + r_cov_v) for heavy atoms."""
    from qmb_md.periodic_table import rcov_ang
    hcno = (species == 1) | (species == 6) | (species == 7) | (species == 8)
    rc = rcov_ang(species, dt)
    return torch.where(hcno[ua] & hcno[va], 1.85, 1.40 * (rc[ua] + rc[va]))


def nonwater_inter_pauli_env(
    species: torch.Tensor, topo: MolecularTopology, u_i: torch.Tensor, v_i: torch.Tensor,
    r_i: torch.Tensor, fc_i: torch.Tensor, r_cap: float,
) -> torch.Tensor:
    """Keep adaptive fc_i on water-water pairs; use fixed rho-free quintic_cutoff elsewhere."""
    if topo.all_water_3 or u_i.numel() == 0:
        return fc_i
    from qmb_md.constants import quintic_cutoff
    w_at = water_atom_mask(species, topo)
    return torch.where(w_at[u_i] & w_at[v_i], fc_i, quintic_cutoff(r_i, 0.84 * r_cap))


