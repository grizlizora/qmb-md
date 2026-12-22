"""TriPlusPiThole helpers: smooth cn/unsat, heteroatom E_pen & pi-gated Thole."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from qmb_md.constants import quintic_band
from qmb_md.pair_helpers import water_atom_mask
from qmb_md.periodic_table import rcov_ang
from qmb_md.topology import MolecularTopology


def smooth_cn_unsat(
    species: torch.Tensor, u: torch.Tensor, v: torch.Tensor, r: torch.Tensor, n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth C^2 covalent coordination cn_i and unsaturation unsat_i (C/N/O only)."""
    dt, dev = r.dtype, r.device
    cn = torch.zeros(n, device=dev, dtype=dt)
    if u.numel() > 0:
        rc = rcov_ang(species, dt)
        rc_sum = rc.index_select(0, u) + rc.index_select(0, v)
        w_b = torch.sigmoid(18.0 * (1.32 * rc_sum - r)) * quintic_band(r, 1.95, 2.55)
        cn = cn.index_add(0, u, w_b).index_add(0, v, w_b)
    z0 = torch.zeros_like(cn)
    unsat = torch.where(
        species == 6, torch.sigmoid(6.0 * (3.5 - cn)),
        torch.where(
            species == 7, torch.sigmoid(6.0 * (2.5 - cn)),
            torch.where(species == 8, torch.sigmoid(6.0 * (1.5 - cn)), z0),
        ),
    )
    return cn, unsat


def heteroatom_penetration_atoms(
    n: int, species: torch.Tensor, topo: MolecularTopology | None,
    u: torch.Tensor, v: torch.Tensor, rh: torch.Tensor, r_cap: float,
    unsat: torch.Tensor | None, c_het_pen_raw: torch.Tensor, b_het_pen_raw: torch.Tensor,
) -> torch.Tensor:
    """Short-range heteroatom/pi quantum charge penetration E_pen (0 on water-water/intra)."""
    e_out = torch.zeros(n, device=rh.device, dtype=rh.dtype)
    if u.numel() == 0 or topo is None or topo.all_water_3 or unsat is None:
        return e_out
    w_at = water_atom_mask(species, topo)
    inter_nw = (topo.mol_ids.index_select(0, u) != topo.mol_ids.index_select(0, v)) & ~(
        w_at.index_select(0, u) & w_at.index_select(0, v)
    )
    if not bool(inter_nw.any()):
        return e_out
    idx = torch.nonzero(inter_nw, as_tuple=False).reshape(-1)
    ui, vi, ri = u.index_select(0, idx), v.index_select(0, idx), rh.index_select(0, idx)
    is_no = (species == 7) | (species == 8)
    w_het = torch.where(is_no, torch.ones_like(unsat), 0.25 * unsat)
    c_pen, b_pen = F.softplus(c_het_pen_raw), F.softplus(b_het_pen_raw)
    f_cut = quintic_band(ri, 0.75 * r_cap, r_cap)
    e_e = (
        -0.5 * c_pen * w_het.index_select(0, ui) * w_het.index_select(0, vi)
        * torch.sigmoid(6.0 * (ri - 2.65)) * torch.exp(-b_pen * (ri - 3.0)) * f_cut
    )
    return e_out.index_add(0, ui, e_e).index_add(0, vi, e_e)


def apply_pi_gated_thole(
    species: torch.Tensor, topo: MolecularTopology, u: torch.Tensor, v: torch.Tensor,
    u_th: torch.Tensor, f_e: torch.Tensor, f_t: torch.Tensor, unsat: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth pi-gated Thole: linear (a=0.55) on water/sp3, AMOEBA cubic (0.39) on pi/N."""
    if topo.all_water_3 or u.numel() == 0:
        return f_e, f_t
    w_m = water_atom_mask(species, topo)
    ww = w_m.index_select(0, u) & w_m.index_select(0, v)
    if bool(ww.all()):
        return f_e, f_t
    cu = 0.39 * u_th * u_th * u_th
    ec = torch.exp(-cu)
    fe_c, ft_c = 1.0 - ec, 1.0 - (1.0 + cu) * ec
    if unsat is None:
        return torch.where(ww, f_e, fe_c), torch.where(ww, f_t, ft_c)
    z0 = torch.zeros_like(unsat)
    pi_a = torch.where(
        (species == 7) | (species > 8), torch.ones_like(unsat),
        torch.where((species == 6) | (species == 8), unsat, z0),
    )
    pu, pv = pi_a.index_select(0, u), pi_a.index_select(0, v)
    w_pi = (1.0 - (1.0 - pu) * (1.0 - pv)) * (~ww).to(u_th.dtype)
    return (1.0 - w_pi) * f_e + w_pi * fe_c, (1.0 - w_pi) * f_t + w_pi * ft_c
