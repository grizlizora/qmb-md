"""Exact split-range O(N log N) PME-FFT + analytical CSR Ewald multipoles & C6 dispersion."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md import contracts as ct
from qmb_md.constants import quintic_band, quintic_cutoff
from qmb_md.contracts import KE_EV_ANG, AtomState
from qmb_md.neighbor_edges import build_differentiable_csr_edges, edge_distances_4d
from qmb_md.pair_helpers import water_atom_mask
from qmb_md.periodic_table import alpha0_ang3, c6_ev_ang6
from qmb_md.pme_fft import PMEBasis, build_open_pme_basis, build_pme_basis
from qmb_md.scalespace_kernels import (
    ewald_csr_derivatives,
    multipole_csr_terms,
    scale_space_gaussian_quadrature,
    tang_toennies_f6,
)
from qmb_md.topology import MolecularTopology, infer_topology

__all__ = [
    "PMEBasis", "ScaleSpaceKernel", "ScaleSpaceLongRange",
    "scale_space_gaussian_quadrature", "tang_toennies_f6",
]

_TRIU_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _triu_pairs(n: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (n, dev)
    if key not in _TRIU_CACHE:
        ij = torch.triu_indices(n, n, offset=1, device=dev)
        _TRIU_CACHE[key] = (ij[0], ij[1])
    return _TRIU_CACHE[key]


@dataclass(frozen=True)
class ScaleSpaceKernel:
    """Matrix-free exact Ewald CSR + 3D B-spline PME-FFT electrostatic & dispersion kernel."""

    n_atoms: int; src: torch.Tensor; dst: torch.Tensor; disp: torch.Tensor  # noqa: E702
    r: torch.Tensor; f_cut: torch.Tensor; j_edge: torch.Tensor; pme: PMEBasis | None  # noqa: E702
    phi_perm: torch.Tensor; e_field_quad: torch.Tensor; e_perm_atoms: torch.Tensor  # noqa: E702
    e_disp_atoms: torch.Tensor

    def apply_j(self, q: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(q)
        if self.src.numel() > 0:
            out = out.index_add(0, self.src, self.j_edge * q[self.dst]).index_add(
                0, self.dst, self.j_edge * q[self.src]
            )
        return out + self.pme.apply_j(q) if self.pme is not None else out


@PUZZLE_REGISTRY.register("long_range_fields", "scale_space_sog_disp")
class ScaleSpaceLongRange(nn.Module):
    """Exact split-range O(N log N) PME-FFT + unattenuated short-range CSR multipoles & C6."""

    def __init__(self, n_slices: int | None = None, b_disp: float = 1.95) -> None:
        super().__init__()
        self.n_slices = 20 if n_slices is None else max(16, int(n_slices))
        self.b_disp = float(b_disp)
        self.c6_org_scale = nn.Parameter(torch.tensor(0.70, dtype=torch.float64))

    def build_kernel(
        self, state: AtomState, dipoles: torch.Tensor, quads: torch.Tensor, alpha_eff: torch.Tensor,
        *, include_multipoles: bool = True, include_dispersion: bool = True,
        topo: MolecularTopology | None = None,
        shared_edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,  # noqa: E501
    ) -> ScaleSpaceKernel:
        pos, n = state.positions, state.n_atoms
        dt, dev = pos.dtype, pos.device
        tp = infer_topology(state) if topo is None else topo
        r_pbc = ct.pbc_min_half_length(state.cell, state.pbc)
        any_pbc = state.cell is not None and any(state.pbc)
        is_3d_pbc = state.cell is not None and all(state.pbc) and r_pbc is not None
        has_w = state.w_coords is not None and bool(torch.any(state.w_coords != 0.0).item())
        use_pme = is_3d_pbc or ((not any_pbc) and (n > 96))
        if is_3d_pbc and r_pbc is not None and state.cell is not None:
            r_cut, alpha = min(5.5, r_pbc), 2.7 / min(5.5, r_pbc); pme: PMEBasis | None = build_pme_basis(pos, state.cell, alpha)  # noqa: E501,E702
        elif use_pme: r_cut, alpha, pme = 5.5, 2.7 / 5.5, build_open_pme_basis(pos, 2.7 / 5.5)  # noqa: E701
        elif any_pbc: r_cut, alpha, pme = (min(5.5, r_pbc) if r_pbc is not None else 5.5), None, None  # noqa: E501,E701
        else:
            span = float((pos.detach().max(0).values - pos.detach().min(0).values).norm().item())
            r_cut, alpha, pme = max(12.0, span + 1.0), None, None
        if has_w and pme is not None and state.w_coords is not None:
            pme = replace(pme, w_scale=quintic_cutoff(state.w_coords.abs(), 6.5))
        ib_s: torch.Tensor | None = None; tt_s: torch.Tensor | None = None  # noqa: E702
        if not any_pbc and not use_pme:
            u, v = _triu_pairs(n, dev); d_h = pos.index_select(0, v) - pos.index_select(0, u); r2, r = edge_distances_4d(state, u, v, d_h)  # noqa: E501,E702
        elif shared_edges is not None and abs(shared_edges[3] - r_cut) < 1e-9:
            u, v, d_h, _, r2, r, ib_s, tt_s = shared_edges
        else:
            u, v, d_h = build_differentiable_csr_edges(state, r_cut, undirected=True)
            r2, r = edge_distances_4d(state, u, v, d_h)
        f_tail = quintic_band(r, 0.85 * r_cut, r_cut) if (use_pme or any_pbc) else torch.ones_like(r)  # noqa: E501
        if r.numel() > 0:
            g0_u, g1, g2, g3, g4 = ewald_csr_derivatives(r, r2, None)
            g0 = (torch.erfc(alpha * r) * g0_u) if alpha is not None else g0_u
            j_edge = KE_EV_ANG * g0 * f_tail
            g1, g2, g3, g4 = g1 * f_tail, g2 * f_tail, g3 * f_tail, g4 * f_tail
        else:
            j_edge = g1 = g2 = g3 = g4 = torch.zeros(0, device=dev, dtype=dt)
        if include_multipoles and u.numel() > 0:
            phi_p, ef_q, e_perm = multipole_csr_terms(n, u, v, d_h, dipoles, quads, g1, g2, g3, g4)
        else:
            z1, z3 = torch.zeros(n, device=dev, dtype=dt), torch.zeros((n, 3), device=dev, dtype=dt)
            phi_p, ef_q, e_perm = z1, z3, z1.clone()
        e_disp = torch.zeros(n, device=dev, dtype=dt)
        if include_dispersion and u.numel() > 0:
            im_i = ib_s if ib_s is not None else torch.nonzero(tp.mol_ids.index_select(0, u) != tp.mol_ids.index_select(0, v), as_tuple=False).reshape(-1)  # noqa: E501
            if im_i.numel() > 0:
                ui, vi = u.index_select(0, im_i), v.index_select(0, im_i)
                ri, r2i, fti = r.index_select(0, im_i), r2.index_select(0, im_i), f_tail.index_select(0, im_i)  # noqa: E501
                a0 = alpha0_ang3(state.species, dt)
                c6 = c6_ev_ang6(state.species, dt) * (alpha_eff / a0) ** 2
                c6_u, c6_v = c6.index_select(0, ui), c6.index_select(0, vi)
                c6_ij = 2.0 * c6_u * c6_v / (c6_u + c6_v).clamp_min(1e-8)
                f6 = tt_s if (tt_s is not None and abs(self.b_disp - 1.95) < 1e-12) else tang_toennies_f6(self.b_disp * ri)  # noqa: E501
                ed_e = -0.5 * fti * c6_ij * f6 / (r2i.clamp_min(1e-12) ** 3)
                if not tp.all_water_3:
                    w_at = water_atom_mask(state.species, tp)
                    ed_e = ed_e * torch.where(w_at.index_select(0, ui) & w_at.index_select(0, vi), torch.ones_like(ed_e), self.c6_org_scale)  # noqa: E501
                e_disp = e_disp.index_add(0, ui, ed_e).index_add(0, vi, ed_e)
        return ScaleSpaceKernel(n, u, v, d_h, r, f_tail, j_edge, pme, phi_p, ef_q, e_perm, e_disp)

    def fixed_charge_energy(self, q: torch.Tensor, kernel: ScaleSpaceKernel) -> torch.Tensor:
        return 0.5 * q * kernel.apply_j(q) + q * kernel.phi_perm + kernel.e_perm_atoms
