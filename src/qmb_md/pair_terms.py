"""Vectorized differentiable nn.Parameter covalent & nonbonded pair terms (K7, W2)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from qmb_md.contracts import AtomState
from qmb_md.pair_helpers import angular_hb_scale, apply_universal_pauli
from qmb_md.pair_pen import heteroatom_penetration_atoms
from qmb_md.periodic_table import chi_ev, rcov_ang
from qmb_md.topology import MolecularTopology
from qmb_md.torsions import _mic_vec, torsion_and_improper_energy

_SPECIES_LIST = (1, 6, 7, 8)
_Z_TO_IDX = [1] * 119
for _idx, _z in enumerate(_SPECIES_LIST): _Z_TO_IDX[_z] = _idx  # noqa: E701


def _inv_sp(y: float) -> float: return math.log(math.expm1(max(1e-6, y)))  # noqa: E701


class DifferentiablePairTerms(nn.Module):
    """Fully vectorized species-pair Morse, angle, Pauli & bond-order gated H-bond terms."""

    z_map: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("z_map", torch.tensor(_Z_TO_IDX, dtype=torch.int64))
        r0, de, al = torch.full((4, 4), 1.44, dtype=torch.float64), torch.full((4, 4), _inv_sp(3.5), dtype=torch.float64), torch.full((4, 4), _inv_sp(1.9), dtype=torch.float64)  # noqa: E501
        for (i, j), (rv, dv, av) in {
            (0, 3): (0.9572, 4.80, 2.15), (0, 1): (1.0900, 4.30, 1.85), (0, 2): (1.0100, 4.10, 2.00),  # noqa: E501
            (1, 3): (1.4300, 3.70, 1.95), (1, 1): (1.5400, 3.60, 1.85), (1, 2): (1.4700, 3.40, 1.90),  # noqa: E501
            (2, 3): (1.4000, 2.80, 2.00), (0, 0): (0.7414, 4.50, 1.95),
        }.items():
            r0[i, j] = r0[j, i] = rv; de[i, j] = de[j, i] = _inv_sp(dv); al[i, j] = al[j, i] = _inv_sp(av)  # noqa: E501,E702
        self.bond_r0, self.bond_de_raw, self.bond_al_raw = nn.Parameter(r0), nn.Parameter(de), nn.Parameter(al)  # noqa: E501
        c0 = torch.full((4, 4, 4), math.cos(math.radians(109.47)), dtype=torch.float64)
        ka = torch.full((4, 4, 4), _inv_sp(1.80), dtype=torch.float64)
        for (c, i, j), (deg, kv) in {
            (3, 0, 0): (104.52, 2.40), (3, 0, 1): (108.50, 2.20), (1, 0, 0): (109.47, 1.90),
            (1, 0, 3): (109.47, 2.10), (1, 1, 1): (109.47, 2.00), (2, 0, 0): (107.00, 2.10),
        }.items():
            c0[c, i, j] = c0[c, j, i] = math.cos(math.radians(deg)); ka[c, i, j] = ka[c, j, i] = _inv_sp(kv)  # noqa: E501,E702
        self.ang_cos0, self.ang_k_raw = nn.Parameter(c0), nn.Parameter(ka)
        self.tor_k_raw = nn.Parameter(torch.tensor(_inv_sp(0.012), dtype=torch.float64))
        self.imp_k_raw = nn.Parameter(torch.tensor(_inv_sp(0.35), dtype=torch.float64))

        la, pb = torch.full((4, 4), math.log(160.0), dtype=torch.float64), torch.full((4, 4), _inv_sp(3.30), dtype=torch.float64)  # noqa: E501
        for (i, j), (av, bv) in {
            (3, 3): (7.22761, 3.45), (0, 3): (3.77613, 3.55), (0, 0): (2.19358, 3.15),
            (2, 2): (7.41, 3.45), (1, 1): (7.55, 3.35), (0, 2): (3.87, 3.55),
            (0, 1): (4.25, 3.40), (1, 3): (7.39, 3.40), (2, 3): (7.32, 3.45), (1, 2): (7.48, 3.40),
        }.items(): la[i, j] = la[j, i] = av; pb[i, j] = pb[j, i] = _inv_sp(bv)  # noqa: E701,E702
        self.pauli_log_a, self.pauli_b_raw = nn.Parameter(la), nn.Parameter(pb)
        self.hb_depth_raw, self.hb_r0 = nn.Parameter(torch.tensor(-1.10601, dtype=torch.float64)), nn.Parameter(torch.tensor(1.90, dtype=torch.float64))  # noqa: E501
        self.hb_width_raw, self.hb_rho_gate = nn.Parameter(torch.tensor(1.47446, dtype=torch.float64)), nn.Parameter(torch.tensor(8.5, dtype=torch.float64))  # noqa: E501
        self.hb_org_scale, self.hb_n_scale, self.c_het_pen_raw, self.b_het_pen_raw = nn.Parameter(torch.tensor(1.0, dtype=torch.float64)), nn.Parameter(torch.tensor(1.0, dtype=torch.float64)), nn.Parameter(torch.tensor(-3.5, dtype=torch.float64)), nn.Parameter(torch.tensor(2.1, dtype=torch.float64))  # noqa: E501

    def _idx(self, species: torch.Tensor) -> torch.Tensor: return self.z_map[species.clamp(0, 118)]  # noqa: E501,E701

    def covalent_energy(self, state: AtomState, topo: MolecularTopology) -> torch.Tensor:
        pos, n = state.positions, state.n_atoms; dtype, dev = pos.dtype, pos.device  # noqa: E702
        e_atoms, s_idx = torch.zeros(n, device=dev, dtype=dtype), self._idx(state.species)
        hcno = None if topo.all_hcno else ((state.species == 1) | (state.species == 6) | (state.species == 7) | (state.species == 8))  # noqa: E501
        if topo.bonds.shape[0] > 0:
            u, v = topo.bonds[:, 0], topo.bonds[:, 1]
            iu, iv = s_idx.index_select(0, u), s_idx.index_select(0, v)
            dv = _mic_vec(pos.index_select(0, v) - pos.index_select(0, u), state.cell, state.pbc)
            r, b_idx = torch.sqrt((dv * dv).sum(dim=-1) + 1e-18), iu * 4 + iv
            r0 = (0.5 * (self.bond_r0 + self.bond_r0.T)).reshape(-1).index_select(0, b_idx)
            de = F.softplus(0.5 * (self.bond_de_raw + self.bond_de_raw.T)).reshape(-1).index_select(0, b_idx)  # noqa: E501
            al = F.softplus(0.5 * (self.bond_al_raw + self.bond_al_raw.T)).reshape(-1).index_select(0, b_idx)  # noqa: E501
            if hcno is not None:
                both, rc, ch = hcno[u] & hcno[v], rcov_ang(state.species, dtype), chi_ev(state.species, dtype)  # noqa: E501
                dchi = (ch[u] - ch[v]).abs()
                r0, de, al = torch.where(both, r0, (rc[u] + rc[v] - 0.08 * dchi).clamp_min(0.6)), torch.where(both, de, (2.8 + 0.25 * dchi).clamp(2.0, 4.8)), torch.where(both, al, torch.full_like(al, 1.85))  # noqa: E501
            eb = de * (1.0 - torch.exp(-al * (r - r0))).pow(2)
            e_atoms = e_atoms.index_add(0, u, 0.5 * eb).index_add(0, v, 0.5 * eb)
        if topo.angles.shape[0] > 0:
            ai, aj, ak = topo.angles[:, 0], topo.angles[:, 1], topo.angles[:, 2]
            ii, ij, ik, p_aj = s_idx.index_select(0, ai), s_idx.index_select(0, aj), s_idx.index_select(0, ak), pos.index_select(0, aj)  # noqa: E501
            v1, v2 = _mic_vec(pos.index_select(0, ai) - p_aj, state.cell, state.pbc), _mic_vec(pos.index_select(0, ak) - p_aj, state.cell, state.pbc)  # noqa: E501
            r1, r2 = torch.sqrt((v1 * v1).sum(-1) + 1e-18), torch.sqrt((v2 * v2).sum(-1) + 1e-18)
            cos_t = (v1 * v2).sum(-1) / (r1 * r2)
            a_idx = (ij * 4 + ii) * 4 + ik
            c0 = (0.5 * (self.ang_cos0 + self.ang_cos0.transpose(1, 2))).reshape(-1).index_select(0, a_idx)  # noqa: E501
            ka = F.softplus(0.5 * (self.ang_k_raw + self.ang_k_raw.transpose(1, 2))).reshape(-1).index_select(0, a_idx)  # noqa: E501
            if hcno is not None:
                ha, zj = hcno[ai] & hcno[aj] & hcno[ak], state.species.index_select(0, aj)
                c_alt = torch.where((zj == 15) | (zj == 16) | (zj == 34), math.cos(math.radians(100.0)), torch.where((zj >= 11) & (zj != 14) & (zj != 32), 0.0, c0))  # noqa: E501
                c0, ka = torch.where(ha, c0, c_alt), torch.where(ha, ka, torch.full_like(ka, 1.50))
            ea = ka * (cos_t - c0).pow(2) * (1.0 / 3.0)
            e_atoms = e_atoms.index_add(0, ai, ea).index_add(0, aj, ea).index_add(0, ak, ea)
        if (topo.dihedrals is not None and topo.dihedrals.shape[0] > 0) or (topo.impropers is not None and topo.impropers.shape[0] > 0):  # noqa: E501
            e_atoms = e_atoms + torsion_and_improper_energy(pos, topo.dihedrals, topo.impropers, state.cell, state.pbc, F.softplus(self.tor_k_raw), F.softplus(self.imp_k_raw))  # noqa: E501
        return e_atoms

    def nonbonded_atoms_half(
        self, n: int, species: torch.Tensor, u: torch.Tensor, v: torch.Tensor, rh: torch.Tensor,
        fh: torch.Tensor, rho: torch.Tensor, polar_h: torch.Tensor | None = None, *,
        steric_scale: torch.Tensor | float = 1.0, all_hcno: bool = False, n_inter: int | None = None,  # noqa: E501
        all_water_3: bool = False, state: AtomState | None = None, topo: MolecularTopology | None = None,  # noqa: E501
        unsat: torch.Tensor | None = None, r_cap: float = 5.5,
    ) -> torch.Tensor:
        e_out = torch.zeros(n, device=rh.device, dtype=rh.dtype)
        if u.numel() == 0: return e_out  # noqa: E701
        s_idx = self._idx(species); p_idx = s_idx.index_select(0, u) * 4 + s_idx.index_select(0, v)  # noqa: E501,E702
        la_s = (0.5 * (self.pauli_log_a + self.pauli_log_a.T)).reshape(-1).index_select(0, p_idx)
        pb_s = F.softplus(0.5 * (self.pauli_b_raw + self.pauli_b_raw.T)).reshape(-1).index_select(0, p_idx)  # noqa: E501
        e_pauli = torch.exp(la_s - pb_s * rh)
        if not all_hcno: e_pauli = apply_universal_pauli(species, u, v, rh, e_pauli)  # noqa: E701
        e_pair = e_pauli + 5.0e5 * torch.relu(0.65 - rh).pow(4)
        ph_u, ph_v = (polar_h.index_select(0, u), polar_h.index_select(0, v)) if polar_h is not None else (species.index_select(0, u) == 1, species.index_select(0, v) == 1)  # noqa: E501
        su, sv = species.index_select(0, u), species.index_select(0, v)
        hb_i = torch.nonzero((ph_u & ((sv == 8) | (sv == 7))) | (ph_v & ((su == 8) | (su == 7))), as_tuple=False).reshape(-1)  # noqa: E501
        if n_inter is not None and hb_i.numel() > 0: hb_i = hb_i[hb_i < n_inter]  # noqa: E701
        if hb_i.numel() > 0:
            uh, vh = u.index_select(0, hb_i), v.index_select(0, hb_i)
            r_hb, rho_m = rh.index_select(0, hb_i), 0.5 * (rho.index_select(0, uh) + rho.index_select(0, vh))  # noqa: E501
            b_g = torch.sigmoid(4.0 * (2.8 - r_hb)) * torch.sigmoid(0.45 * (self.hb_rho_gate - rho_m))  # noqa: E501
            hb_v = -F.softplus(self.hb_depth_raw) * torch.exp(-F.softplus(self.hb_width_raw) * (r_hb - self.hb_r0).pow(2))  # noqa: E501
            if not all_water_3: hb_v = hb_v * (angular_hb_scale(state.positions, species, state.cell, state.pbc, topo, uh, vh, ph_u.index_select(0, hb_i), self.hb_org_scale, self.hb_n_scale) if (state is not None and topo is not None) else self.hb_org_scale)  # noqa: E501,E701
            e_pair = e_pair.index_add(0, hb_i, b_g * hb_v)
        if isinstance(steric_scale, torch.Tensor) or steric_scale != 1.0: e_pair = e_pair * steric_scale  # noqa: E501,E701
        ev = 0.5 * fh * e_pair
        e_out = e_out.index_add(0, u, ev).index_add(0, v, ev)
        if not all_water_3 and unsat is not None: e_out = e_out + heteroatom_penetration_atoms(n, species, topo, u, v, rh, r_cap, unsat, self.c_het_pen_raw, self.b_het_pen_raw)  # noqa: E501,E701
        return e_out
