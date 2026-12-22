"""Molecular-COM C^2-smooth conservative adaptive ML/MM water buffer (matrix-free, P0-5)."""

from __future__ import annotations

import math

import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md import classical_mm as cm
from qmb_md.classical_mm import (
    ClassicalWaterMM,
    hard_step_switch,
    linear_ramp_switch,
    quintic_switch,
)
from qmb_md.contracts import AtomState, check_finite
from qmb_md.energy_head import QMBMDPotential
from qmb_md.subgraph_mlmm import build_halo_subgraph, evaluate_subgraph_mlmm
from qmb_md.topology import MolecularTopology, infer_topology, molecular_coms_unwrapped

__all__ = ["AdaptiveMLMMBuffer", "ClassicalWaterMM", "hard_step_switch", "linear_ramp_switch", "quintic_switch"]  # noqa: E501


@PUZZLE_REGISTRY.register("solvation_layers", "c2_adaptive_mlmm_buffer")
class AdaptiveMLMMBuffer(nn.Module):
    """Molecular-COM C^2 ML/MM buffer with matrix-free variational polarization & immune guard."""

    def __init__(
        self, ml_potential: QMBMDPotential, mm_potential: ClassicalWaterMM | None = None,
        r_in: float = 3.5, r_out: float = 6.0, *, smooth: bool = True,
        switch_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.ml = ml_potential
        self.mm = mm_potential if mm_potential is not None else ClassicalWaterMM()
        self.r_in, self.r_out = float(r_in), float(r_out)
        self.switch_mode = switch_mode if switch_mode is not None else ("c2" if smooth else "step")
        self._water_ml_zero = self._calibrate_water_zero()
        self.last_inv16: torch.Tensor | None = None

    def _calibrate_water_zero(self) -> float:
        a = math.radians(104.52 * 0.5)
        pos = torch.tensor([[0.0, 0.0, 0.0], [0.9572 * math.cos(a), 0.9572 * math.sin(a), 0.0], [0.9572 * math.cos(a), -0.9572 * math.sin(a), 0.0]], dtype=torch.float64)  # noqa: E501
        st = AtomState(pos, torch.tensor([8, 1, 1], dtype=torch.int64), mol_ids=torch.zeros(3, dtype=torch.int64))  # noqa: E501
        with torch.no_grad():
            tp = infer_topology(st)
            sr = self.ml.short_range(st, topo=tp)
            zd, zq = torch.zeros_like(sr.dipoles_perm), torch.zeros_like(sr.quads_perm)
            kern = self.ml.long_range.build_kernel(st, zd, zq, sr.alpha_eff, topo=tp, shared_edges=sr.csr_edges)  # noqa: E501
            q_mm = self.mm.mm_charges(st, tp)
            if self.ml.use_polarization:
                e_el = self.ml.polarization(st, kern, sr.alpha_eff, sr.chi_shift, zd, topo=tp, ml_weights=torch.zeros(3, dtype=torch.float64), mm_charges=q_mm, use_longrange=self.ml.use_longrange).e_elec_pol  # noqa: E501
            elif self.ml.use_longrange: e_el = self.ml.long_range.fixed_charge_energy(q_mm, kern).sum()  # noqa: E501,E701
            else: e_el = torch.zeros((), dtype=torch.float64)  # noqa: E701
            e_mm = float((self.mm.atomic_energies(st, topo=tp, include_coul=False)[0].sum() + e_el).item())  # noqa: E501
            return float(self.ml.evaluate(st, topo=tp).e_tot.item()) - e_mm

    def set_radii(self, r_in: float, r_out: float) -> None:
        if r_out <= r_in:
            raise ValueError(f"r_out ({r_out}) must exceed r_in ({r_in})")
        self.r_in, self.r_out = float(r_in), float(r_out)

    def switching_weights(
        self, state: AtomState, center_indices: torch.Tensor, topo: MolecularTopology | None = None
    ) -> torch.Tensor:
        tp = infer_topology(state) if topo is None else topo
        coms = molecular_coms_unwrapped(state.positions, state.resolved_masses(), tp, state.cell, state.pbc)  # noqa: E501
        c_coms = coms[torch.unique(tp.mol_ids[center_indices])]
        if state.cell is not None and any(state.pbc):
            c = state.cell.to(dtype=coms.dtype, device=coms.device)
            ic, mask = torch.linalg.inv(c), torch.tensor(state.pbc, device=coms.device, dtype=coms.dtype)  # noqa: E501
            c_rel = c_coms - c_coms[0:1]
            center = (c_coms[0:1] + (c_rel - (torch.round(c_rel @ ic) * mask).detach() @ c)).mean(dim=0, keepdim=True)  # noqa: E501
            diff = coms - center
            diff = diff - (torch.round(diff @ ic) * mask).detach() @ c
        else:
            diff = coms - c_coms.mean(dim=0, keepdim=True)
        d_mol = torch.sqrt((diff * diff).sum(dim=-1) + 1e-18)
        if self.switch_mode == "c2": s_mol = quintic_switch(d_mol, self.r_in, self.r_out)  # noqa: E701
        elif self.switch_mode == "linear": s_mol = linear_ramp_switch(d_mol, self.r_in, self.r_out)  # noqa: E701
        else: s_mol = hard_step_switch(d_mol, 0.5 * (self.r_in + self.r_out))  # noqa: E701
        return s_mol[tp.mol_ids]

    def energy(
        self, state: AtomState, center_indices: torch.Tensor, *, surprise: float | None = None
    ) -> torch.Tensor:
        st = state.to_fp64_safe()
        tp = infer_topology(st)
        s_w = self.switching_weights(st, center_indices, topo=tp)
        r_halo = max(self.ml.short_range.r_max, self.mm.r_cut) + 0.5
        sub = build_halo_subgraph(st, tp, s_w, r_halo=r_halo)
        if sub is not None:
            st_h, tp_h, s_wh, h_idx = sub
            e_tot, inv_h = evaluate_subgraph_mlmm(
                self.ml, self.mm, self._water_ml_zero, st, tp, s_w, st_h, tp_h, s_wh, h_idx, surprise=surprise  # noqa: E501
            )
            self.last_inv16 = inv_h
            return e_tot
        sr = self.ml.short_range(st, topo=tp)
        self.last_inv16 = sr.inv16.detach()
        dip_s, quad_s = sr.dipoles_perm * s_w.unsqueeze(-1), sr.quads_perm * s_w.unsqueeze(-1)
        kern = self.ml.long_range.build_kernel(
            st, dip_s, quad_s, sr.alpha_eff, include_multipoles=self.ml.use_longrange,
            include_dispersion=self.ml.use_dispersion, topo=tp, shared_edges=sr.csr_edges,
        )
        mm_loc, _ = self.mm.atomic_energies(st, topo=tp, include_coul=False)
        z0 = torch.zeros((), device=st.positions.device, dtype=torch.float64)
        q_mm = self.mm.mm_charges(st, tp)
        if self.ml.use_polarization:
            pol = self.ml.polarization(
                st, kern, sr.alpha_eff, sr.chi_shift, dip_s, topo=tp, ml_weights=s_w,
                mm_charges=q_mm, use_longrange=self.ml.use_longrange, unsat=sr.unsat,
            )
            e_el_hyb = pol.e_elec_pol + kern.e_perm_atoms.sum()
        elif self.ml.use_longrange:
            q_hyb = (1.0 - s_w) * q_mm + s_w * self.ml._baseline_charges(st, tp)
            e_el_hyb = self.ml.long_range.fixed_charge_energy(q_hyb, kern).sum()
        else: e_el_hyb = z0  # noqa: E701
        fa = self.ml.fast_adapter
        e_adapt = fa(sr.inv16 if fa.base.in_features == 16 else sr.m13_state.data, surprise=surprise).squeeze(-1) if fa is not None else torch.zeros_like(sr.e_atoms)  # noqa: E501
        e_imm = self.ml.immune_guard.soft_wall_energy(sr.inv16) if self.ml.immune_guard else z0
        e_loc = (mm_loc + s_w * (sr.e_atoms + kern.e_disp_atoms + e_adapt - mm_loc)).sum()
        return check_finite(e_loc + e_el_hyb + e_imm - self._water_ml_zero * (s_w * cm.water_oxygen_mask(st, tp)).sum(), "e_mlmm")  # noqa: E501

    def energy_and_forces(
        self, state: AtomState, center_indices: torch.Tensor, *, surprise: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        st = state.to_fp64_safe()
        pos = st.positions.detach().requires_grad_(True)
        e_tot = self.energy(st.with_positions(pos), center_indices, surprise=surprise)
        grad = torch.autograd.grad(e_tot, pos, create_graph=False)[0]
        return e_tot.detach(), check_finite(-grad, "mlmm_forces").detach()
