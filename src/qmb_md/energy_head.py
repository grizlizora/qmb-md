"""Strict conservative energy head E_tot = E_SR + E_LR + E_pol + E_disp + U_immune (FP64)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AtomState, check_finite
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.immune_guard import ThymusImmuneGuard
from qmb_md.implicit_polarization import ImplicitPolarizationSolver
from qmb_md.longrange_scalespace import ScaleSpaceLongRange
from qmb_md.manybody_density import ManyBodyM13Layer
from qmb_md.nullspace_adapter import CoWFastLinear
from qmb_md.pol_helpers import fragment_base_charges
from qmb_md.topology import MolecularTopology, infer_topology


@dataclass(frozen=True)
class PotentialBreakdown:
    """Decomposed conservative energy components, multipoles, inv16 & immune telemetry."""

    e_tot: torch.Tensor; e_atoms: torch.Tensor; e_local_atoms: torch.Tensor  # noqa: E702
    e_sr: torch.Tensor; e_lr: torch.Tensor; e_pol: torch.Tensor; e_disp: torch.Tensor  # noqa: E702
    e_coop: torch.Tensor; e_immune: torch.Tensor; charges: torch.Tensor  # noqa: E702
    dipoles_total: torch.Tensor; chirality: torch.Tensor; bivector_cross: torch.Tensor  # noqa: E702
    inv16: torch.Tensor


@PUZZLE_REGISTRY.register("many_body_terms", "qmb_md_potential")
class QMBMDPotential(nn.Module):
    """Matrix-free O(N log N) conservative QMB-MD potential with orthogonal puzzle switches."""

    def __init__(
        self, *, r_max: float = 5.5, use_m13_quadrupole: bool = True,
        use_adaptive_cutoff: bool = True, use_longrange: bool = True,
        use_polarization: bool = True, use_dispersion: bool = True,
        lr_slices: int | None = None, force_python_neighbors: bool = False,
        fast_adapter: CoWFastLinear | None = None,
        immune_guard: ThymusImmuneGuard | None = None,
        holographic_rf: HolographicReactionField | None = None,
    ) -> None:
        super().__init__()
        self.use_longrange, self.use_polarization = bool(use_longrange), bool(use_polarization)
        self.use_dispersion, self.fast_adapter = bool(use_dispersion), fast_adapter
        self.immune_guard, self.holographic_rf = immune_guard, holographic_rf
        self.short_range = ManyBodyM13Layer(
            r_max=r_max, use_m13_quadrupole=use_m13_quadrupole,
            adaptive_cutoff=use_adaptive_cutoff, force_python_neighbors=force_python_neighbors,
        )
        self.long_range = ScaleSpaceLongRange(n_slices=lr_slices)
        self.polarization = ImplicitPolarizationSolver()

    def _baseline_charges(self, state: AtomState, topo: MolecularTopology) -> torch.Tensor:
        if state.charges is not None or abs(state.total_charge) >= 1e-15:
            return fragment_base_charges(state, topo)
        dt, dev = state.positions.dtype, state.positions.device
        q = -0.68 * (state.species == 8).to(dt) + 0.34 * (state.species == 1).to(dt)
        m_ids = topo.mol_ids
        q_m = torch.zeros(topo.n_mols, device=dev, dtype=dt).index_add_(0, m_ids, q)
        cnt = torch.zeros(topo.n_mols, device=dev, dtype=dt).index_add_(
            0, m_ids, torch.ones_like(q)
        )
        return q - (q_m / cnt.clamp_min(1.0))[m_ids]

    def evaluate(
        self, state: AtomState, *, topo: MolecularTopology | None = None,
        surprise: float | None = None, _need_inv16: bool = True, allow_holographic: bool = True,
    ) -> PotentialBreakdown:
        """Compute full decomposed conservative energy in FP64 (MPS -> CPU safe, K12)."""
        st = state.to_fp64_safe()
        tp = infer_topology(st) if topo is None else topo
        fa = self.fast_adapter
        fa_inv16 = fa is not None and fa.base.in_features == 16
        sr = self.short_range(
            st, topo=tp, need_m13_state=fa is not None and not fa_inv16,
            need_inv16=_need_inv16 or self.immune_guard is not None or fa_inv16,
        )
        dt, dev = st.positions.dtype, st.positions.device
        zero_a = torch.zeros(st.n_atoms, device=dev, dtype=dt)
        hrf = self.holographic_rf if (allow_holographic and not any(st.pbc)) else None
        ons = hrf.onsager_coupling(st) if hrf is not None else None
        need_k = self.use_longrange or self.use_polarization or self.use_dispersion
        if need_k:
            kern = self.long_range.build_kernel(
                st, sr.dipoles_perm, sr.quads_perm, sr.alpha_eff,
                include_multipoles=self.use_longrange, include_dispersion=self.use_dispersion,
                topo=tp, shared_edges=sr.csr_edges,
            )
            e_disp_a = kern.e_disp_atoms if self.use_dispersion else zero_a
            if self.use_polarization:
                pol = self.polarization(
                    st, kern, sr.alpha_eff, sr.chi_shift, sr.dipoles_perm,
                    topo=tp, use_longrange=self.use_longrange, onsager=ons,
                    reconcile_charges=_need_inv16, unsat=sr.unsat,
                )
                q_eff, mu_ind, e_pol_a = pol.charges, pol.induced_dipoles, pol.e_elec_pol_atoms
                e_lr_a = kern.e_perm_atoms if self.use_longrange else zero_a
            else:
                q_eff = self._baseline_charges(st, tp)
                mu_ind, e_pol_a = torch.zeros_like(sr.dipoles_perm), zero_a
                lr_e = self.long_range.fixed_charge_energy(q_eff, kern)
                e_lr_a = lr_e if self.use_longrange else zero_a
        else:
            q_eff, mu_ind = self._baseline_charges(st, tp), torch.zeros_like(sr.dipoles_perm)
            e_lr_a = e_pol_a = e_disp_a = zero_a
        e_adapt = fa(sr.inv16 if fa_inv16 else sr.m13_state.data, surprise=surprise).squeeze(-1) if fa is not None else zero_a  # noqa: E501
        z0 = torch.zeros((), device=dev, dtype=dt)
        e_imm = self.immune_guard.soft_wall_energy(sr.inv16) if self.immune_guard else z0
        e_holo = hrf(st, q_eff, sr.dipoles_perm + mu_ind) if hrf is not None else z0
        e_local_a = sr.e_atoms + e_disp_a + e_adapt
        e_atoms = e_local_a + e_lr_a + e_pol_a + (e_holo + e_imm) / max(1, st.n_atoms)
        e_sr, e_lr, e_pol, e_disp = (sr.e_atoms + e_adapt).sum(), e_lr_a.sum() + e_holo, e_pol_a.sum(), e_disp_a.sum()  # noqa: E501
        e_tot = check_finite(e_sr + e_lr + e_pol + e_disp + e_imm, "e_tot")
        return PotentialBreakdown(
            e_tot, e_atoms, e_local_a, e_sr, e_lr, e_pol, e_disp, sr.e_coop.sum(), e_imm,
            q_eff, sr.dipoles_perm + mu_ind, sr.chirality, sr.bivector_cross, sr.inv16,
        )

    def energy(
        self, state: AtomState, *, surprise: float | None = None, allow_holographic: bool = True
    ) -> torch.Tensor:
        return self.evaluate(state, surprise=surprise, _need_inv16=False, allow_holographic=allow_holographic).e_tot  # noqa: E501

    def energy_and_forces(
        self, state: AtomState, *, surprise: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        st = state.to_fp64_safe()
        pos = st.positions.detach().requires_grad_(True)
        e_tot = self.energy(st.with_positions(pos), surprise=surprise)
        grad = torch.autograd.grad(e_tot, pos, create_graph=False, allow_unused=True)[0]
        return e_tot.detach(), check_finite(torch.zeros_like(pos) if grad is None else -grad, "forces").detach()  # noqa: E501
