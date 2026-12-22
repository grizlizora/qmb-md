"""Live MD driver: ThymusImmuneGuard, QARZITE governor, Rust CoW & canonical rollback (W3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, check_finite
from qmb_md.governors import CoWRollbackArena, QarziteRadiusGovernor
from qmb_md.immune_guard import ThymusImmuneGuard
from qmb_md.integrators import baoab_rrespa_step, kinetic_energy_ev
from qmb_md.online_diagnostics import FastQuantumRing, QuantumRingSnapshot, SprtChannelMonitor


@dataclass(frozen=True)
class StepReport:
    """Atomic telemetry snapshot emitted by QMBMDDriver.step()."""

    step_index: int
    energy_total: float
    r_in: float
    r_out: float
    rolled_back: bool
    max_force: float
    uncertainty: float = 0.0


class QMBMDDriver:
    """Closed-loop adaptive ML/MM MD engine with live immune uncertainty & canonical rollback."""

    def __init__(
        self, buffer_potential: AdaptiveMLMMBuffer, center_indices: torch.Tensor,
        governor: QarziteRadiusGovernor | None = None, *,
        immune_guard: ThymusImmuneGuard | None = None,
        diagnostics: FastQuantumRing | None = None, sprt: SprtChannelMonitor | None = None,
        dt_outer_fs: float = 0.20, n_inner: int = 2, temperature_k: float = 300.0,
        max_force_guard: float = 50.0, seed: int = 42,
    ) -> None:
        self.buffer, self.center_indices = buffer_potential, center_indices.detach().clone()
        self.governor = governor if governor is not None else QarziteRadiusGovernor()
        self.immune_guard: ThymusImmuneGuard | None = (
            immune_guard if immune_guard is not None else buffer_potential.ml.immune_guard
        )
        self.diagnostics, self.sprt = diagnostics, sprt
        self.last_ring: QuantumRingSnapshot | None = None
        self.last_sprt: tuple[float, bool] | None = None
        self.dt_outer_fs, self.n_inner = float(dt_outer_fs), max(1, int(n_inner))
        self.temperature_k, self.max_force_guard = float(temperature_k), float(max_force_guard)
        self.arena, self._gen = CoWRollbackArena(), torch.Generator().manual_seed(seed)
        self._f_slow: torch.Tensor | None = None; self._last_pos: torch.Tensor | None = None  # noqa: E702
        self._last_hyb: tuple[torch.Tensor, torch.Tensor] | None = None
        self._mm_cache: tuple[torch.Tensor, torch.Tensor | None, float, torch.Tensor, torch.Tensor] | None = None  # noqa: E501
        self._surprise: float | None = None; self.step_count: int = 0  # noqa: E702

    def _mm_ef(self, state: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        st = state.to_fp64_safe()
        c_d = st.cell.detach() if st.cell is not None else None
        if self._mm_cache is not None and torch.equal(self._mm_cache[0], st.positions.detach()) and self._mm_cache[2] == st.total_charge and ((self._mm_cache[1] is None and c_d is None) or (self._mm_cache[1] is not None and c_d is not None and torch.equal(self._mm_cache[1], c_d))):  # noqa: E501
            return self._mm_cache[3], self._mm_cache[4]
        pos = st.positions.detach().requires_grad_(True)
        e = self.buffer.mm.energy_fast(st.with_positions(pos))
        ed, fd = e.detach(), (-torch.autograd.grad(e, pos)[0]).detach()
        self._mm_cache = (st.positions.detach().clone(), c_d.clone() if c_d is not None else None, float(st.total_charge), ed, fd)  # noqa: E501
        return ed, fd

    def _delta_slow_ef(self, state: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        e_hyb, f_hyb = self.buffer.energy_and_forces(state, self.center_indices, surprise=self._surprise)  # noqa: E501
        self._last_hyb = (e_hyb, f_hyb)
        e_mm, f_mm = self._mm_ef(state)
        return e_hyb - e_mm, f_hyb - f_mm

    def _sample_canonical_velocities(self, state: AtomState) -> torch.Tensor:
        masses = state.resolved_masses()
        sig = torch.sqrt(KB_EV_PER_K * self.temperature_k / (masses * AMU_TO_EV_FS2_ANG2))
        v = torch.randn(state.positions.shape, generator=self._gen, device=state.positions.device, dtype=torch.float64) * sig.unsqueeze(-1)  # noqa: E501
        return v - (v * masses.unsqueeze(-1)).sum(dim=0, keepdim=True) / masses.sum()

    def step(
        self, state: AtomState, velocities: torch.Tensor, *,
        uncertainty: float | None = None, hydration_span: float = 4.0,
    ) -> tuple[AtomState, torch.Tensor, StepReport]:
        """Advance 1 adaptive BAOAB-rRESPA step with live immune u(x) & canonical rollback."""
        st0 = state.to_fp64_safe()
        v0 = check_finite(velocities.to(device=st0.positions.device).to(dtype=torch.float64), "v0")
        check_finite(st0.positions, "positions")
        if self._last_pos is not None and not torch.equal(self._last_pos, st0.positions.detach()):
            self._last_hyb = self._f_slow = None
        r_in, r_out = self.buffer.r_in, self.buffer.r_out
        f_norm, u_live = 0.0, float(uncertainty) if uncertainty is not None else 0.0
        try:
            if self._last_hyb is None:
                self._last_hyb = self.buffer.energy_and_forces(st0, self.center_indices, surprise=self._surprise)  # noqa: E501
            e0, f0 = self._last_hyb
            u_live = (
                float(uncertainty) if uncertainty is not None else (
                    self.immune_guard.system_uncertainty(self.buffer.last_inv16)
                    if (self.immune_guard is not None and self.immune_guard._fitted and self.buffer.last_inv16 is not None) else 0.0  # noqa: E501
                )
            )
            prev_r, prev_s = (self.buffer.r_in, self.buffer.r_out), self._surprise
            self._surprise = u_live
            ke0 = kinetic_energy_ev(v0, st0.resolved_masses())
            self.arena.commit_point_a(st0.positions, v0, self.step_count, float((e0 + ke0).item()))
            f_norm = float(f0.norm(dim=-1).max().item())
            r_in, r_out = self.governor.update(u_live, f_norm, hydration_span)
            self.buffer.set_radii(r_in, r_out)
            if (r_in, r_out) != prev_r or (self.buffer.ml.fast_adapter is not None and u_live != prev_s):  # noqa: E501
                self._f_slow = None
            st1, v1, f_slow1, e1 = baoab_rrespa_step(
                st0, v0, self.dt_outer_fs, self.n_inner, self._mm_ef, self._delta_slow_ef,
                f_slow_in=self._f_slow, temperature_k=self.temperature_k, generator=self._gen,
            )
            f_max = float(self._last_hyb[1].norm(dim=-1).max().item())
            if not torch.isfinite(e1) or f_max > self.max_force_guard:
                raise FloatingPointError(f"Unstable force spike {f_max:.2f} eV/A")
        except (FloatingPointError, RuntimeError):
            snap = self.arena.rollback_to_point_a() if self.arena.has_point_a else None
            self._f_slow = self._last_hyb = self._mm_cache = self._last_pos = None
            st_rb = st0.with_positions(snap.positions) if snap is not None else st0
            v_can = self._sample_canonical_velocities(st_rb)
            r_in_b = min(self.governor.r_max, r_in + 0.5); r_out_b = r_in_b + self.governor.buffer_width  # noqa: E501,E702
            self.governor.r_in = r_in_b; self.buffer.set_radii(r_in_b, r_out_b)  # noqa: E702
            e_rb = snap.energy if snap is not None else float("nan")
            return st_rb, v_can, StepReport(self.step_count, e_rb, r_in_b, r_out_b, True, f_norm, u_live)  # noqa: E501
        self._f_slow, self._last_pos = f_slow1, st1.positions.detach().clone()
        self.step_count += 1
        e_tot = float((e1 + kinetic_energy_ev(v1, st1.resolved_masses())).item())
        if self.sprt is not None:
            self.last_sprt = self.sprt.update(u_live if u_live != 0.0 else (e_tot - float((e0 + ke0).item())))  # noqa: E501
        if self.diagnostics is not None:
            self.last_ring = self.diagnostics.update(([e_tot, f_max, u_live, r_in] + [0.0] * self.diagnostics.dim)[: self.diagnostics.dim])  # noqa: E501
        return st1, v1, StepReport(self.step_count, e_tot, r_in, r_out, False, f_max, u_live)
