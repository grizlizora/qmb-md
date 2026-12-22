"""Double-decoupling 4D w-lifting binding cycle, analytical restraint & adQTB-r NQE (W3-3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md.adqtb_r import AdQTBRThermostat
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, KCAL_PER_EV, AtomState, check_finite
from qmb_md.energy_head import QMBMDPotential
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.ti_bar import estimate_dg_4d_ti_bar

STANDARD_VOL_ANG3: float = 1660.539


@dataclass(frozen=True)
class BindingCycleReport:
    dg_complex_bar_kcal: float; dg_solvent_bar_kcal: float; dg_rest_kcal: float  # noqa: E702
    dg_bind_kcal: float; delta_g_nqe_kcal: float; dg_bind_nqe_kcal: float  # noqa: E702
    hysteresis_complex_kcal: float; hysteresis_solvent_kcal: float  # noqa: E702
    min_overlap_complex: float; min_overlap_solvent: float  # noqa: E702
    zero_posthoc_offset: bool = True


def flat_bottom_restraint_energy(
    pos: torch.Tensor, guest_idx: torch.Tensor, host_idx: torch.Tensor,
    r0_ang: float, k_ev_ang2: float, *, cell: torch.Tensor | None = None,
    pbc: tuple[bool, bool, bool] = (False, False, False),
) -> torch.Tensor:
    """Differentiable PBC-unwrapped COG flat-bottom restraint U_rest = 0.5*k*relu(r-r0)^2."""
    pg, ph = pos[guest_idx.to(pos.device)], pos[host_idx.to(pos.device)]
    if cell is not None and any(pbc):
        c, mask = cell.to(device=pos.device, dtype=pos.dtype), torch.tensor(pbc, device=pos.device, dtype=pos.dtype)  # noqa: E501
        ci = torch.linalg.inv(c)
        cg = pg[0] + (pg - pg[0:1] - (torch.round((pg - pg[0:1]) @ ci) * mask).detach() @ c).mean(0)
        ch = ph[0] + (ph - ph[0:1] - (torch.round((ph - ph[0:1]) @ ci) * mask).detach() @ c).mean(0)
        diff = (cg - ch) - (torch.round((cg - ch) @ ci) * mask).detach() @ c
    else: diff = pg.mean(0) - ph.mean(0)  # noqa: E701
    excess = torch.relu(torch.sqrt((diff * diff).sum() + 1e-18) - float(r0_ang))
    return 0.5 * float(k_ev_ang2) * excess * excess


def standard_state_restraint_kcal(
    r0_ang: float, k_ev_ang2: float, temperature_k: float = 300.0
) -> float:
    """Exact analytical standard-state restraint dG_rest = -kBT ln(V_eff / 1660.539) [kcal/mol]."""
    kbt = max(1e-12, KB_EV_PER_K * float(temperature_k))
    k, r0 = max(1e-12, float(k_ev_ang2)), max(0.0, float(r0_ang))
    sig, rt_pi2 = math.sqrt(kbt / k), math.sqrt(0.5 * math.pi)
    v_eff = (4.0 / 3.0) * math.pi * (r0 ** 3) + 4.0 * math.pi * ((sig ** 3) * rt_pi2 + 2.0 * r0 * (sig ** 2) + (r0 ** 2) * sig * rt_pi2)  # noqa: E501
    return -kbt * math.log(v_eff / STANDARD_VOL_ANG3) * KCAL_PER_EV


class RestrainedLifted4DPotential(Lifted4DPotential):
    """Lifted4DPotential augmented with flat-bottom cavity restraint (dU_rest/dw == 0)."""

    def __init__(
        self, pot: QMBMDPotential, guest_idx: torch.Tensor, host_idx: torch.Tensor,
        *, r0_ang: float = 2.0, k_ev_ang2: float = 0.25, w_max: float = 6.5,
    ) -> None:
        super().__init__(pot, guest_idx, w_max=w_max)
        self.host_idx = host_idx.detach().to(torch.int64).reshape(-1)
        self.r0_ang, self.k_ev_ang2 = float(r0_ang), float(k_ev_ang2)

    def energy(
        self, state: AtomState, w: torch.Tensor | float, *, e_dec_in: float | None = None
    ) -> torch.Tensor:
        u_r = flat_bottom_restraint_energy(
            state.positions, self.sol_idx, self.host_idx, self.r0_ang, self.k_ev_ang2,
            cell=state.cell, pbc=state.pbc,
        )
        return check_finite(super().energy(state, w, e_dec_in=e_dec_in) + u_r, "e_restrained_4d")

    def dE_dw(self, state: AtomState, w_val: float) -> torch.Tensor:  # noqa: N802
        return super().energy_forces_dedw(state, w_val)[2]


def _nqe_endpoint_shift_kcal(
    lifted: Lifted4DPotential, state: AtomState, temperature_k: float, n_steps: int, seed: int
) -> float:
    """Short adQTB-r vs classical guest-env interaction shift under lifted(w=0) [kcal/mol]."""
    st_c, st_q = state.to_fp64_safe(), state.to_fp64_safe()
    inv_m = 1.0 / (st_c.resolved_masses().unsqueeze(-1) * AMU_TO_EV_FS2_ANG2)
    dt, g0 = 0.25, 0.04
    c1, c2 = math.exp(-g0 * dt), math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * g0 * dt)))
    sig = torch.sqrt(KB_EV_PER_K * temperature_k * inv_m)
    gen = torch.Generator().manual_seed(seed)
    v_c = torch.randn(st_c.positions.shape, generator=gen, dtype=torch.float64) * sig
    v_q, n_run, half = v_c.clone(), max(2, int(n_steps)), max(1, int(n_steps) // 2)
    qtb = AdQTBRThermostat(
        st_q.n_atoms, dt_fs=dt, n_seg=max(8, n_run + (n_run % 2)),
        temperature_k=temperature_k, gamma0_inv_fs=g0, seed=seed,
    )
    def ef0(s: AtomState) -> tuple[torch.Tensor, torch.Tensor]: return lifted.energy_and_forces(s, 0.0)  # noqa: E501,E704
    _, f_c = ef0(st_c)
    f_q: torch.Tensor | None = f_c.clone()
    uc_l, uq_l = [], []
    for step in range(n_run):
        v_c = v_c + 0.5 * dt * f_c * inv_m
        pm = st_c.positions + 0.5 * dt * v_c
        v_c = c1 * v_c + c2 * sig * torch.randn(v_c.shape, generator=gen, dtype=torch.float64)
        st_c = st_c.with_positions(pm + 0.5 * dt * v_c)
        e_c, f_c = ef0(st_c); v_c = v_c + 0.5 * dt * f_c * inv_m  # noqa: E702
        st_q, v_q, f_q, e_q = qtb.step(st_q, v_q, ef0, f_in=f_q)
        if step >= half:
            with torch.no_grad():
                uc_l.append(float(e_c.item()) - float(lifted.energy(st_c, lifted.w_max).item()))
                uq_l.append(float(e_q.item()) - float(lifted.energy(st_q, lifted.w_max).item()))
    return (sum(uq_l) / len(uq_l) - sum(uc_l) / len(uc_l)) * KCAL_PER_EV


def estimate_host_guest_dg_bind(
    pot: QMBMDPotential, complex_state: AtomState, guest_idx_c: torch.Tensor,
    host_idx_c: torch.Tensor, solvent_state: AtomState, guest_idx_s: torch.Tensor,
    *, r0_ang: float = 2.0, k_ev_ang2: float = 0.25, w_max: float = 6.5,
    n_windows: int = 5, steps_per_win: int = 2, temperature_k: float = 300.0,
    include_nqe: bool = True, nqe_steps: int = 4, seed: int = 2026,
) -> BindingCycleReport:
    """Double-decoupling 4D BAR cycle: dG_bind = dG_cplx(w_max->0) - dG_solv(w_max->0) + dG_rest."""
    l_c = RestrainedLifted4DPotential(pot, guest_idx_c, host_idx_c, r0_ang=r0_ang, k_ev_ang2=k_ev_ang2, w_max=w_max); l_s = Lifted4DPotential(pot, guest_idx_s, w_max=w_max)  # noqa: E501,E702
    rc = estimate_dg_4d_ti_bar(l_c, complex_state, n_windows=n_windows, steps_per_win=steps_per_win, temperature_k=temperature_k, seed=seed)  # noqa: E501
    rs = estimate_dg_4d_ti_bar(l_s, solvent_state, n_windows=n_windows, steps_per_win=steps_per_win, temperature_k=temperature_k, seed=seed + 101)  # noqa: E501
    dg_rest = standard_state_restraint_kcal(r0_ang, k_ev_ang2, temperature_k)
    dg_bind = rc.dg_bar_kcal - rs.dg_bar_kcal + dg_rest
    dq_nqe = (
        _nqe_endpoint_shift_kcal(l_c, complex_state, temperature_k, nqe_steps, seed + 202)
        - _nqe_endpoint_shift_kcal(l_s, solvent_state, temperature_k, nqe_steps, seed + 303)
    ) if include_nqe else 0.0
    return BindingCycleReport(
        rc.dg_bar_kcal, rs.dg_bar_kcal, dg_rest, dg_bind, dq_nqe, dg_bind + dq_nqe,
        rc.hysteresis_kcal, rs.hysteresis_kcal, rc.min_overlap, rs.min_overlap, True,
    )
