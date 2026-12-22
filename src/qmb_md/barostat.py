"""Exact FP64 virial stress tensor & Bussi Stochastic Cell Rescaling (C-rescale) NPT barostat."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, check_finite
from qmb_md.energy_head import QMBMDPotential
from qmb_md.integrators import kinetic_energy_ev

EV_ANG3_TO_BAR: float = 1.602176634e6
AMU_ANG3_TO_G_CM3: float = 1.66053906660


@dataclass(frozen=True)
class NPTStepTelemetry:
    """Instantaneous thermodynamic observables returned by an NPT C-rescale step."""

    energy_pot_ev: float
    pressure_bar: float
    density_g_cm3: float
    volume_ang3: float
    scale_factor: float


def virial_stress_and_forces(
    pot: QMBMDPotential, state: AtomState, *, surprise: float | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP64 (E, F=-dE/dr, sigma=(1/V) dE/deps_sym) via symmetric strain autograd."""
    st = state.to_fp64_safe()
    if st.cell is None:
        raise ValueError("virial_stress_and_forces requires a periodic cell tensor")
    dev = st.positions.device
    pos0 = st.positions.detach().requires_grad_(True)
    eps = torch.zeros((3, 3), device=dev, dtype=torch.float64, requires_grad=True)
    eps_sym = 0.5 * (eps + eps.T)
    def_t = torch.eye(3, device=dev, dtype=torch.float64) + eps_sym
    cell_d = st.cell.detach() @ def_t
    e_tot = pot.energy(st.with_cell(pos0 @ def_t, cell_d), surprise=surprise)
    g_pos, g_eps = torch.autograd.grad(e_tot, (pos0, eps), create_graph=False)
    vol = torch.abs(torch.linalg.det(st.cell.detach())).clamp_min(1e-9)
    return (
        e_tot.detach(),
        check_finite(-g_pos, "virial_forces").detach(),
        check_finite(g_eps / vol, "virial_stress").detach(),
    )


def instant_pressure_bar(
    stress_ev_ang3: torch.Tensor, velocities: torch.Tensor,
    masses_amu: torch.Tensor, cell: torch.Tensor,
) -> float:
    """Instantaneous internal pressure P = (2K/(3V) - Tr(sigma)/3) in bar."""
    vol = float(torch.abs(torch.linalg.det(cell.detach())).clamp_min(1e-9).item())
    ke = float(kinetic_energy_ev(velocities, masses_amu).item())
    tr_sigma = float(torch.trace(stress_ev_ang3.detach()).item())
    return ((2.0 * ke / (3.0 * vol)) - tr_sigma / 3.0) * EV_ANG3_TO_BAR


def cell_density_g_cm3(masses_amu: torch.Tensor, cell: torch.Tensor) -> float:
    """Exact mass density rho = sum(m_amu) * 1.660539 / V in g/cm^3."""
    vol = float(torch.abs(torch.linalg.det(cell.detach())).clamp_min(1e-9).item())
    return float(masses_amu.sum().item()) * AMU_ANG3_TO_G_CM3 / vol


@PUZZLE_REGISTRY.register("integrators", "bussi_c_rescale_npt")
class BussiCRescaleBarostat:
    """Symmetric BAOCAB Bussi Stochastic Cell Rescaling (C-rescale) NPT barostat."""

    def __init__(
        self, target_pressure_bar: float = 1.0, temperature_k: float = 300.0,
        tau_p_fs: float = 100.0, kappa_t_bar_inv: float = 4.5e-5,
        gamma_inv_fs: float = 0.05, max_dlnv: float = 0.03,
    ) -> None:
        self.target_pressure_bar = float(target_pressure_bar)
        self.temperature_k = float(temperature_k)
        self.tau_p_fs = max(1e-3, float(tau_p_fs))
        self.kappa_t_bar_inv = max(1e-9, float(kappa_t_bar_inv))
        self.gamma_inv_fs = max(0.0, float(gamma_inv_fs))
        self.max_dlnv = max(1e-4, float(max_dlnv))
        self._last_stress: torch.Tensor | None = None

    def step(
        self, pot: QMBMDPotential, state: AtomState, velocities: torch.Tensor,
        dt_fs: float, *, forces_in: torch.Tensor | None = None,
        stress_in: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ) -> tuple[AtomState, torch.Tensor, torch.Tensor, NPTStepTelemetry]:
        """Advance 1 symmetric BAOCAB C-rescale NPT step (fresh exact F at scaled state)."""
        st = state.to_fp64_safe()
        if st.cell is None:
            raise ValueError("BussiCRescaleBarostat requires periodic state.cell")
        dt, masses = float(dt_fs), st.resolved_masses()
        v = velocities.to(device=st.positions.device, dtype=torch.float64)
        s0 = stress_in if stress_in is not None else self._last_stress
        if forces_in is None or s0 is None:
            _, f0_v, s0 = virial_stress_and_forces(pot, st)
            f0 = f0_v if forces_in is None else forces_in
        else:
            f0 = forces_in
        inv_m = 1.0 / (masses.unsqueeze(-1) * AMU_TO_EV_FS2_ANG2)
        v = v + 0.5 * dt * f0 * inv_m
        pos = st.positions + 0.5 * dt * v
        if self.gamma_inv_fs > 0.0:
            c1 = math.exp(-self.gamma_inv_fs * dt)
            c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
            sig = torch.sqrt(KB_EV_PER_K * self.temperature_k * inv_m)
            xi = torch.randn(v.shape, generator=generator, device=v.device, dtype=v.dtype)
            v = c1 * v + c2 * sig * xi
        p0 = instant_pressure_bar(s0, v, masses, st.cell)
        vol = float(torch.abs(torch.linalg.det(st.cell)).clamp_min(1e-9).item())
        drift = -(self.kappa_t_bar_inv * dt / self.tau_p_fs) * (self.target_pressure_bar - p0)
        kappa_ev = self.kappa_t_bar_inv * EV_ANG3_TO_BAR
        n_std = math.sqrt(
            max(0.0, 2.0 * KB_EV_PER_K * self.temperature_k * kappa_ev * dt / (vol * self.tau_p_fs))
        )
        xi_v = float(torch.randn((), generator=generator, device=v.device, dtype=v.dtype).item())
        dlnv = max(-self.max_dlnv, min(self.max_dlnv, drift + n_std * xi_v))
        mu = math.exp(dlnv / 3.0)
        pos, cell_new, v = pos * mu, st.cell * mu, v / mu
        st_new = st.with_cell(pos + 0.5 * dt * v, cell_new)
        e1, f1, stress1 = virial_stress_and_forces(pot, st_new)
        self._last_stress = stress1
        v_out = check_finite(v + 0.5 * dt * f1 * inv_m, "npt_v")
        p1 = instant_pressure_bar(stress1, v_out, masses, cell_new)
        vol_new = float(torch.abs(torch.linalg.det(cell_new)).clamp_min(1e-9).item())
        rho = float(masses.sum().item()) * AMU_ANG3_TO_G_CM3 / vol_new
        return st_new, v_out, f1, NPTStepTelemetry(float(e1.item()), p1, rho, vol_new, mu)
