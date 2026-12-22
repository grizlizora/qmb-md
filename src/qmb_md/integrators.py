"""Symplectic Velocity Verlet, 1-eval BAOAB-rRESPA, calibrated adQTB NQE & cycle_residual."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, HBAR_EV_FS, KB_EV_PER_K, AtomState, check_finite

ForceFn = Callable[[AtomState], tuple[torch.Tensor, torch.Tensor]]


def kinetic_energy_ev(velocities: torch.Tensor, masses_amu: torch.Tensor) -> torch.Tensor:
    return 0.5 * AMU_TO_EV_FS2_ANG2 * (masses_amu * (velocities * velocities).sum(dim=-1)).sum()


def instant_temperature_k(velocities: torch.Tensor, masses_amu: torch.Tensor) -> float:
    """Instantaneous kinetic temperature T = 2 K / (3 N k_B) in Kelvin."""
    ke = float(kinetic_energy_ev(velocities, masses_amu).item())
    return 2.0 * ke / (3.0 * float(max(1, velocities.shape[0])) * KB_EV_PER_K)


def _accel(forces: torch.Tensor, masses_amu: torch.Tensor) -> torch.Tensor:
    return forces / (masses_amu.unsqueeze(-1) * AMU_TO_EV_FS2_ANG2)


@PUZZLE_REGISTRY.register("integrators", "velocity_verlet_nve")
def velocity_verlet_step(
    state: AtomState, velocities: torch.Tensor, forces: torch.Tensor, dt_fs: float,
    force_fn: ForceFn,
) -> tuple[AtomState, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact symplectic FP64 Velocity Verlet NVE step (zero thermostat, zero damping)."""
    masses, dt = state.resolved_masses(), float(dt_fs)
    v_half = velocities + 0.5 * dt * _accel(forces, masses)
    state_new = state.with_positions(state.positions + dt * v_half)
    e_pot, f_new = force_fn(state_new)
    v_new = v_half + 0.5 * dt * _accel(f_new, masses)
    return state_new, check_finite(v_new, "verlet_v"), f_new, e_pot


def cycle_residual(
    state: AtomState, velocities: torch.Tensor, dt_fs: float, n_steps: int, force_fn: ForceFn,
) -> tuple[float, float]:
    """Exact time-reversibility test: K forward steps -> negate v -> K backward steps."""
    pos0 = state.positions.detach().to(torch.float64).clone()
    vel0 = velocities.detach().to(torch.float64).clone()
    cur_s, cur_v = state.with_positions(pos0), vel0
    _, cur_f = force_fn(cur_s)
    for _ in range(n_steps):
        cur_s, cur_v, cur_f, _ = velocity_verlet_step(cur_s, cur_v, cur_f, dt_fs, force_fn)
    cur_v = -cur_v
    for _ in range(n_steps):
        cur_s, cur_v, cur_f, _ = velocity_verlet_step(cur_s, cur_v, cur_f, dt_fs, force_fn)
    cur_v = -cur_v
    return (
        float((cur_s.positions - pos0).abs().max().item()),
        float((cur_v - vel0).abs().max().item()),
    )


@PUZZLE_REGISTRY.register("integrators", "baoab_rrespa")
def baoab_rrespa_step(
    state: AtomState, velocities: torch.Tensor, dt_outer_fs: float, n_inner: int,
    fast_force_fn: ForceFn, slow_force_fn: ForceFn, *,
    f_slow_in: torch.Tensor | None = None, temperature_k: float = 300.0,
    gamma_inv_fs: float = 0.01, generator: torch.Generator | None = None,
) -> tuple[AtomState, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symplectic BAOAB-rRESPA reusing cached f_slow_in (1 slow-force evaluation per step)."""
    masses = state.resolved_masses()
    dt_out, n_sub = float(dt_outer_fs), max(1, int(n_inner))
    dt_in = dt_out / float(n_sub)
    f_slow = slow_force_fn(state)[1] if f_slow_in is None else f_slow_in
    v = velocities + 0.5 * dt_out * _accel(f_slow, masses)
    cur_s = state
    e_fast, f_fast = fast_force_fn(cur_s)
    c1 = math.exp(-gamma_inv_fs * dt_in)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    sigma_v = torch.sqrt(KB_EV_PER_K * temperature_k / (masses * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)
    for _ in range(n_sub):
        v = v + 0.5 * dt_in * _accel(f_fast, masses)
        cur_s = cur_s.with_positions(cur_s.positions + 0.5 * dt_in * v)
        xi = torch.randn(v.shape, generator=generator, device=v.device, dtype=v.dtype)
        v = c1 * v + c2 * sigma_v * xi
        cur_s = cur_s.with_positions(cur_s.positions + 0.5 * dt_in * v)
        e_fast, f_fast = fast_force_fn(cur_s)
        v = v + 0.5 * dt_in * _accel(f_fast, masses)
    e_slow1, f_slow1 = slow_force_fn(cur_s)
    v = v + 0.5 * dt_out * _accel(f_slow1, masses)
    return cur_s, check_finite(v, "rrespa_v"), f_slow1, e_fast + e_slow1


@PUZZLE_REGISTRY.register("integrators", "adqtb_proton_nqe")
def adqtb_quantum_factor(omega_inv_fs: float, temperature_k: float) -> float:
    """Exact QTB quantum-to-classical power ratio theta(w,T)/(k_B T) = (x/2) coth(x/2)."""
    x = (HBAR_EV_FS * max(0.0, abs(omega_inv_fs))) / max(1e-9, KB_EV_PER_K * temperature_k)
    return 1.0 if x < 1e-4 else 0.5 * x / math.tanh(0.5 * x)


def adqtb_step(
    state: AtomState, velocities: torch.Tensor, colored_mem: torch.Tensor, dt_fs: float,
    force_fn: ForceFn, proton_mask: torch.Tensor, *, f_in: torch.Tensor | None = None,
    temperature_k: float = 300.0, gamma_inv_fs: float = 0.05, omega_oh_inv_fs: float = 0.68,
    generator: torch.Generator | None = None,
) -> tuple[AtomState, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2x2 Markovian GLE colored-noise BAOAB-adQTB reusing f_in (1 force eval/step)."""
    masses, dt = state.resolved_masses(), float(dt_fs)
    f0 = force_fn(state)[1] if f_in is None else f_in
    v = velocities + 0.5 * dt * _accel(f0, masses)
    s_mid = state.with_positions(state.positions + 0.5 * dt * v)
    th = max(0.0, gamma_inv_fs * dt)
    ex, ct, st = math.exp(-th), math.cos(th), math.sin(th)
    s_n = math.sqrt(max(0.0, 1.0 - ex * ex))
    sig_v = torch.sqrt(KB_EV_PER_K * temperature_k / (masses * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)
    q_boost = math.sqrt(adqtb_quantum_factor(omega_oh_inv_fs, temperature_k))
    mask = proton_mask.to(device=v.device, dtype=v.dtype).unsqueeze(-1)
    sig_q = sig_v * ((1.0 - mask) + mask * q_boost)
    u = v / sig_q
    xi1 = torch.randn(v.shape, generator=generator, device=v.device, dtype=v.dtype)
    xi2 = torch.randn(v.shape, generator=generator, device=v.device, dtype=v.dtype)
    u_new = ex * (ct * u + st * colored_mem) + s_n * xi1
    mem_new = ex * (-st * u + ct * colored_mem) + s_n * xi2
    v = sig_q * u_new
    s_new = s_mid.with_positions(s_mid.positions + 0.5 * dt * v)
    e_pot, f1 = force_fn(s_new)
    v_out = v + 0.5 * dt * _accel(f1, masses)
    return s_new, check_finite(v_out, "adqtb_v"), mem_new, f1, e_pot
