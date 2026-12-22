"""4D-HREX Hamiltonian replica exchange & Crooks bidirectional work free energy (W6-3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, KCAL_PER_EV, AtomState
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.ti_bar import bennett_acceptance_ratio


@dataclass(frozen=True)
class HREX4DReport:
    dg_bar_kcal: float; swap_acceptance_rate: float; min_overlap: float  # noqa: E702
    n_swaps_attempted: int; n_swaps_accepted: int; windows_w: list[float]  # noqa: E702
    zero_posthoc_offset: bool = True


@dataclass(frozen=True)
class CrooksWorkReport:
    dg_crooks_kcal: float; mean_w_fwd_kcal: float; mean_w_rev_kcal: float  # noqa: E702
    overlap: float; zero_posthoc_offset: bool = True  # noqa: E702


def _init_vel(
    st: AtomState, sig: torch.Tensor, masses: torch.Tensor,
    sol: torch.Tensor, env: torch.Tensor, gen: torch.Generator,
) -> torch.Tensor:
    v = torch.randn(st.positions.shape, generator=gen, dtype=torch.float64) * sig
    for grp in (sol, env):
        if grp.numel() > 0:
            mg = masses[grp].unsqueeze(-1)
            v[grp] = v[grp] - (v[grp] * mg).sum(0, keepdim=True) / mg.sum()
    return v


def _baoab_4d(
    lifted: Lifted4DPotential, st: AtomState, v: torch.Tensor, f: torch.Tensor | None, wv: float,
    dt: float, c1: float, c2: float, sig: torch.Tensor, inv_m: torch.Tensor, gen: torch.Generator,
) -> tuple[AtomState, torch.Tensor, torch.Tensor, float, float | None]:
    if f is None: _, f = lifted.energy_and_forces(st, wv)  # noqa: E701
    v = v + 0.5 * dt * f * inv_m
    pm = st.positions + 0.5 * dt * v
    v = c1 * v + c2 * sig * torch.randn(v.shape, generator=gen, dtype=torch.float64)
    st_n = st.with_positions(pm + 0.5 * dt * v)
    e_n, f_n = lifted.energy_and_forces(st_n, wv)
    return st_n, v + 0.5 * dt * f_n * inv_m, f_n, float(e_n.item()), lifted.last_dec


def _setup_dyn(
    lifted: Lifted4DPotential, st0: AtomState, dt_fs: float, temp_k: float, gamma_inv_fs: float
) -> tuple[AtomState, torch.Tensor, torch.Tensor, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:  # noqa: E501
    s0 = st0.to_fp64_safe()
    masses = s0.resolved_masses()
    inv_m = 1.0 / (masses.unsqueeze(-1) * AMU_TO_EV_FS2_ANG2)
    c1, c2 = math.exp(-gamma_inv_fs * dt_fs), math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * gamma_inv_fs * dt_fs)))  # noqa: E501
    sig = torch.sqrt(KB_EV_PER_K * temp_k * inv_m)
    return s0, masses, inv_m, c1, c2, sig, lifted.sol_idx, lifted.env_indices(s0.n_atoms, s0.positions.device)  # noqa: E501


def run_4d_hrex_bar(
    lifted: Lifted4DPotential, st0: AtomState, *, n_windows: int = 5, n_cycles: int = 4,
    steps_per_cycle: int = 3, dt_fs: float = 0.25, temperature_k: float = 300.0,
    gamma_inv_fs: float = 0.20, seed: int = 2026,
) -> HREX4DReport:
    """Persistent-replica 4D-HREX with exact alternating even/odd Metropolis swaps & BAR."""
    nw = max(2, int(n_windows))
    ws = (lifted.w_max * torch.linspace(0.0, 1.0, nw, dtype=torch.float64).pow(1.4)).tolist()
    s0, masses, inv_m, c1, c2, sig, sol, env = _setup_dyn(lifted, st0, dt_fs, temperature_k, gamma_inv_fs)  # noqa: E501
    beta, gen = 1.0 / max(1e-9, KB_EV_PER_K * float(temperature_k)), torch.Generator().manual_seed(int(seed))  # noqa: E501
    states = [s0.with_positions(s0.positions.clone()) for _ in range(nw)]
    vels = [_init_vel(s0, sig, masses, sol, env, gen) for _ in range(nw)]
    dec0 = lifted.decoupled_energy_and_forces(s0)
    forces: list[torch.Tensor | None] = [lifted.energy_forces_dedw(s0, wv, dec_cache=dec0)[1] for wv in ws]  # noqa: E501
    e_cur: list[float] = [0.0] * nw; edec: list[float | None] = [None] * nw  # noqa: E702
    du_f: list[list[float]] = [[] for _ in range(nw - 1)]; du_b: list[list[float]] = [[] for _ in range(nw - 1)]  # noqa: E501,E702
    n_att, n_acc = 0, 0
    for cyc in range(max(1, int(n_cycles))):
        for k in range(nw):
            for _ in range(max(1, int(steps_per_cycle))):
                states[k], vels[k], forces[k], e_cur[k], edec[k] = _baoab_4d(lifted, states[k], vels[k], forces[k], ws[k], dt_fs, c1, c2, sig, inv_m, gen)  # noqa: E501
        d_f_c, d_b_c = [0.0] * (nw - 1), [0.0] * (nw - 1)
        with torch.no_grad():
            for k in range(nw - 1):
                e_k_hi = float(lifted.energy(states[k], ws[k + 1], e_dec_in=edec[k]).item())
                e_hi_k = float(lifted.energy(states[k + 1], ws[k], e_dec_in=edec[k + 1]).item())
                d_f_c[k], d_b_c[k] = e_k_hi - e_cur[k], e_hi_k - e_cur[k + 1]
                du_f[k].append(d_f_c[k]); du_b[k].append(d_b_c[k])  # noqa: E702
        for k in range(cyc % 2, nw - 1, 2):
            n_att += 1; delta = beta * (d_f_c[k] + d_b_c[k])  # noqa: E702
            if delta <= 0.0 or float(torch.rand((), generator=gen, dtype=torch.float64).item()) < math.exp(-min(700.0, delta)):  # noqa: E501
                n_acc += 1; states[k], states[k + 1] = states[k + 1], states[k]  # noqa: E702
                vels[k], vels[k + 1] = vels[k + 1], vels[k]; forces[k] = forces[k + 1] = None  # noqa: E702
    dg_bar, min_ov = 0.0, 1.0
    for k in range(nw - 1):
        d_k, ov_k = bennett_acceptance_ratio(torch.tensor(du_f[k], dtype=torch.float64), torch.tensor(du_b[k], dtype=torch.float64), temperature_k)  # noqa: E501
        dg_bar -= d_k; min_ov = min(min_ov, ov_k)  # noqa: E702
    return HREX4DReport(dg_bar * KCAL_PER_EV, float(n_acc) / float(max(1, n_att)), min_ov, n_att, n_acc, ws, True)  # noqa: E501


def estimate_dg_crooks_work(
    lifted: Lifted4DPotential, st0: AtomState, *, n_paths: int = 4, n_steps: int = 6,
    dt_fs: float = 0.25, temperature_k: float = 300.0, gamma_inv_fs: float = 0.20, seed: int = 2026,
) -> CrooksWorkReport:
    """Bidirectional fast-switching 4D work solved via exact Crooks Fluctuation Theorem."""
    ns = max(2, int(n_steps))
    w_s = (lifted.w_max * torch.linspace(0.0, 1.0, ns + 1, dtype=torch.float64).pow(1.4)).tolist()
    s0, masses, inv_m, c1, c2, sig, sol, env = _setup_dyn(lifted, st0, dt_fs, temperature_k, gamma_inv_fs)  # noqa: E501
    gen = torch.Generator().manual_seed(int(seed))

    def _run_dir(sched: list[float], s_start: AtomState) -> torch.Tensor:
        with torch.no_grad():
            e0_i = float(lifted.energy(s_start, sched[0]).item()); ed0_i = lifted.last_dec  # noqa: E702
            e1_i = float(lifted.energy(s_start, sched[1], e_dec_in=ed0_i).item())
        _, f1_i = lifted.energy_and_forces(s_start, sched[1]); works: list[float] = []  # noqa: E702
        for _ in range(max(2, int(n_paths))):
            st, v, w_acc = s_start.with_positions(s_start.positions.clone()), _init_vel(s_start, sig, masses, sol, env, gen), e1_i - e0_i  # noqa: E501
            st, v, _, e_prev, ed_prev = _baoab_4d(lifted, st, v, f1_i, sched[1], dt_fs, c1, c2, sig, inv_m, gen)  # noqa: E501
            for t in range(1, len(sched) - 1):
                if t == len(sched) - 2:
                    with torch.no_grad(): w_acc += float(lifted.energy(st, sched[t + 1], e_dec_in=ed_prev).item()) - e_prev  # noqa: E501,E701
                    break
                e_nxt_t, f_nxt = lifted.energy_and_forces(st, sched[t + 1]); w_acc += float(e_nxt_t.item()) - e_prev  # noqa: E501,E702
                st, v, _, e_prev, ed_prev = _baoab_4d(lifted, st, v, f_nxt, sched[t + 1], dt_fs, c1, c2, sig, inv_m, gen)  # noqa: E501
            works.append(w_acc)
        return torch.tensor(works, dtype=torch.float64)

    s_rev, v_eq = s0.with_positions(s0.positions.clone()), _init_vel(s0, sig, masses, sol, env, gen); _, f_eq = lifted.energy_and_forces(s_rev, lifted.w_max)  # noqa: E501,E702
    for _ in range(2): s_rev, v_eq, f_eq, _, _ = _baoab_4d(lifted, s_rev, v_eq, f_eq, lifted.w_max, dt_fs, c1, c2, sig, inv_m, gen)  # noqa: E501,E701
    wf, wr = _run_dir(w_s, s0), _run_dir(list(reversed(w_s)), s_rev)
    dg_ev, ov = bennett_acceptance_ratio(wf, wr, temperature_k)
    return CrooksWorkReport(-dg_ev * KCAL_PER_EV, float(wf.mean().item()) * KCAL_PER_EV, float(wr.mean().item()) * KCAL_PER_EV, ov, True)  # noqa: E501
