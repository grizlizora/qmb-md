"""Thermodynamic Integration (TI) & Bennett Acceptance Ratio (BAR) for 4D w-lifting (Gate 4/5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, KCAL_PER_EV, AtomState
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.quorum_sheaf import SheafLaplacianFuser


@dataclass(frozen=True)
class FreeEnergyReport:
    """Honest TI & BAR free-energy estimate with forward/backward hysteresis & overlap (K15)."""

    dg_ti_fwd_kcal: float
    dg_ti_bwd_kcal: float
    dg_bar_kcal: float
    hysteresis_kcal: float
    min_overlap: float
    windows_w: list[float]
    dedw_fwd: list[float]
    dedw_bwd: list[float]
    sheaf_quorum_ok: bool = True
    sheaf_energy_max: float = 0.0


def bennett_acceptance_ratio(
    du_fwd_ev: torch.Tensor, du_bwd_ev: torch.Tensor, temperature_k: float
) -> tuple[float, float]:
    """Exact BAR dG [eV] (Fermi bisection) & normalized phase-space overlap O in [0, 1]."""
    beta = 1.0 / max(1e-9, KB_EV_PER_K * float(temperature_k))
    df, db = du_fwd_ev.detach().to(torch.float64), du_bwd_ev.detach().to(torch.float64)
    lo = float(min(df.min().item(), (-db).min().item())) - 2.0
    hi = float(max(df.max().item(), (-db).max().item())) + 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        lhs = float(torch.sigmoid(-beta * (df - mid)).mean().item())
        rhs = float(torch.sigmoid(-beta * (db + mid)).mean().item())
        if lhs < rhs: lo = mid  # noqa: E701
        else: hi = mid  # noqa: E701
    dg = 0.5 * (lo + hi)
    f_f = float(torch.sigmoid(-beta * (df - dg)).mean().item())
    f_b = float(torch.sigmoid(-beta * (db + dg)).mean().item())
    return dg, max(0.0, min(1.0, 2.0 * min(f_f, f_b)))


def estimate_dg_4d_ti_bar(
    lifted: Lifted4DPotential, state: AtomState, *, n_windows: int = 7,
    steps_per_win: int = 4, dt_fs: float = 0.20, temperature_k: float = 300.0,
    gamma_inv_fs: float = 0.20, seed: int = 2026,
    sheaf_fuser: SheafLaplacianFuser | None = None,
) -> FreeEnergyReport:
    """Run stratified forward (0->w_max) & backward (w_max->0) 4D-lifted TI + BAR."""
    u_g = torch.linspace(0.0, 1.0, max(2, int(n_windows)), dtype=torch.float64)
    ws = (lifted.w_max * u_g.pow(1.4)).tolist()
    gen = torch.Generator().manual_seed(seed)
    masses = state.resolved_masses()
    inv_m = 1.0 / (masses.unsqueeze(-1) * AMU_TO_EV_FS2_ANG2)
    c1 = math.exp(-gamma_inv_fs * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    sig = torch.sqrt(KB_EV_PER_K * temperature_k * inv_m)
    sol, env = lifted.sol_idx, lifted.env_indices(state.n_atoms, state.positions.device)

    init_f_cache: dict[float, torch.Tensor] = {}
    st0 = state.to_fp64_safe()
    dec0_c = lifted.decoupled_energy_and_forces(st0)

    def _sweep(
        w_seq: list[float],
    ) -> tuple[list[float], list[list[tuple[AtomState, float, float | None]]]]:
        dedw_m, snaps = [], []
        for wv in w_seq:
            cur_s = st0
            v = torch.randn(cur_s.positions.shape, generator=gen, dtype=torch.float64) * sig
            for grp in (sol, env):
                if grp.numel() > 0:
                    mg = masses[grp].unsqueeze(-1)
                    v[grp] = v[grp] - (v[grp] * mg).sum(0, keepdim=True) / mg.sum()
            f = init_f_cache.get(wv)
            if f is None:
                _, f, _ = lifted.energy_forces_dedw(cur_s, wv, dec_cache=dec0_c)
                init_f_cache[wv] = f
            g_acc, w_sn = [], []
            for _ in range(max(1, int(steps_per_win))):
                v = v + 0.5 * dt_fs * f * inv_m
                pm = cur_s.positions + 0.5 * dt_fs * v
                v = c1 * v + c2 * sig * torch.randn(v.shape, generator=gen, dtype=torch.float64)
                cur_s = cur_s.with_positions(pm + 0.5 * dt_fs * v)
                e_cur, f, gw = lifted.energy_forces_dedw(cur_s, wv)
                v = v + 0.5 * dt_fs * f * inv_m
                g_acc.append(float(gw.item()))
                w_sn.append((cur_s, float(e_cur.item()), lifted.last_dec))
            dedw_m.append(sum(g_acc) / float(len(g_acc)))
            snaps.append(w_sn)
        return dedw_m, snaps

    dedw_f, snaps_f = _sweep(ws)
    dedw_b_r, snaps_b_r = _sweep(list(reversed(ws)))
    dedw_b, snaps_b = list(reversed(dedw_b_r)), list(reversed(snaps_b_r))
    w_t = torch.tensor(ws, dtype=torch.float64)
    dg_fwd = -float(torch.trapezoid(torch.tensor(dedw_f, dtype=torch.float64), w_t).item())
    dg_bwd = -float(torch.trapezoid(torch.tensor(dedw_b, dtype=torch.float64), w_t).item())
    dg_bar, min_ov = 0.0, 1.0
    with torch.no_grad():
        for k in range(len(ws) - 1):
            w0, w1 = ws[k], ws[k + 1]
            du_f = torch.tensor(
                [float(lifted.energy(s, w1, e_dec_in=ed).item()) - e0 for s, e0, ed in snaps_f[k]],
                dtype=torch.float64,
            )
            du_b = torch.tensor(
                [
                    float(lifted.energy(s, w0, e_dec_in=ed).item()) - e1
                    for s, e1, ed in snaps_b[k + 1]
                ],
                dtype=torch.float64,
            )
            d_k, ov_k = bennett_acceptance_ratio(du_f, du_b, temperature_k)
            dg_bar -= d_k
            min_ov = min(min_ov, ov_k)
    s_ok, s_max = True, 0.0
    if sheaf_fuser is not None:
        for w_sn in snaps_f + snaps_b:
            res = sheaf_fuser.fuse([e0 for _, e0, _ in w_sn])
            s_ok, s_max = (s_ok and res.quorum_ok), max(s_max, res.sheaf_energy)
    return FreeEnergyReport(
        dg_fwd * KCAL_PER_EV, dg_bwd * KCAL_PER_EV, dg_bar * KCAL_PER_EV,
        abs(dg_fwd - dg_bwd) * KCAL_PER_EV, min_ov, ws, dedw_f, dedw_b, s_ok, s_max,
    )
