"""Standalone reproducible Gate 3 (liquid water) & Gate 4 (MeOH dG_hyd) benchmark (W4, K8)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from qmb_md import observables as obs
from qmb_md.barostat import BussiCRescaleBarostat
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import (
    make_methanol_water_cluster,
    make_water_box_n,
    water_monomer,
)
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.ti_bar import estimate_dg_4d_ti_bar


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def _run_gate3_liquid(
    pot: QMBMDPotential, n_side: int, npt_steps: int, dt_fs: float, temp_k: float, seed: int
) -> dict[str, object]:
    seed_everything(seed)
    box = make_water_box_n(n_side)
    n_mol = box.n_atoms // 3
    masses = box.resolved_masses()
    sig = torch.sqrt(KB_EV_PER_K * temp_k / (masses * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)
    v = torch.randn_like(box.positions) * sig
    v = v - (masses.unsqueeze(-1) * v).sum(dim=0, keepdim=True) / masses.sum()
    baro = BussiCRescaleBarostat(target_pressure_bar=1.0, temperature_k=temp_k, tau_p_fs=100.0)
    gen = torch.Generator().manual_seed(seed)
    cur_s, cur_v, cur_f = box, v, None
    pos_f, cell_f, o_f, e_pots, pressures = [], [], [], [], []
    o_mask = box.species == 8
    for _ in range(npt_steps):
        cur_s, cur_v, cur_f, tel = baro.step(
            pot, cur_s, cur_v, dt_fs, forces_in=cur_f, generator=gen
        )
        assert cur_s.cell is not None
        pos_f.append(cur_s.positions.detach())
        cell_f.append(cur_s.cell.detach())
        o_f.append(cur_s.positions[o_mask].detach())
        e_pots.append(tel.energy_pot_ev)
        pressures.append(tel.pressure_bar)
    half = max(1, npt_steps // 2)
    r_oo, g_oo = obs.compute_rdf(pos_f[half:], box.species, cell_f[half:], box.pbc, 8, 8, r_max=6.0)
    sh1 = (r_oo >= 2.2) & (r_oo <= 3.6)
    peak_i = int(torch.argmax(torch.where(sh1, g_oo, torch.full_like(g_oo, -1.0)) if bool(sh1.any()) else g_oo).item())  # noqa: E501
    rho = obs.running_density_g_cm3(masses, cell_f[half:])
    l_avg = float(torch.abs(torch.linalg.det(cell_f[-1])).item()) ** (1.0 / 3.0)
    d_pbc, d_inf = obs.self_diffusion_yeh_hummer(o_f[half:], dt_fs, l_avg, temp_k)
    c_m, s_m = water_monomer()
    st_g = AtomState(
        torch.tensor(c_m, dtype=torch.float64), torch.tensor(s_m, dtype=torch.int64),
        mol_ids=torch.zeros(3, dtype=torch.int64),
    )
    e_gas = float(pot.energy(st_g).item())
    e_liq_avg = sum(e_pots[half:]) / float(len(e_pots[half:]))
    dh_vap = obs.enthalpy_of_vaporization_kcal(e_liq_avg, n_mol, e_gas, temp_k)
    return {
        "n_waters": n_mol,
        "npt_steps": npt_steps,
        "r_oo_first_peak_ang": round(float(r_oo[peak_i].item()), 3),
        "g_oo_first_peak": round(float(g_oo[peak_i].item()), 3),
        "rho_g_cm3": round(rho, 4),
        "mean_pressure_bar": round(sum(pressures[half:]) / float(len(pressures[half:])), 1),
        "d_pbc_m2_s": float(f"{d_pbc:.3e}"),
        "d_inf_m2_s": float(f"{d_inf:.3e}"),
        "dH_vap_kcal_mol": round(dh_vap, 3),
        "exp_targets": {
            "r_oo_ang": 2.80, "rho_g_cm3": 0.997, "d_inf_m2_s": 2.30e-9, "dH_vap_kcal_mol": 10.52,
        },
    }


def _run_gate4_meoh(
    pot: QMBMDPotential, n_windows: int, steps_per_win: int, temp_k: float, seed: int
) -> dict[str, object]:
    lig, lig_idx = make_methanol_water_cluster()
    lifted = Lifted4DPotential(pot, lig_idx, w_max=6.5)
    rep = estimate_dg_4d_ti_bar(
        lifted, lig, n_windows=n_windows, steps_per_win=steps_per_win,
        temperature_k=temp_k, seed=seed,
    )
    return {
        "n_windows": n_windows,
        "steps_per_win": steps_per_win,
        "dg_ti_fwd_kcal": round(rep.dg_ti_fwd_kcal, 3),
        "dg_ti_bwd_kcal": round(rep.dg_ti_bwd_kcal, 3),
        "dg_bar_kcal": round(rep.dg_bar_kcal, 3),
        "hysteresis_kcal": round(rep.hysteresis_kcal, 3),
        "min_overlap": round(rep.min_overlap, 4),
        "exp_target_kcal": -5.1,
        "zero_posthoc_offset": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QMB-MD Gate 3 (liquid water) & Gate 4 (MeOH dG_hyd)")
    ap.add_argument("--quick", action="store_true", help="Fast reproducible smoke run (< 5 s)")
    ap.add_argument("--n-side", type=int, default=4, help="Water lattice side (4->64, 6->216)")
    ap.add_argument("--npt-steps", type=int, default=40, help="Number of NPT C-rescale steps")
    ap.add_argument("--ti-windows", type=int, default=9, help="Number of 4D w-lifting windows")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    npt_steps = 16 if args.quick else int(args.npt_steps)
    ti_win = 7 if args.quick else int(args.ti_windows)
    steps_w = 3 if args.quick else 6
    t0 = time.perf_counter()
    pot = QMBMDPotential(use_polarization=True)
    g3 = _run_gate3_liquid(pot, int(args.n_side), npt_steps, 0.25, 300.0, int(args.seed))
    g4 = _run_gate4_meoh(pot, ti_win, steps_w, 300.0, int(args.seed))
    out = {
        "seed": int(args.seed), "git_sha": _git_sha(), "quick": bool(args.quick),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "gate3_liquid_water": g3, "gate4_methanol_dg_hyd": g4,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
