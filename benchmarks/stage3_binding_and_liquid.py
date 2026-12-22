"""Stage 3 reproducible benchmark: condensed liquid water (Gate 3) & 18c6+MeNH3+ (Gate 4)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from qmb_md import observables as obs
from qmb_md.barostat import BussiCRescaleBarostat
from qmb_md.binding_cycle import estimate_host_guest_dg_bind
from qmb_md.condensed_calibrator import calibrate_condensed_phase, make_relaxed_water_box
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import water_bonds_and_mols, water_monomer
from qmb_md.host_guest_fixtures import make_18c6_menh3_complex, make_menh3_water_cluster


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def _run_relaxed_gate3(
    pot: QMBMDPotential, box: AtomState, npt_steps: int, dt_fs: float, temp_k: float, seed: int
) -> dict[str, object]:
    seed_everything(seed)
    n_mol, masses = box.n_atoms // 3, box.resolved_masses()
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
        pos_f.append(cur_s.positions.detach()); cell_f.append(cur_s.cell.detach())  # noqa: E702
        o_f.append(cur_s.positions[o_mask].detach()); e_pots.append(tel.energy_pot_ev)  # noqa: E702
        pressures.append(tel.pressure_bar)
    half = max(1, npt_steps // 2)
    r_lim = min(6.0, float(cell_f[-1][0, 0].item()) * 0.48)
    r_oo, g_oo = obs.compute_rdf(
        pos_f[half:], box.species, cell_f[half:], box.pbc, 8, 8, r_max=r_lim
    )
    sh1 = (r_oo >= 2.2) & (r_oo <= 3.6)
    pk = int(torch.argmax(torch.where(sh1, g_oo, torch.full_like(g_oo, -1.0)) if bool(sh1.any()) else g_oo).item())  # noqa: E501
    rho = obs.running_density_g_cm3(masses, cell_f[half:])
    l_avg = float(torch.abs(torch.linalg.det(cell_f[-1])).item()) ** (1.0 / 3.0)
    d_pbc, d_inf = obs.self_diffusion_yeh_hummer(o_f[half:], dt_fs, l_avg, temp_k)
    c_m, s_m = water_monomer()
    m1, b1 = water_bonds_and_mols(1)
    p_g = torch.tensor(c_m, dtype=torch.float64)
    e_gas = float(pot.energy(AtomState(p_g, torch.tensor(s_m), mol_ids=m1, bonds=b1)).item())
    dh_vap = obs.enthalpy_of_vaporization_kcal(
        sum(e_pots[half:]) / float(len(e_pots[half:])), n_mol, e_gas, temp_k
    )
    return {
        "n_waters": n_mol, "npt_steps": npt_steps,
        "r_oo_first_peak_ang": round(float(r_oo[pk].item()), 3),
        "g_oo_first_peak": round(float(g_oo[pk].item()), 3),
        "rho_g_cm3": round(rho, 4),
        "mean_pressure_bar": round(sum(pressures[half:]) / float(len(pressures[half:])), 1),
        "d_pbc_m2_s": float(f"{d_pbc:.3e}"), "d_inf_m2_s": float(f"{d_inf:.3e}"),
        "dH_vap_kcal_mol": round(dh_vap, 3),
        "exp_targets": {
            "r_oo_ang": 2.8, "rho_g_cm3": 0.997, "d_inf_m2_s": 2.3e-9, "dH_vap_kcal_mol": 10.52,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QMB-MD Stage 3: Condensed Water & 18c6+MeNH3+")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-side", type=int, default=4)
    ap.add_argument("--npt-steps", type=int, default=30); ap.add_argument("--calibrate-steps", type=int, default=8)  # noqa: E501,E702
    ap.add_argument("--ti-windows", type=int, default=7); ap.add_argument("--n-waters", type=int, default=12)  # noqa: E501,E702
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    q = bool(args.quick)
    sd_steps, npt_steps = (12 if q else 20), (12 if q else int(args.npt_steps))
    cal_steps, ti_win = (3 if q else int(args.calibrate_steps)), (5 if q else int(args.ti_windows))
    steps_w, nqe_st = (2 if q else 4), (4 if q else 8)
    t0 = time.perf_counter()
    box = make_relaxed_water_box(int(args.n_side), sd_steps=sd_steps, seed=int(args.seed))
    pot = QMBMDPotential(use_polarization=True)
    cal = calibrate_condensed_phase(pot, box, steps=cal_steps, lr=3e-4, seed=int(args.seed))
    g3 = _run_relaxed_gate3(pot, box, npt_steps, 0.25, 300.0, int(args.seed))
    st_c, g_c, h_c = make_18c6_menh3_complex(int(args.n_waters), seed=int(args.seed))
    st_s, g_s = make_menh3_water_cluster(int(args.n_waters), seed=int(args.seed))
    brep = estimate_host_guest_dg_bind(
        pot, st_c, g_c, h_c, st_s, g_s, n_windows=ti_win, steps_per_win=steps_w,
        include_nqe=True, nqe_steps=nqe_st, seed=int(args.seed),
    )
    out = {
        "seed": int(args.seed), "git_sha": _git_sha(), "quick": bool(args.quick),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "condensed_calibration": {
            "steps": cal.steps, "initial_loss": round(cal.initial_loss, 4),
            "final_loss": round(cal.final_loss, 4),
            "initial_dh_vap_kcal": round(cal.initial_dh_vap_kcal, 3),
            "final_dh_vap_kcal": round(cal.final_dh_vap_kcal, 3),
            "final_pressure_bar": round(cal.final_pressure_bar, 1),
            "hexamer_order_ok": cal.hexamer_order_ok,
        },
        "gate3_relaxed_liquid": g3,
        "gate4_host_guest_18c6_menh3": {
            "n_waters": int(args.n_waters), "n_windows": ti_win,
            "dg_complex_bar_kcal": round(brep.dg_complex_bar_kcal, 3),
            "dg_solvent_bar_kcal": round(brep.dg_solvent_bar_kcal, 3),
            "dg_rest_kcal": round(brep.dg_rest_kcal, 3),
            "dg_bind_kcal": round(brep.dg_bind_kcal, 3),
            "delta_g_nqe_kcal": round(brep.delta_g_nqe_kcal, 3),
            "dg_bind_nqe_kcal": round(brep.dg_bind_nqe_kcal, 3),
            "hysteresis_complex_kcal": round(brep.hysteresis_complex_kcal, 3),
            "hysteresis_solvent_kcal": round(brep.hysteresis_solvent_kcal, 3),
            "min_overlap_complex": round(brep.min_overlap_complex, 4),
            "min_overlap_solvent": round(brep.min_overlap_solvent, 4),
            "exp_target_kcal": -1.5, "zero_posthoc_offset": brep.zero_posthoc_offset,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
