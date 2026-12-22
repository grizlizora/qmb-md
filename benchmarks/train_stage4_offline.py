"""Offline tetrahedral liquid-water calibration, NPT check & SHA-256 checkpoint CLI (W4-3)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from qmb_md import observables as obs
from qmb_md.barostat import BussiCRescaleBarostat
from qmb_md.checkpoint_io import make_tetrahedral_water_box, save_potential_checkpoint
from qmb_md.condensed_calibrator import calibrate_condensed_phase
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import water_bonds_and_mols, water_monomer


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def _run_npt_check(
    pot: QMBMDPotential, box: AtomState, npt_steps: int, dt_fs: float, temp_k: float, seed: int
) -> dict[str, float]:
    seed_everything(seed)
    n_mol, masses = box.n_atoms // 3, box.resolved_masses()
    sig = torch.sqrt(KB_EV_PER_K * temp_k / (masses * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)
    v = torch.randn_like(box.positions) * sig
    v = v - (masses.unsqueeze(-1) * v).sum(dim=0, keepdim=True) / masses.sum()
    baro = BussiCRescaleBarostat(target_pressure_bar=1.0, temperature_k=temp_k, tau_p_fs=100.0)
    gen = torch.Generator().manual_seed(seed)
    cur_s, cur_v, cur_f = box, v, None
    pos_f, cell_f, e_pots, pressures = [], [], [], []
    for _ in range(npt_steps):
        cur_s, cur_v, cur_f, tel = baro.step(
            pot, cur_s, cur_v, dt_fs, forces_in=cur_f, generator=gen
        )
        assert cur_s.cell is not None
        pos_f.append(cur_s.positions.detach()); cell_f.append(cur_s.cell.detach())  # noqa: E702
        e_pots.append(tel.energy_pot_ev); pressures.append(tel.pressure_bar)  # noqa: E702
    half = max(1, npt_steps // 2)
    r_lim = min(6.0, float(cell_f[-1][0, 0].item()) * 0.48)
    r_oo, g_oo = obs.compute_rdf(
        pos_f[half:], box.species, cell_f[half:], box.pbc, 8, 8, r_max=r_lim
    )
    sh1 = (r_oo >= 2.2) & (r_oo <= 3.6)
    g1 = torch.where(sh1, g_oo, torch.full_like(g_oo, -1.0))
    pk = int(torch.argmax(g1 if bool(sh1.any()) else g_oo).item())
    c_m, s_m = water_monomer()
    m1, b1 = water_bonds_and_mols(1)
    e_gas = float(
        pot.energy(AtomState(torch.tensor(c_m, dtype=torch.float64), torch.tensor(s_m), mol_ids=m1, bonds=b1)).item()  # noqa: E501
    )
    dh_npt = obs.enthalpy_of_vaporization_kcal(
        sum(e_pots[half:]) / float(len(e_pots[half:])), n_mol, e_gas, temp_k
    )
    return {
        "r_oo_first_peak_ang": round(float(r_oo[pk].item()), 3),
        "g_oo_first_peak": round(float(g_oo[pk].item()), 3),
        "rho_g_cm3": round(obs.running_density_g_cm3(masses, cell_f[half:]), 4),
        "mean_pressure_bar": round(sum(pressures[half:]) / float(len(pressures[half:])), 1),
        "npt_dh_vap_kcal": round(dh_npt, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QMB-MD Stage 4 Offline Tetrahedral Calibration")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--npt-steps", type=int, default=40)
    ap.add_argument("--save", type=str, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    q = bool(args.quick)
    steps, npt_steps = (5 if q else int(args.steps)), (12 if q else int(args.npt_steps))
    t0 = time.perf_counter()
    box = make_tetrahedral_water_box(4, sd_steps=12, seed=int(args.seed))
    pot = QMBMDPotential(use_polarization=True)
    cal = calibrate_condensed_phase(pot, box, steps=steps, lr=float(args.lr), seed=int(args.seed))
    npt = _run_npt_check(pot, box, npt_steps, 0.25, 300.0, int(args.seed))
    git_sha = _git_sha()
    ckpt_sha: str | None = None
    if args.save:
        ckpt_sha = save_potential_checkpoint(
            pot, args.save,
            metadata={
                "git_sha": git_sha, "steps": cal.steps,
                "final_dh_vap_kcal": cal.final_dh_vap_kcal,
                "hexamer_order_ok": cal.hexamer_order_ok, "zero_posthoc_offset": True,
            },
        )
    out = {
        "seed": int(args.seed), "git_sha": git_sha, "quick": q,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "steps": cal.steps,
        "initial_loss": round(cal.initial_loss, 4), "final_loss": round(cal.final_loss, 4),
        "initial_dh_vap_kcal": round(cal.initial_dh_vap_kcal, 3),
        "final_dh_vap_kcal": round(cal.final_dh_vap_kcal, 3),
        "final_pressure_bar": round(cal.final_pressure_bar, 1),
        "r_oo_first_peak_ang": npt["r_oo_first_peak_ang"],
        "g_oo_first_peak": npt["g_oo_first_peak"],
        "rho_g_cm3": npt["rho_g_cm3"],
        "npt_mean_pressure_bar": npt["mean_pressure_bar"],
        "npt_dh_vap_kcal": npt["npt_dh_vap_kcal"],
        "hexamer_order_ok": cal.hexamer_order_ok,
        "checkpoint_sha256": ckpt_sha,
        "zero_posthoc_offset": True,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
