"""Stage 5 real industry benchmark CLI: SAMPL, BindingDB & CASP (W5-4, K15/K16)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from qmb_md.checkpoint_io import load_potential_checkpoint
from qmb_md.constants import KCAL_PER_EV
from qmb_md.energy_head import QMBMDPotential
from qmb_md.industry_benchmarks import load_xyz_or_pdb, run_industry_suite


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def main() -> None:
    ap = argparse.ArgumentParser(description="QMB-MD Stage 5 Industry Suite (SAMPL/BindingDB/CASP)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--pbc-sampl", action="store_true")
    ap.add_argument("--holographic-sampl", action="store_true")
    ap.add_argument("--pdb-file", type=str, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    q = bool(args.quick)
    t0 = time.perf_counter()
    pot = QMBMDPotential(use_polarization=True)
    ckpt_loaded = False
    if args.checkpoint:
        load_potential_checkpoint(pot, args.checkpoint)
        ckpt_loaded = True
    pbc_bl = 14.0 if args.pbc_sampl else None
    rep = run_industry_suite(
        pot, n_waters=6 if q else 10, n_windows=3 if q else 5,
        steps_per_win=2 if q else 3, pbc_box_len=pbc_bl,
        use_holographic_rf=bool(args.holographic_sampl), seed=int(args.seed),
    )
    ext_eval: dict[str, object] | None = None
    if args.pdb_file:
        st_ext = load_xyz_or_pdb(args.pdb_file)
        e_ext, f_ext = pot.energy_and_forces(st_ext)
        ext_eval = {
            "path": args.pdb_file, "n_atoms": st_ext.n_atoms,
            "energy_kcal": round(float(e_ext.item()) * KCAL_PER_EV, 3),
            "max_force_eV_A": round(float(f_ext.abs().max().item()), 4),
            "finite": bool(torch.isfinite(f_ext).all().item()),
        }
    out = {
        "seed": int(args.seed), "git_sha": _git_sha(), "quick": q,
        "checkpoint_loaded": ckpt_loaded, "pbc_sampl": bool(args.pbc_sampl),
        "holographic_sampl": bool(args.holographic_sampl),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "sampl": {
            "guests": {
                r.guest_name: {
                    "dg_bind_kcal": round(r.report.dg_bind_kcal, 3),
                    "exp_dg_kcal": r.exp_dg_kcal,
                    "min_overlap": round(
                        min(r.report.min_overlap_complex, r.report.min_overlap_solvent), 4
                    ),
                }
                for r in rep.sampl.results
            },
            "rmse_kcal": round(rep.sampl.rmse_kcal, 3),
            "mae_kcal": round(rep.sampl.mae_kcal, 3),
            "cation_beats_neutral": rep.sampl.cation_beats_neutral,
            "zero_posthoc_offset": rep.sampl.zero_posthoc_offset,
        },
        "bindingdb": {
            "zn_sulfonamide_de_kcal": round(rep.bindingdb.zn_sulfonamide_de_kcal, 3),
            "zn_propane_de_kcal": round(rep.bindingdb.zn_propane_de_kcal, 3),
            "zn_coordination_strong": rep.bindingdb.zn_coordination_strong,
            "phenyl_series_kcal": rep.bindingdb.phenyl_series_kcal,
            "zero_posthoc_offset": rep.bindingdb.zero_posthoc_offset,
        },
        "casp": {
            "native_energy_kcal": round(rep.casp.native_energy_kcal, 3),
            "decoy_energies_kcal": {
                k: round(v, 3) for k, v in rep.casp.decoy_energies_kcal.items()
            },
            "mean_decoy_energy_kcal": round(rep.casp.mean_decoy_energy_kcal, 3),
            "energy_gap_kcal": round(rep.casp.energy_gap_kcal, 3),
            "z_score": round(rep.casp.z_score, 3),
            "native_rank": rep.casp.native_rank,
            "zero_posthoc_offset": rep.casp.zero_posthoc_offset,
        },
        "external_structure": ext_eval,
        "zero_posthoc_offset": rep.zero_posthoc_offset,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
