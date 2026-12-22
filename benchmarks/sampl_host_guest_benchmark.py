"""SAMPL-style 18-crown-6 multi-guest host-guest benchmark CLI (Stage 4, W4-3)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from qmb_md.checkpoint_io import load_potential_checkpoint
from qmb_md.energy_head import QMBMDPotential
from qmb_md.sampl_suite import evaluate_sampl_18c6_suite


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def main() -> None:
    ap = argparse.ArgumentParser(description="QMB-MD Stage 4 SAMPL-Style 18-Crown-6 Benchmark")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--n-waters", type=int, default=12)
    ap.add_argument("--ti-windows", type=int, default=5)
    ap.add_argument("--steps-per-win", type=int, default=3)
    ap.add_argument("--include-nqe", action="store_true")
    ap.add_argument("--pbc-box-len", type=float, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    q = bool(args.quick)
    n_wat = 8 if q else int(args.n_waters)
    n_win = 4 if q else int(args.ti_windows)
    st_w = 2 if q else int(args.steps_per_win)
    t0 = time.perf_counter()
    pot = QMBMDPotential(use_polarization=True)
    ckpt_meta: dict[str, object] | None = None
    if args.checkpoint:
        ckpt_meta = load_potential_checkpoint(pot, args.checkpoint)
    suite = evaluate_sampl_18c6_suite(
        pot, n_waters=n_wat, n_windows=n_win, steps_per_win=st_w,
        include_nqe=bool(args.include_nqe), seed=int(args.seed), pbc_box_len=args.pbc_box_len,
    )
    guests_out = [
        {
            "guest": r.guest_name, "formal_charge": r.formal_charge,
            "dg_complex_bar_kcal": round(r.report.dg_complex_bar_kcal, 3),
            "dg_solvent_bar_kcal": round(r.report.dg_solvent_bar_kcal, 3),
            "dg_rest_kcal": round(r.report.dg_rest_kcal, 3),
            "dg_bind_kcal": round(r.report.dg_bind_kcal, 3),
            "delta_g_nqe_kcal": round(r.report.delta_g_nqe_kcal, 3),
            "dg_bind_nqe_kcal": round(r.report.dg_bind_nqe_kcal, 3),
            "exp_dg_kcal": r.exp_dg_kcal,
            "hysteresis_complex_kcal": round(r.report.hysteresis_complex_kcal, 3),
            "hysteresis_solvent_kcal": round(r.report.hysteresis_solvent_kcal, 3),
            "min_overlap_complex": round(r.report.min_overlap_complex, 4),
            "min_overlap_solvent": round(r.report.min_overlap_solvent, 4),
        }
        for r in suite.results
    ]
    out = {
        "seed": int(args.seed), "git_sha": _git_sha(), "quick": q,
        "checkpoint": args.checkpoint, "checkpoint_loaded": ckpt_meta is not None,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "n_waters": n_wat, "ti_windows": n_win, "steps_per_win": st_w,
        "include_nqe": bool(args.include_nqe),
        "guests": guests_out,
        "rmse_kcal": round(suite.rmse_kcal, 3),
        "mae_kcal": round(suite.mae_kcal, 3),
        "cation_mean_dg_kcal": round(suite.cation_mean_dg_kcal, 3),
        "neutral_dg_kcal": round(suite.neutral_dg_kcal, 3),
        "cation_beats_neutral": suite.cation_beats_neutral,
        "min_overlap": round(suite.min_overlap, 4),
        "max_hysteresis_kcal": round(suite.max_hysteresis_kcal, 3),
        "zero_posthoc_offset": suite.zero_posthoc_offset,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
