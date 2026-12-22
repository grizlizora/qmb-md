"""CLI runner for reliability-weighted A24+BBI+HSG calibration + blind S22/S66 eval."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qmb_md.checkpoint_io import save_potential_checkpoint  # noqa: E402
from qmb_md.energy_head import QMBMDPotential  # noqa: E402
from qmb_md.organic_calibrator import (  # noqa: E402
    PSI4_A24_RAW_URL,
    PSI4_BBI_RAW_URL,
    PSI4_HSG_RAW_URL,
    WeightedDimer,
    calibrate_organic_reliability,
    filter_a24_no_overlap,
    select_diverse_entries,
)
from qmb_md.s22_runner import (  # noqa: E402
    S22Report,
    evaluate_s22,
    fetch_psi4_db,
    fetch_psi4_s22,
    fetch_psi4_s66,
    parse_psi4_dimer_db,
)


def _brief(rep: S22Report) -> dict[str, object]:
    return {
        "n_dimers": rep.n_dimers,
        "mae_kcal": round(rep.mae_kcal, 4),
        "rmse_kcal": round(rep.rmse_kcal, 4),
        "bias_kcal": round(rep.bias_kcal, 4),
        "pearson_r": round(rep.pearson_r, 4),
        "spearman_rho": round(rep.spearman_rho, 4),
        "sign_matches": rep.sign_matches,
        "subset_mae_kcal": {k: round(v, 4) for k, v in rep.subset_mae_kcal.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reliability-weighted A24+BBI+HSG organic calibrator")
    ap.add_argument("--fetch", action="store_true", help="Download Psi4 A24/BBI/HSG/S22/S66")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--bbi-max", type=int, default=100)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/organic_reliability_v1.pt"))  # noqa: E501
    ap.add_argument("--out", type=Path, default=None)
    ns = ap.parse_args(argv)

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    dd = ns.data_dir if ns.data_dir.is_absolute() else (ROOT / ns.data_dir)
    paths = {
        "a24": dd / "a24" / "A24.py", "bbi": dd / "bbi" / "BBI.py", "hsg": dd / "hsg" / "HSG.py",
        "s22": dd / "s22" / "S22.py", "s66": dd / "s66" / "S66.py",
    }
    if ns.fetch:
        fetch_psi4_db(PSI4_A24_RAW_URL, paths["a24"])
        fetch_psi4_db(PSI4_BBI_RAW_URL, paths["bbi"])
        fetch_psi4_db(PSI4_HSG_RAW_URL, paths["hsg"])
        fetch_psi4_s22(paths["s22"])
        fetch_psi4_s66(paths["s66"])
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing {k} database at {p}; pass --fetch.")

    a24 = filter_a24_no_overlap(parse_psi4_dimer_db(paths["a24"]))
    bbi = select_diverse_entries(parse_psi4_dimer_db(paths["bbi"]), max_count=int(ns.bbi_max))
    hsg = parse_psi4_dimer_db(paths["hsg"])
    s22 = parse_psi4_dimer_db(paths["s22"])
    s66 = parse_psi4_dimer_db(paths["s66"])

    train_set = (
        [WeightedDimer(e, 2.00, "A24") for e in a24]
        + [WeightedDimer(e, 0.16, "BBI") for e in bbi]
        + [WeightedDimer(e, 0.60, "HSG") for e in hsg]
    )
    pot = QMBMDPotential(use_polarization=True)
    s22_before, s66_before = evaluate_s22(s22, pot), evaluate_s22(s66, pot)
    cal = calibrate_organic_reliability(pot, train_set, steps=int(ns.steps), lr=float(ns.lr))
    ckpt_p = ns.checkpoint if ns.checkpoint.is_absolute() else (ROOT / ns.checkpoint)
    sha = save_potential_checkpoint(
        pot, ckpt_p, metadata={
            "zero_posthoc_offset": True,
            "train_datasets": {"A24": len(a24), "BBI": len(bbi), "HSG": len(hsg)},
            "blind_held_out": ["S22", "S66"],
        },
    )
    s22_after, s66_after = evaluate_s22(s22, pot), evaluate_s22(s66, pot)
    payload: dict[str, object] = {
        "wall_s": round(time.perf_counter() - t0, 3),
        "zero_posthoc_offset": True,
        "blind_leakage_weight": 0.0,
        "train_counts": {"A24": len(a24), "BBI": len(bbi), "HSG": len(hsg)},
        "calibration": dataclasses.asdict(cal),
        "checkpoint_sha256": sha,
        "blind_s22_before": _brief(s22_before),
        "blind_s22_after": _brief(s22_after),
        "blind_s66_before": _brief(s66_before),
        "blind_s66_after": _brief(s66_after),
    }
    if ns.out is not None:
        out_p = ns.out if ns.out.is_absolute() else (ROOT / ns.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
