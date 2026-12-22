"""CLI runner for official MobleyLab FreeSolv blind hydration benchmark."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qmb_md.energy_head import QMBMDPotential  # noqa: E402
from qmb_md.freesolv_runner import (  # noqa: E402
    FreeSolvReport,
    evaluate_freesolv,
    fetch_freesolv,
    parse_freesolv_database,
    parse_freesolv_uncertainties,
)
from qmb_md.gb_calibrator import (  # noqa: E402
    GBCalibrationReport,
    calibrate_gb_sasa_freesolv,
    split_freesolv_50_50,
)
from qmb_md.holographic_boundary import HolographicReactionField  # noqa: E402


def format_markdown(
    rep: FreeSolvReport, *, mode: str = "single_sphere",
    cal: GBCalibrationReport | None = None, before: FreeSolvReport | None = None,
) -> str:
    lines = [
        "| Compound | Name | N | QMB-MD dG_hyd (kcal/mol) | Expt dG_hyd | Error |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rep.results[:15]:
        lines.append(
            f"| `{r.cid}` | {r.name[:34]} | {r.n_atoms} | "
            f"`{r.qmb_md_kcal:+.3f}` | `{r.expt_kcal:+.3f}` | `{r.err_kcal:+.3f}` |"
        )
    if rep.n_mols > 15:
        lines.append(f"| ... | *({rep.n_mols - 15} more molecules in JSON)* | | | | |")
    lines.extend([
        "",
        f"- **Mode:** `{mode}` | **Blind Test Molecules:** `{rep.n_mols}` "
        f"(`zero_posthoc_offset={rep.zero_posthoc_offset}`, `wall_s={rep.wall_s:.3f} s`)",
        f"- **Blind Test Metrics:** `MAE = {rep.mae_kcal:.3f}`, `RMSE = {rep.rmse_kcal:.3f}`, "
        f"`Bias = {rep.bias_kcal:+.3f}` kcal/mol, `Pearson r = {rep.pearson_r:.4f}`, "
        f"`Spearman rho = {rep.spearman_rho:.4f}`, "
        f"`shuffled_spearman_rho = {rep.shuffled_spearman_rho:+.4f}`",
    ])
    if before is not None and cal is not None:
        lines.append(
            f"- **Before Calibration (same blind test split):** `MAE = {before.mae_kcal:.3f}`, "
            f"`RMSE = {before.rmse_kcal:.3f}`, `Pearson r = {before.pearson_r:.4f}`, "
            f"`Spearman rho = {before.spearman_rho:.4f}`"
        )
        lines.append(
            f"- **8-Param NSD Gaussian-GB/COSMO Fit (Train N={cal.n_train}, 0% test overlap):** "
            f"`gamma_cav={cal.gamma_cav:.5f}`, `c_disp={cal.c_disp:.5f}`, `c_pi={cal.c_pi:.5f}`, "
            f"`c_don_oh={cal.c_don_oh:.3f}`, `c_don_nh={cal.c_don_nh:.3f}`, "
            f"`c_acc_o={cal.c_acc_o:.3f}`, `c_acc_n={cal.c_acc_n:.3f}`, `c_gb={cal.c_gb:.4f}`"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MobleyLab FreeSolv blind hydration benchmark")
    ap.add_argument("--fetch", action="store_true", help="Download FreeSolv database + SDFs")
    ap.add_argument("--data-dir", type=Path, default=Path("data/freesolv"))
    ap.add_argument("--mode", choices=("single_sphere", "gb_sasa"), default="single_sphere")
    ap.add_argument("--calibrate-gb", action="store_true", help="Fit 6 GB+probe params on train")
    ap.add_argument("--gb-steps", type=int, default=160)
    ap.add_argument("--max-mols", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--markdown", action="store_true")
    ns = ap.parse_args(argv)

    torch.set_num_threads(1)
    data_dir = ns.data_dir if ns.data_dir.is_absolute() else (ROOT / ns.data_dir)
    db_path, sdf_dir = fetch_freesolv(data_dir) if ns.fetch else (data_dir / "database.txt", data_dir / "sdf")  # noqa: E501
    if not db_path.exists() or not sdf_dir.exists():
        raise FileNotFoundError(f"FreeSolv data missing in {data_dir}; pass --fetch.")

    entries = [e for e in parse_freesolv_database(db_path) if (sdf_dir / f"{e[0]}.sdf").is_file()]
    pot_vac = QMBMDPotential(use_polarization=True)
    pot_holo = QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField(mode=ns.mode))  # noqa: E501
    cal: GBCalibrationReport | None = None
    before_rep: FreeSolvReport | None = None
    if ns.calibrate_gb:
        if ns.mode != "gb_sasa":
            raise ValueError("--calibrate-gb requires --mode gb_sasa")
        rng = np.random.default_rng(int(ns.seed))
        pick = sorted(rng.permutation(len(entries))[: max(2, min(int(ns.max_mols), len(entries)))].tolist())  # noqa: E501
        subset = [entries[i] for i in pick]
        train_e, test_e = split_freesolv_50_50(subset)
        unc = parse_freesolv_uncertainties(db_path)
        before_rep = evaluate_freesolv(test_e, sdf_dir, pot_vac, pot_holo, max_mols=len(test_e), seed=ns.seed)  # noqa: E501
        cal = calibrate_gb_sasa_freesolv(train_e, sdf_dir, unc, pot_vac, pot_holo, steps=int(ns.gb_steps))  # noqa: E501
        rep = evaluate_freesolv(test_e, sdf_dir, pot_vac, pot_holo, max_mols=len(test_e), seed=ns.seed)  # noqa: E501
        rep = dataclasses.replace(rep, zero_shot_no_freesolv_training=False)
    else:
        rep = evaluate_freesolv(entries, sdf_dir, pot_vac, pot_holo, max_mols=ns.max_mols, seed=ns.seed)  # noqa: E501

    payload: dict[str, object] = {"mode": ns.mode, **dataclasses.asdict(rep)}
    if cal is not None and before_rep is not None:
        payload["blind_test_zero_overlap"] = True
        payload["gb_calibration"] = dataclasses.asdict(cal)
        payload["blind_test_before"] = {
            "n_mols": before_rep.n_mols, "mae_kcal": round(before_rep.mae_kcal, 4),
            "rmse_kcal": round(before_rep.rmse_kcal, 4), "bias_kcal": round(before_rep.bias_kcal, 4),  # noqa: E501
            "pearson_r": round(before_rep.pearson_r, 4), "spearman_rho": round(before_rep.spearman_rho, 4),  # noqa: E501
        }
    if ns.out is not None:
        out_path = ns.out if ns.out.is_absolute() else (ROOT / ns.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(format_markdown(rep, mode=ns.mode, cal=cal, before=before_rep) if ns.markdown else json.dumps(payload, indent=2))  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
