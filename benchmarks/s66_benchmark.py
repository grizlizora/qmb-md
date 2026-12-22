"""CLI runner for official Psi4 S66 (Rezac 2011 CCSD(T)/CBS) blind benchmark."""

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

from qmb_md.checkpoint_io import load_potential_checkpoint  # noqa: E402
from qmb_md.energy_head import QMBMDPotential  # noqa: E402
from qmb_md.s22_runner import (  # noqa: E402
    S22Report,
    evaluate_s22,
    fetch_psi4_s66,
    parse_psi4_dimer_db,
    spearman_corr,
)


def _label_shuffle_canary(rep: S22Report, seed: int = 2026) -> float:
    pred = np.array([r.qmb_md_kcal for r in rep.results], dtype=np.float64)
    ref = np.array([r.ref_kcal for r in rep.results], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    return spearman_corr(pred, rng.permutation(ref))


def format_markdown(rep: S22Report, shuf_rho: float) -> str:
    lines = [
        "| # | Complex | Subset | N | QMB-MD (kcal/mol) | CCSD(T)/CBS S66 | Error |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rep.results:
        lines.append(
            f"| {r.index} | {r.name} | {r.subset} | {r.n_atoms} | "
            f"`{r.qmb_md_kcal:+.3f}` | `{r.ref_kcal:+.3f}` | `{r.err_kcal:+.3f}` |"
        )
    lines.extend([
        "",
        f"- **Dimers:** `{rep.n_dimers}` (`zero_posthoc_offset=True`, "
        f"`zero_shot_no_s66_training={rep.zero_shot_no_s22_training}`, "
        f"`wall_s={rep.wall_s:.3f} s`)",
        f"- **Overall:** `MAE = {rep.mae_kcal:.3f}`, `RMSE = {rep.rmse_kcal:.3f}`, "
        f"`Bias = {rep.bias_kcal:+.3f}` kcal/mol, `Pearson r = {rep.pearson_r:.4f}`, "
        f"`Spearman rho = {rep.spearman_rho:.4f}`, "
        f"`label_shuffle_spearman_rho = {shuf_rho:+.4f}`, "
        f"`sign_matches = {rep.sign_matches}/{rep.n_dimers}`",
    ])
    for sub, mae in rep.subset_mae_kcal.items():
        rmse = rep.subset_rmse_kcal[sub]
        lines.append(f"- **{sub}:** `MAE = {mae:.3f}` kcal/mol, `RMSE = {rmse:.3f}` kcal/mol")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Official Psi4 S66 blind zero-shot runner")
    ap.add_argument("--fetch-psi4", action="store_true", help="Fetch Psi4 S66.py if missing")
    ap.add_argument("--psi4-file", type=Path, default=Path("data/s66/S66.py"))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--markdown", action="store_true")
    ns = ap.parse_args(argv)

    torch.set_num_threads(1)
    psi4_path = ns.psi4_file if ns.psi4_file.is_absolute() else (ROOT / ns.psi4_file)
    if ns.fetch_psi4:
        fetch_psi4_s66(psi4_path)
    if not psi4_path.exists():
        raise FileNotFoundError(f"Psi4 S66.py not found at {psi4_path}; pass --fetch-psi4.")

    entries = parse_psi4_dimer_db(psi4_path)
    pot = QMBMDPotential(use_polarization=True)
    if ns.checkpoint:
        load_potential_checkpoint(pot, ns.checkpoint)
    rep = evaluate_s22(entries, pot, zero_shot=(ns.checkpoint is None))
    shuf_rho = _label_shuffle_canary(rep, seed=2026)
    payload = {
        **dataclasses.asdict(rep),
        "zero_shot_no_s66_training": ns.checkpoint is None,
        "label_shuffle_spearman_rho": round(shuf_rho, 4),
    }

    if ns.out is not None:
        out_path = ns.out if ns.out.is_absolute() else (ROOT / ns.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(format_markdown(rep, shuf_rho) if ns.markdown else json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
