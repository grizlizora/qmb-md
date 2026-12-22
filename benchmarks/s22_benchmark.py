"""CLI runner for official Psi4 S22 (CCSD(T)/CBS S22B) zero-shot benchmark (W9-2)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qmb_md.checkpoint_io import load_potential_checkpoint  # noqa: E402
from qmb_md.energy_head import QMBMDPotential  # noqa: E402
from qmb_md.s22_runner import S22Report, evaluate_s22, fetch_psi4_s22, parse_psi4_s22  # noqa: E402


def format_markdown(rep: S22Report) -> str:
    """Format a GitHub-ready Markdown table of all dimers + honest summary metrics."""
    lines = [
        "| # | Complex | Subset | N | QMB-MD (kcal/mol) | CCSD(T)/CBS S22B | Error |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rep.results:
        lines.append(
            f"| {r.index} | {r.name} | {r.subset} | {r.n_atoms} | "
            f"`{r.qmb_md_kcal:+.3f}` | `{r.ref_kcal:+.3f}` | `{r.err_kcal:+.3f}` |"
        )
    lines.extend([
        "",
        f"- **Dimers:** `{rep.n_dimers}` (`zero_posthoc_offset={rep.zero_posthoc_offset}`, "
        f"`zero_shot_no_s22_training={rep.zero_shot_no_s22_training}`, "
        f"`wall_s={rep.wall_s:.3f} s`)",
        f"- **Overall:** `MAE = {rep.mae_kcal:.3f}`, `RMSE = {rep.rmse_kcal:.3f}`, "
        f"`Bias = {rep.bias_kcal:+.3f}` kcal/mol, `Pearson r = {rep.pearson_r:.4f}`, "
        f"`Spearman rho = {rep.spearman_rho:.4f}`, "
        f"`sign_matches = {rep.sign_matches}/{rep.n_dimers}`",
    ])
    for sub, mae in rep.subset_mae_kcal.items():
        rmse = rep.subset_rmse_kcal[sub]
        lines.append(f"- **{sub}:** `MAE = {mae:.3f}` kcal/mol, `RMSE = {rmse:.3f}` kcal/mol")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Official Psi4 S22 (S22B) zero-shot runner")
    ap.add_argument("--fetch-psi4", action="store_true", help="Fetch Psi4 S22.py if missing")
    ap.add_argument("--psi4-file", type=Path, default=Path("data/s22/S22.py"))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--markdown", action="store_true")
    ns = ap.parse_args(argv)

    torch.set_num_threads(1)
    psi4_path = ns.psi4_file if ns.psi4_file.is_absolute() else (ROOT / ns.psi4_file)
    if ns.fetch_psi4:
        fetch_psi4_s22(psi4_path)
    if not psi4_path.exists():
        raise FileNotFoundError(
            f"Psi4 S22.py not found at {psi4_path}. Re-run with --fetch-psi4 to download it."
        )

    entries = parse_psi4_s22(psi4_path)
    pot = QMBMDPotential(use_polarization=True)
    if ns.checkpoint:
        load_potential_checkpoint(pot, ns.checkpoint)
    rep = evaluate_s22(entries, pot, zero_shot=(ns.checkpoint is None))
    payload = dataclasses.asdict(rep)

    if ns.out is not None:
        out_path = ns.out if ns.out.is_absolute() else (ROOT / ns.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(format_markdown(rep) if ns.markdown else json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
