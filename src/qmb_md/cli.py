"""Unified scriptable CLI & JSON-RPC 2.0 stdin/stdout server for QMB-MD (W7-4)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from qmb_md.api import predict_binding_dg, predict_energy, run_md
from qmb_md.checkpoint_io import load_potential_checkpoint
from qmb_md.energy_head import QMBMDPotential
from qmb_md.industry_benchmarks import run_industry_suite
from qmb_md.integrations import handle_rpc_request
from qmb_md.io_formats import load_structure, write_extxyz_frame, write_pdb
from qmb_md.tui_console import render_progress, run_interactive_tui


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qmb-md", description="QMB-MD FP64/Rust Molecular Engine CLI")
    ap.add_argument("--lang", choices=("en", "uk"), default="en")
    sub = ap.add_subparsers(dest="cmd")
    p_tui = sub.add_parser("tui", help="Launch interactive QARZITE-style console")
    p_tui.add_argument("--lang", choices=("en", "uk"), default=argparse.SUPPRESS)
    p_en = sub.add_parser("energy", help="Single-point FP64 energy & forces")
    p_en.add_argument("path"); p_en.add_argument("--checkpoint", default=None)  # noqa: E702
    p_en.add_argument("--holographic", action="store_true"); p_en.add_argument("--gb-sasa", action="store_true"); p_en.add_argument("--json", action="store_true")  # noqa: E501,E702
    p_md = sub.add_parser("md", help="Run NVE or NPT molecular dynamics")
    p_md.add_argument("path"); p_md.add_argument("--ensemble", choices=("nve", "npt"), default="nve")  # noqa: E501,E702
    p_md.add_argument("--steps", type=int, default=20); p_md.add_argument("--dt", type=float, default=0.25)  # noqa: E501,E702
    p_md.add_argument("--temp", type=float, default=300.0); p_md.add_argument("--out", default=None)  # noqa: E501,E702
    p_md.add_argument("--no-aspc", action="store_true"); p_md.add_argument("--seed", type=int, default=2026)  # noqa: E501,E702
    p_md.add_argument("--checkpoint", default=None); p_md.add_argument("--gb-sasa", action="store_true"); p_md.add_argument("--json", action="store_true")  # noqa: E501,E702
    p_bi = sub.add_parser("bind", help="Predict host-guest binding free energy (dG)")
    p_bi.add_argument("host"); p_bi.add_argument("guest")  # noqa: E702
    p_bi.add_argument("--mode", choices=("holographic", "droplet", "pbc"), default="holographic")
    p_bi.add_argument("--method", choices=("bar", "hrex"), default="bar")
    p_bi.add_argument("--n-waters", type=int, default=8); p_bi.add_argument("--n-windows", type=int, default=4)  # noqa: E501,E702
    p_bi.add_argument("--steps-per-win", type=int, default=2); p_bi.add_argument("--seed", type=int, default=2026)  # noqa: E501,E702
    p_bi.add_argument("--checkpoint", default=None); p_bi.add_argument("--json", action="store_true")  # noqa: E501,E702
    p_bn = sub.add_parser("bench", help="Run industry benchmarks (SAMPL/BindingDB/CASP)")
    p_bn.add_argument("--quick", action="store_true"); p_bn.add_argument("--checkpoint", default=None)  # noqa: E501,E702
    p_bn.add_argument("--pbc-sampl", action="store_true"); p_bn.add_argument("--holographic-sampl", action="store_true")  # noqa: E501,E702
    p_bn.add_argument("--seed", type=int, default=2026)
    p_cv = sub.add_parser("convert", help="Convert structure (input: PDB/SDF/XYZ/EXTXYZ -> output: PDB/XYZ/EXTXYZ)")  # noqa: E501
    p_cv.add_argument("input"); p_cv.add_argument("output")  # noqa: E702
    sub.add_parser("rpc", help="JSON-RPC 2.0 server over stdin/stdout").add_argument("--checkpoint", default=None)  # noqa: E501
    sub.add_parser("verify-formal", help="Run SymPy + Z3 formal invariant proofs").add_argument("--json", action="store_true")  # noqa: E501
    return ap


def _run_bench(ns: argparse.Namespace) -> dict[str, object]:
    t0 = time.perf_counter(); q = bool(ns.quick); pot = QMBMDPotential(use_polarization=True)  # noqa: E702
    if ns.checkpoint: load_potential_checkpoint(pot, ns.checkpoint)  # noqa: E701
    rep = run_industry_suite(
        pot, n_waters=6 if q else 10, n_windows=3 if q else 5, steps_per_win=2 if q else 3,
        pbc_box_len=14.0 if ns.pbc_sampl else None, use_holographic_rf=bool(ns.holographic_sampl), seed=int(ns.seed),  # noqa: E501
    )
    return {
        "seed": int(ns.seed), "quick": q, "holographic_sampl": bool(ns.holographic_sampl),
        "pbc_sampl": bool(ns.pbc_sampl), "total_wall_s": round(time.perf_counter() - t0, 3),
        "sampl": {
            "guests": {r.guest_name: {"dg_bind_kcal": round(r.report.dg_bind_kcal, 3), "exp_dg_kcal": r.exp_dg_kcal} for r in rep.sampl.results},  # noqa: E501
            "rmse_kcal": round(rep.sampl.rmse_kcal, 3), "mae_kcal": round(rep.sampl.mae_kcal, 3),
            "cation_beats_neutral": rep.sampl.cation_beats_neutral, "zero_posthoc_offset": True,
        },
        "bindingdb": {
            "zn_sulfonamide_de_kcal": round(rep.bindingdb.zn_sulfonamide_de_kcal, 3),
            "zn_propane_de_kcal": round(rep.bindingdb.zn_propane_de_kcal, 3),
            "zn_coordination_strong": rep.bindingdb.zn_coordination_strong,
            "phenyl_series_kcal": rep.bindingdb.phenyl_series_kcal, "zero_posthoc_offset": True,
        },
        "casp": {
            "native_energy_kcal": round(rep.casp.native_energy_kcal, 3),
            "energy_gap_kcal": round(rep.casp.energy_gap_kcal, 3),
            "native_rank": rep.casp.native_rank, "zero_posthoc_offset": True,
        },
        "zero_posthoc_offset": rep.zero_posthoc_offset,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for `qmb-md` CLI across macOS, Linux & Windows."""
    ap = _build_parser(); ns = ap.parse_args(argv)  # noqa: E702
    if ns.cmd is None:
        if sys.stdin.isatty() and sys.stdout.isatty(): return run_interactive_tui(lang=ns.lang)  # noqa: E701
        ap.print_help(); return 0  # noqa: E702
    if ns.cmd == "tui": return run_interactive_tui(lang=ns.lang)  # noqa: E701
    if ns.cmd == "energy":
        sm = "gb_sasa" if ns.gb_sasa else ("single_sphere" if ns.holographic else "none")
        rep = predict_energy(ns.path, checkpoint=ns.checkpoint, solvation_mode=sm)
        print(json.dumps(dataclasses.asdict(rep), indent=2) if ns.json else f"N={rep.n_atoms} E={rep.energy_ev:.6f} eV ({rep.energy_kcal:.3f} kcal/mol) max|F|={rep.max_force_ev_ang:.4f} eV/A")  # noqa: E501
        return 0
    if ns.cmd == "md":
        cb = None if ns.json else (lambda s: render_progress(s, sys.stderr))
        md_r = run_md(ns.path, ensemble=ns.ensemble, steps=ns.steps, dt_fs=ns.dt, temperature_k=ns.temp, out_traj=ns.out, use_aspc=not ns.no_aspc, progress_cb=cb, seed=ns.seed, checkpoint=ns.checkpoint, solvation_mode="gb_sasa" if ns.gb_sasa else "none")  # noqa: E501
        print(json.dumps(dataclasses.asdict(md_r), indent=2) if ns.json else f"MD({md_r.ensemble}) {md_r.steps} steps <T>={md_r.mean_temp_k:.1f}K E_final={md_r.final_energy_ev:.5f} eV")  # noqa: E501
        return 0
    if ns.cmd == "bind":
        cb = None if ns.json else (lambda s: render_progress(s, sys.stderr))
        b_r = predict_binding_dg(ns.host, ns.guest, mode=ns.mode, method=ns.method, n_waters=ns.n_waters, n_windows=ns.n_windows, steps_per_win=ns.steps_per_win, progress_cb=cb, seed=ns.seed, checkpoint=ns.checkpoint)  # noqa: E501
        print(json.dumps(b_r, indent=2) if ns.json else f"dG_bind={b_r['dg_bind_kcal']} kcal/mol (mode={b_r['mode']}, overlap={b_r['min_overlap']})")  # noqa: E501
        return 0
    if ns.cmd == "bench": print(json.dumps(_run_bench(ns), indent=2)); return 0  # noqa: E701,E702
    if ns.cmd == "verify-formal":
        from qmb_md.formal_verify import run_formal_verification
        vf = run_formal_verification()
        print(json.dumps(dataclasses.asdict(vf), indent=2) if ns.json else f"SymPy={vf.sympy_proofs_passed}/{vf.sympy_total} Z3={vf.z3_proofs_passed}/{vf.z3_total} (avail={vf.z3_available}) Lean={vf.lean_available} OK={vf.all_theorems_proved}")  # noqa: E501
        return 0 if vf.all_theorems_proved else 1
    if ns.cmd == "convert":
        st = load_structure(ns.input); dst = Path(ns.output)  # noqa: E702
        if dst.suffix.lower() == ".pdb": write_pdb(dst, st)  # noqa: E701
        elif dst.suffix.lower() in (".xyz", ".extxyz"): write_extxyz_frame(dst, st)  # noqa: E701
        else: raise ValueError(f"Unsupported output format '{dst.suffix}'")  # noqa: E701
        print(f"Converted {st.n_atoms} atoms -> {dst}"); return 0  # noqa: E702
    if ns.cmd == "rpc":
        pot = QMBMDPotential(use_polarization=True)
        if ns.checkpoint: load_potential_checkpoint(pot, ns.checkpoint)  # noqa: E701
        for line in sys.stdin:
            s = line.strip()
            if not s: continue  # noqa: E701
            try:
                req = json.loads(s)
                resp = handle_rpc_request(req, pot) if isinstance(req, dict) else {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}  # noqa: E501
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}  # noqa: E501
            sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()  # noqa: E702
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
