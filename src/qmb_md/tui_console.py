"""QARZITE-style cross-platform interactive TUI & progress renderer (EN/UK, W7-4)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from qmb_md.api import ProgressSnapshot, predict_binding_dg, predict_energy, run_md
from qmb_md.energy_head import QMBMDPotential
from qmb_md.industry_benchmarks import run_industry_suite
from qmb_md.io_formats import load_structure, write_extxyz_frame, write_pdb

_MSG: dict[str, dict[str, str]] = {
    "en": {
        "title": "=== QMB-MD Interactive Console (FP64 / Rust) ===",
        "menu": (
            "[1] Energy & Forces\n[2] Molecular Dynamics (NVE/NPT)\n"
            "[3] Drug Binding dG\n[4] Industry Benchmarks (SAMPL/BindingDB/CASP)\n"
            "[5] Convert Structure (PDB/SDF/XYZ/EXTXYZ)\n[0] Exit"
        ),
        "choose": "Select option [0-5]: ", "path": "Structure path (or 'b' back): ",
        "host": "Host structure path (or 'b' back): ", "guest": "Guest path (or 'b' back): ",
        "out": "Output path (or 'b' back): ", "ens": "Ensemble [nve/npt] (default nve): ",
        "steps": "Steps (default 10): ", "mode": "Mode [holographic/droplet/pbc] (default holographic): ",  # noqa: E501
        "err": "Error: ", "retry": "Try again or enter 'b' to return to menu.",
        "bye": "Goodbye.", "invalid": "Invalid choice. Please select 0-5.",
    },
    "uk": {
        "title": "=== Інтерактивна консоль QMB-MD (FP64 / Rust) ===",
        "menu": (
            "[1] Енергія та сили\n[2] Молекулярна динаміка (NVE/NPT)\n"
            "[3] Вільна енергія зв'язування dG\n"
            "[4] Індустріальні бенчмарки (SAMPL/BindingDB/CASP)\n"
            "[5] Конвертація структур (PDB/SDF/XYZ/EXTXYZ)\n[0] Вихід"
        ),
        "choose": "Оберіть пункт [0-5]: ", "path": "Шлях до структури (або 'b' назад): ",
        "host": "Шлях до рецептора/хоста (або 'b' назад): ", "guest": "Шлях до ліганда (або 'b' назад): ",  # noqa: E501
        "out": "Шлях збереження (або 'b' назад): ", "ens": "Ансамбль [nve/npt] (типово nve): ",
        "steps": "Кількість кроків (типово 10): ", "mode": "Режим [holographic/droplet/pbc] (типово holographic): ",  # noqa: E501
        "err": "Помилка: ", "retry": "Спробуйте ще раз або введіть 'b' для повернення.",
        "bye": "Завершення роботи.", "invalid": "Невірний вибір. Введіть 0-5.",
    },
}


def render_progress(snap: ProgressSnapshot, stream: TextIO = sys.stderr) -> None:
    """Render live TTY progress bar or clean newline progress on non-TTY/CI pipes."""
    pct = max(0.0, min(100.0, float(snap.percent)))
    filled = int(round(pct / 100.0 * 16))
    bar = "#" * filled + "-" * (16 - filled)
    eta_s = f" | ETA {snap.eta_s:.1f}s" if snap.eta_s is not None else ""
    line = f"[{bar}] {pct:5.1f}% | {snap.stage} | {snap.detail}{eta_s}"
    is_tty = bool(getattr(stream, "isatty", lambda: False)())
    stream.write(("\r" + line + ("\n" if pct >= 100.0 else "")) if is_tty else (line + "\n"))
    stream.flush()


def _ask(prompt: str, inp: Callable[[str], str], default: str = "") -> str | None:
    val = inp(prompt).strip()
    if val.lower() == "b": return None  # noqa: E701
    return val if val else default


def _convert_file(src: str | Path, dst: str | Path) -> str:
    st = load_structure(src); out = Path(dst); suf = out.suffix.lower()  # noqa: E702
    if suf == ".pdb": write_pdb(out, st)  # noqa: E701
    elif suf in (".xyz", ".extxyz"): write_extxyz_frame(out, st)  # noqa: E701
    else: raise ValueError(f"Unsupported output format '{suf}' (use .pdb/.xyz/.extxyz)")  # noqa: E701
    return f"Wrote {st.n_atoms} atoms -> {out}"


def run_interactive_tui(
    *, lang: str = "en", input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """QARZITE-style non-crashing interactive menu with single-back 'b' & EN/UK support."""
    tr = _MSG["uk"] if lang.lower().startswith("uk") else _MSG["en"]
    def _prog(s: ProgressSnapshot) -> None:
        output_fn(f"  [{s.percent:5.1f}%] {s.stage}: {s.detail}")

    output_fn(tr["title"])
    while True:
        output_fn(tr["menu"])
        try:
            choice = input_fn(tr["choose"]).strip().lower()
        except EOFError:
            output_fn(tr["bye"]); return 0  # noqa: E702
        if choice in ("0", "q", "exit"):
            output_fn(tr["bye"]); return 0  # noqa: E702
        if choice not in ("1", "2", "3", "4", "5"):
            output_fn(tr["invalid"]); continue  # noqa: E702
        while True:
            try:
                if choice == "1":
                    p = _ask(tr["path"], input_fn)
                    if p is None: break  # noqa: E701
                    r = predict_energy(p)
                    output_fn(f"N={r.n_atoms} | E={r.energy_ev:.6f} eV ({r.energy_kcal:.3f} kcal/mol) | max|F|={r.max_force_ev_ang:.4f} eV/A | mu={r.dipole_debye:.3f} D")  # noqa: E501
                elif choice == "2":
                    p = _ask(tr["path"], input_fn)
                    if p is None: break  # noqa: E701
                    ens = _ask(tr["ens"], input_fn, "nve")
                    if ens is None: break  # noqa: E701
                    st_n = _ask(tr["steps"], input_fn, "10")
                    if st_n is None: break  # noqa: E701
                    md_r = run_md(p, ensemble=ens, steps=int(st_n), progress_cb=_prog)
                    output_fn(f"MD({md_r.ensemble}) {md_r.steps} steps | <T>={md_r.mean_temp_k:.1f} K | E_final={md_r.final_energy_ev:.5f} eV")  # noqa: E501
                elif choice == "3":
                    hp = _ask(tr["host"], input_fn)
                    if hp is None: break  # noqa: E701
                    gp = _ask(tr["guest"], input_fn)
                    if gp is None: break  # noqa: E701
                    md_m = _ask(tr["mode"], input_fn, "holographic")
                    if md_m is None: break  # noqa: E701
                    br = predict_binding_dg(hp, gp, mode=md_m, n_waters=4, n_windows=2, steps_per_win=1, progress_cb=_prog)  # noqa: E501
                    output_fn(f"dG_bind={br['dg_bind_kcal']} kcal/mol (mode={br['mode']}, overlap={br['min_overlap']})")  # noqa: E501
                elif choice == "4":
                    rep = run_industry_suite(QMBMDPotential(use_polarization=True), n_waters=6, n_windows=3, steps_per_win=2, use_holographic_rf=True)  # noqa: E501
                    output_fn(f"SAMPL RMSE={rep.sampl.rmse_kcal:.3f} kcal/mol | Zn dE={rep.bindingdb.zn_sulfonamide_de_kcal:.2f} | CASP rank={rep.casp.native_rank}")  # noqa: E501
                elif choice == "5":
                    p = _ask(tr["path"], input_fn)
                    if p is None: break  # noqa: E701
                    dst = _ask(tr["out"], input_fn)
                    if dst is None: break  # noqa: E701
                    output_fn(_convert_file(p, dst))
                break
            except EOFError:
                output_fn(tr["bye"]); return 0  # noqa: E702
            except Exception as exc:
                output_fn(f"{tr['err']}{exc}")
                if choice == "4": break  # noqa: E701
                output_fn(tr["retry"])
