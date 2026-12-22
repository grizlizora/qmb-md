"""Standalone <5s Decoupled Ablation + N=1029 Scaling Suite (GS-4, GS-5, K8, K15, K16)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from ablation_helpers import (
    eval_buffer_comparison,
    eval_s66_leave_one_out,
    eval_scale_and_rust,
)

from qmb_md import fixtures as fx
from qmb_md.contracts import KCAL_PER_EV, AtomState, resolve_device, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.rust_bridge import rust_backend_available

REF_DIMER_DE, REF_TRIMER_3B = -4.98, -2.40


def _git_sha() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def _eval_config(name: str, pot: QMBMDPotential) -> dict[str, object]:
    c_m, s_m = fx.water_monomer()
    z3 = torch.zeros(3, dtype=torch.int64)
    e_m = float(pot.energy(AtomState(torch.tensor(c_m), torch.tensor(s_m), mol_ids=z3)).item())
    bd_d = pot.evaluate(fx.make_water_dimer(2.91))
    e_dim = (float(bd_d.e_tot.item()) - 2.0 * e_m) * KCAL_PER_EV
    tri, m2 = fx.make_water_trimer(2.85), torch.tensor([0, 0, 0, 1, 1, 1])
    e123, ep = float(pot.energy(tri).item()), 0.0
    for a, b in ((0, 1), (1, 2), (0, 2)):
        idx = torch.tensor([3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2])
        ep += float(pot.energy(AtomState(tri.positions[idx], tri.species[idx], mol_ids=m2)).item())
    e_3b, hexes = (e123 - ep + 3.0 * e_m) * KCAL_PER_EV, fx.make_water_hexamers()
    h_e = {
        k: round((float(pot.energy(s).item()) - 6.0 * e_m) * KCAL_PER_EV, 2)
        for k, s in hexes.items()
    }
    pot.energy_and_forces(hexes["Prism"])
    t0 = time.perf_counter()
    for _ in range(5):
        pot.energy_and_forces(hexes["Prism"])
    return {
        "config": name, "dimer_De_kcal": round(e_dim, 3), "trimer_E3B_kcal": round(e_3b, 3),
        "dimer_err_kcal": round(abs(e_dim - REF_DIMER_DE), 3),
        "trimer_3B_err_kcal": round(abs(e_3b - REF_TRIMER_3B), 3),
        "dimer_e_coop_kcal": round(float(bd_d.e_coop.item()) * KCAL_PER_EV, 9),
        "hexamer_kcal": h_e,
        "hexamer_order_ok": h_e["Prism"] < h_e["Cage"] < h_e["Book"] < h_e["Ring"],
        "force_ms_18atoms": round((time.perf_counter() - t0) * 200.0, 3),
    }


def run_ablation() -> dict[str, object]:
    t_s = time.perf_counter()
    seed_everything(2026)
    cfgs = [
        ("a_cl3_only", False, False, False, False),
        ("b_plus_m13_quad_chir", True, False, False, False),
        ("c1_plus_scalespace_lr", True, True, False, False),
        ("c2_plus_implicit_pol", True, True, True, False),
        ("c3_plus_dispersion_full", True, True, True, True),
    ]
    pots = [
        (n, QMBMDPotential(
            use_m13_quadrupole=q, use_longrange=lr, use_polarization=pl, use_dispersion=dp,
        ))
        for n, q, lr, pl, dp in cfgs
    ]
    rows = [_eval_config(n, p) for n, p in pots]
    buf, (rust_t, scale_t) = eval_buffer_comparison(pots[-1][1]), eval_scale_and_rust(pots[-1][1])
    s66_loo = eval_s66_leave_one_out(Path(__file__).resolve().parents[1])
    full, base = rows[-1], rows[0]
    de, te = float(full["dimer_err_kcal"]), float(full["trimer_3B_err_kcal"])  # type: ignore[arg-type]
    prism = float(full["hexamer_kcal"]["Prism"])  # type: ignore[index]
    c2_df, c2_dr = buf["adaptive_c2_max_dF_eV_A"], buf["adaptive_c2_nve_drift_eV"]
    cal_ok = de < 0.35 and te < 0.35 and -48.5 <= prism <= -43.5 and bool(full["hexamer_order_ok"])
    k16 = {
        "dimer_improved_vs_cl3": de < float(base["dimer_err_kcal"]),  # type: ignore[arg-type]
        "zero_dimer_e_coop": abs(float(full["dimer_e_coop_kcal"])) < 1e-12,  # type: ignore[arg-type]
        "inv_r_accurate": float(scale_t["inv_r_max_rel_err"]) < 1e-3,  # type: ignore[arg-type]
        "n1000_matrix_free_ok": bool(scale_t["finite"]) and int(scale_t["n_atoms"]) >= 1000,  # type: ignore[call-overload]
        "full_calibrated_pass": cal_ok,
        "c2_buffer_beats_linear_and_step": (
            c2_df < min(buf["linear_c0_max_dF_eV_A"], buf["static_step_max_dF_eV_A"])
            and c2_dr < min(buf["linear_c0_nve_drift_eV"], buf["static_step_nve_drift_eV"])
        ),
        "rust_pbc_faster_than_python": rust_t["speedup_x"] > 5.0,
    }
    return {
        "seed": 2026, "git_sha": _git_sha(), "device": str(resolve_device("auto")),
        "rust_core_active": rust_backend_available(),
        "total_wall_s": round(time.perf_counter() - t_s, 3), "ablation": rows,
        "buffer_comparison": buf, "rust_vs_python_pbc": rust_t, "scale_n1000": scale_t,
        "s66_leave_one_out": s66_loo,
        "k16_honest_verdict": k16,
    }


if __name__ == "__main__":
    rep = run_ablation()
    txt = json.dumps(rep, indent=2)
    print(txt)
    Path(__file__).with_name("ablation_last_run.json").write_text(txt + "\n", encoding="utf-8")
    sys.exit(0 if all(rep["k16_honest_verdict"].values()) else 1)  # type: ignore[union-attr]
