"""Buffer continuity, Rust PBC speedup & N>=1000 matrix-free scale probes for ablation."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import qmb_md.implicit_polarization as ip
from qmb_md import fixtures as fx
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.checkpoint_io import load_potential_checkpoint
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.integrators import kinetic_energy_ev, velocity_verlet_step
from qmb_md.rust_bridge import build_pbc_neighbors_csr
from qmb_md.s22_runner import evaluate_s22, parse_psi4_dimer_db
from qmb_md.scalespace_kernels import scale_space_gaussian_quadrature


def _dimer_at(c0: np.ndarray, s0: list[int], d: float, mids: torch.Tensor) -> AtomState:
    c1, s1 = fx.water_monomer((d, 0.0, 0.0))
    return AtomState(
        torch.tensor(np.vstack([c0, c1]), dtype=torch.float64),
        torch.tensor(s0 + s1), mol_ids=mids,
    )


def eval_buffer_comparison(pot: QMBMDPotential) -> dict[str, float]:
    c0, s0 = fx.water_monomer((0.0, 0.0, 0.0))
    c_idx, mids, out = torch.tensor([0, 1, 2]), torch.tensor([0, 0, 0, 1, 1, 1]), {}
    for label, mode in (("adaptive_c2", "c2"), ("linear_c0", "linear"), ("static_step", "step")):
        buf = AdaptiveMLMMBuffer(pot, r_in=3.0, r_out=4.5, switch_mode=mode)
        rc = 3.75 if mode == "step" else 3.0
        fs = [
            float(buf.energy_and_forces(_dimer_at(c0, s0, float(d), mids), c_idx)[1][3, 0].item())
            for d in torch.linspace(rc - 0.08, rc + 0.08, 17, dtype=torch.float64)
        ]
        df = max(abs(a - b) for a, b in zip(fs[:-1], fs[1:], strict=True))
        out[f"{label}_max_dF_eV_A"] = round(df, 6)
        st = _dimer_at(c0, s0, rc + 0.02, mids)
        v = torch.tensor([[0.0, 0.0, 0.0]] * 3 + [[-0.015, 0.0, 0.0]] * 3, dtype=torch.float64)
        ms = st.resolved_masses()

        def _ef(s: AtomState, b: AdaptiveMLMMBuffer = buf) -> tuple[torch.Tensor, torch.Tensor]:
            return b.energy_and_forces(s, c_idx)

        ep, f = _ef(st)
        e0, mdev = float((ep + kinetic_energy_ev(v, ms)).item()), 0.0
        for _ in range(20):
            st, v, f, ep = velocity_verlet_step(st, v, f, 0.1, _ef)
            mdev = max(mdev, abs(float((ep + kinetic_energy_ev(v, ms)).item()) - e0))
        out[f"{label}_nve_drift_eV"] = round(mdev, 7)
    return out


def eval_scale_and_rust(pot: QMBMDPotential) -> tuple[dict[str, float], dict[str, object]]:
    box = fx.make_water_box_64()
    pos, cell = box.positions.numpy(), box.cell.numpy() if box.cell is not None else None
    build_pbc_neighbors_csr(pos, cell, box.pbc, 5.5)
    t0 = time.perf_counter()
    for _ in range(5):
        build_pbc_neighbors_csr(pos, cell, box.pbc, 5.5, force_python=False)
    t_r, t1 = (time.perf_counter() - t0) * 200.0, time.perf_counter()
    build_pbc_neighbors_csr(pos, cell, box.pbc, 5.5, force_python=True)
    t_p = (time.perf_counter() - t1) * 1000.0
    rust_d = {
        "rust_pbc_ms": round(t_r, 3), "python_pbc_ms": round(t_p, 3),
        "speedup_x": round(t_p / max(t_r, 1e-6), 1),
    }
    box_big, tb = fx.make_water_box_n(7), time.perf_counter()
    eb, fb = pot.energy_and_forces(box_big)
    w_q, a_q = scale_space_gaussian_quadrature(0.0, 7.2, 20)
    rs = torch.tensor(np.geomspace(0.85, 30.0, 120), dtype=torch.float64)
    err = ((w_q * torch.exp(-rs[:, None] ** 2 * a_q)).sum(-1) - 1.0 / rs).abs() * rs
    scale_d: dict[str, object] = {
        "n_atoms": box_big.n_atoms, "wall_ms": round((time.perf_counter() - tb) * 1000.0, 1),
        "finite": bool(torch.isfinite(eb) and torch.isfinite(fb).all()),
        "inv_r_max_rel_err": round(float(err.max()), 6),
    }
    return rust_d, scale_d


def eval_s66_leave_one_out(root: Path) -> list[dict[str, object]]:
    """Run S66 leave-one-out ablation when data/s66/S66.py and checkpoint exist."""
    s66_p, ckpt_p = root / "data/s66/S66.py", root / "checkpoints/organic_reliability_v1.pt"
    if not (s66_p.exists() and ckpt_p.exists()):
        return []
    entries, orig_th, out = parse_psi4_dimer_db(s66_p), ip.apply_pi_gated_thole, []

    def _run(label: str, mode: str, val: float = 0.0) -> dict[str, object]:
        pot = QMBMDPotential(use_polarization=True)
        load_potential_checkpoint(pot, ckpt_p)
        if mode == "no_pi_thole":
            ip.apply_pi_gated_thole = lambda sp, tp, u, v, ut, fe, ft, un: (fe, ft)
        elif mode:
            for n, p in pot.named_parameters():
                if mode in n:
                    p.data.fill_(val)
        try:
            rep = evaluate_s22(entries, pot, zero_shot=False)
        finally:
            ip.apply_pi_gated_thole = orig_th
        return {
            "config": label, "mae_kcal": round(rep.mae_kcal, 3),
            "rmse_kcal": round(rep.rmse_kcal, 3), "pearson_r": round(rep.pearson_r, 4),
            "h_bonded_mae": round(rep.subset_mae_kcal["H-bonded"], 3),
            "dispersion_mae": round(rep.subset_mae_kcal["Dispersion"], 3),
            "mixed_mae": round(rep.subset_mae_kcal["Mixed"], 3),
        }

    for lbl, m, v in (
        ("full_v010", "", 0.0), ("wo_pi_gated_thole", "no_pi_thole", 0.0),
        ("wo_pi_sqe_scale", "pi_sqe_scale", 1.0), ("wo_c6_org_scale", "c6_org_scale", 1.0),
        ("wo_c_quad_pi", "c_quad_pi", 0.0), ("wo_het_pen", "c_het_pen_raw", -50.0),
    ):
        out.append(_run(lbl, m, v))
    return out
