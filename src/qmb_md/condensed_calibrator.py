"""Condensed-phase liquid-water equilibration & joint gas+liquid calibrator (Stage 3, W3-1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md import fixtures as fx
from qmb_md.barostat import EV_ANG3_TO_BAR
from qmb_md.calibrator import _adam_step, calibration_loss
from qmb_md.contracts import KB_EV_PER_K, KCAL_PER_EV, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential

_RELAXED_CACHE: dict[tuple[int, int, int], AtomState] = {}


@dataclass(frozen=True)
class CondensedCalibrationReport:
    initial_loss: float; final_loss: float; initial_dh_vap_kcal: float  # noqa: E702
    final_dh_vap_kcal: float; final_pressure_bar: float; dimer_de_kcal: float  # noqa: E702
    trimer_e3b_kcal: float; hexamer_order_ok: bool; steps: int  # noqa: E702


def make_relaxed_water_box(n_side: int = 4, sd_steps: int = 20, seed: int = 2026) -> AtomState:
    """Build amorphous liquid-water box via molecular rotations, jitter & clipped SD relaxation."""
    key = (int(n_side), int(sd_steps), int(seed))
    if key in _RELAXED_CACHE:
        c_st = _RELAXED_CACHE[key]
        return c_st.with_cell(c_st.positions.clone(), c_st.cell.clone() if c_st.cell is not None else None)  # noqa: E501
    seed_everything(seed)
    box = fx.make_water_box_n(n_side)
    n_mol, pos = box.n_atoms // 3, box.positions.clone()
    gen = torch.Generator().manual_seed(seed)
    for m in range(n_mol):
        s, e = 3 * m, 3 * m + 3
        q_rot, _ = torch.linalg.qr(torch.randn((3, 3), generator=gen, dtype=torch.float64))
        if float(torch.linalg.det(q_rot).item()) < 0.0: q_rot[:, 0] *= -1.0  # noqa: E701
        o_pos = pos[s : s + 1].clone()
        jit = (torch.rand((1, 3), generator=gen, dtype=torch.float64) * 2.0 - 1.0) * 0.12
        pos[s:e] = (pos[s:e] - o_pos) @ q_rot.T + o_pos + jit
    cur = box.with_positions(pos)
    if sd_steps > 0:
        pot = QMBMDPotential(use_polarization=True)
        for _ in range(int(sd_steps)):
            _, f = pot.energy_and_forces(cur)
            step = 0.04 * f
            step = step * (0.02 / step.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
            cur = cur.with_positions(cur.positions + step)
    _RELAXED_CACHE[key] = cur
    return cur.with_cell(cur.positions.clone(), cur.cell.clone() if cur.cell is not None else None)


def _scale_box(st: AtomState, scale: float) -> AtomState:
    assert st.cell is not None
    return AtomState(
        st.positions * scale, st.species, charges=st.charges, cell=st.cell * scale, pbc=st.pbc,
        total_charge=st.total_charge, masses=st.masses, mol_ids=st.mol_ids, bonds=st.bonds,
    )


def condensed_calibration_loss(
    pot: QMBMDPotential, liq_box: AtomState, *,
    target_dh_vap_kcal: float = 10.52, temperature_k: float = 300.0,
    eval_force_only: bool = False,
) -> tuple[torch.Tensor, float, float, float, float, bool]:
    """Joint gas-cluster + condensed-phase dH_vap & differentiable isotropic-strain pressure."""
    em_box: list[torch.Tensor] = []; hx_box: list[bool] = []  # noqa: E702
    loss_gas, e_dim, e_3b, _, _ = calibration_loss(
        pot, eval_force_only=eval_force_only, _em_out=em_box, _hex_out=hx_box
    )
    e_gas, h_ok, eps = em_box[0], hx_box[0], 1e-4
    assert liq_box.cell is not None
    e_p = pot.energy(_scale_box(liq_box, 1.0 + eps))
    e_m = pot.energy(_scale_box(liq_box, 1.0 - eps))
    e_liq = 0.5 * (e_p + e_m)
    n_mol = max(1, liq_box.n_atoms // 3)
    dh_vap = (e_gas - e_liq / float(n_mol) + KB_EV_PER_K * float(temperature_k)) * KCAL_PER_EV
    vol = float(torch.abs(torch.linalg.det(liq_box.cell.detach())).clamp_min(1e-9).item())
    dv = (((1.0 + eps) ** 3) - ((1.0 - eps) ** 3)) * vol
    p_diff = (float(liq_box.n_atoms) * KB_EV_PER_K * float(temperature_k) / vol - (e_p - e_m) / dv) * EV_ANG3_TO_BAR  # noqa: E501
    tot = loss_gas + 0.35 * (dh_vap - float(target_dh_vap_kcal)).pow(2) + 0.15 * (p_diff / 1e4).pow(2)  # noqa: E501
    return tot, float(dh_vap.detach()), float(p_diff.detach()), e_dim, e_3b, h_ok


def calibrate_condensed_phase(
    pot: QMBMDPotential, liq_box: AtomState | None = None, *,
    steps: int = 8, lr: float = 3e-4, seed: int = 2026,
    target_dh_vap_kcal: float = 10.52, temperature_k: float = 300.0,
) -> CondensedCalibrationReport:
    """Guarded FP64 Adam joint gas+condensed calibration (zero post-hoc offsets, Gate 2 guard)."""
    seed_everything(seed)
    box = make_relaxed_water_box(4, sd_steps=16, seed=seed) if liq_box is None else liq_box
    sr = pot.short_range
    params = [
        sr.w_coop3, sr.w_quad, sr.w_biv, sr.w_chir, sr.rho0_raw, sr.c_atm_raw, sr.c_dip_cov,
        sr.c_dip_ind, sr.c_quad_cov, sr.c_quad_ind, sr.pairs.hb_depth_raw, sr.pairs.hb_width_raw,
        sr.pairs.hb_r0, sr.pairs.hb_rho_gate, sr.pairs.pauli_log_a, sr.pairs.pauli_b_raw,
    ]
    cur_lr, init_l, best_l, init_dh = float(lr), float("inf"), float("inf"), 0.0
    best_p = [p.detach().clone() for p in params]
    mb, vb = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
    for step in range(max(1, int(steps))):
        for p in params: p.grad = None  # noqa: E701
        loss, dh_v, _, _, _, h_ok = condensed_calibration_loss(
            pot, box, target_dh_vap_kcal=target_dh_vap_kcal, temperature_k=temperature_k,
        )
        cur_l = float(loss.item())
        if step == 0:
            init_l, best_l, init_dh = cur_l, cur_l, dh_v
        elif cur_l > best_l or not h_ok:
            with torch.no_grad():
                for p, bp, m, v in zip(params, best_p, mb, vb, strict=True): p.copy_(bp); m.zero_(); v.zero_()  # noqa: E501,E701,E702
            cur_lr *= 0.25
            loss, _, _, _, _, _ = condensed_calibration_loss(
                pot, box, target_dh_vap_kcal=target_dh_vap_kcal, temperature_k=temperature_k,
            )
        else:
            best_l, best_p = cur_l, [p.detach().clone() for p in params]
        loss.backward()  # type: ignore[no-untyped-call]
        _adam_step(params, mb, vb, step, cur_lr)
    with torch.no_grad():
        ft, dh_f, p_f, dim_f, tri_f, h_ok = condensed_calibration_loss(
            pot, box, target_dh_vap_kcal=target_dh_vap_kcal, temperature_k=temperature_k, eval_force_only=True,  # noqa: E501
        )
        if float(ft.item()) > best_l or not h_ok:
            for p, bp in zip(params, best_p, strict=True): p.copy_(bp)  # noqa: E701
            ft, dh_f, p_f, dim_f, tri_f, h_ok = condensed_calibration_loss(
                pot, box, target_dh_vap_kcal=target_dh_vap_kcal, temperature_k=temperature_k, eval_force_only=True,  # noqa: E501
            )
    if not math.isfinite(float(ft.item())): raise FloatingPointError("Non-finite condensed loss")  # noqa: E701
    return CondensedCalibrationReport(init_l, float(ft.item()), init_dh, dh_f, p_f, dim_f, tri_f, h_ok, int(steps))  # noqa: E501
