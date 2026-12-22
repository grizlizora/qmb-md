"""Multi-guest SAMPL-style 18-crown-6 binding suite: NH4+, CH3NH3+, CH3OH (Stage 4, W4-2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from qmb_md import host_guest_fixtures as hg
from qmb_md.binding_cycle import BindingCycleReport, estimate_host_guest_dg_bind
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.pbc_solvation import solvate_leg_pbc

SAMPL_18C6_EXP_KCAL: dict[str, float] = {"NH4+": -1.7, "CH3NH3+": -1.5, "CH3OH": 0.2}
SAMPL_GUEST_ORDER: tuple[str, ...] = ("NH4+", "CH3NH3+", "CH3OH")
_LEG_CACHE: dict[tuple[str, int, int, float | None], tuple[AtomState, torch.Tensor, torch.Tensor, AtomState, torch.Tensor]] = {}  # noqa: E501


@dataclass(frozen=True)
class SAMPLGuestResult:
    guest_name: str; formal_charge: float; exp_dg_kcal: float  # noqa: E702
    report: BindingCycleReport


@dataclass(frozen=True)
class SAMPLSuiteReport:
    results: tuple[SAMPLGuestResult, ...]
    rmse_kcal: float; mae_kcal: float; cation_mean_dg_kcal: float  # noqa: E702
    neutral_dg_kcal: float; cation_beats_neutral: bool  # noqa: E702
    min_overlap: float; max_hysteresis_kcal: float; zero_posthoc_offset: bool = True  # noqa: E702


def build_ammonium(center: tuple[float, float, float] = (0.0, 0.0, 0.55)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # noqa: E501
    """Build exact tetrahedral NH4+ (5 atoms: N, 3 H downward, 1 H upward, 4 bonds, +1e)."""
    n_p = np.array(center, dtype=np.float64)
    ca, sa = math.cos(math.radians(19.47)), math.sin(math.radians(19.47))
    coords = [n_p] + [n_p + 1.01 * np.array([ca * math.cos(k * 2.0 * math.pi / 3.0), ca * math.sin(k * 2.0 * math.pi / 3.0), -sa]) for k in range(3)] + [n_p + np.array([0.0, 0.0, 1.01])]  # noqa: E501
    return torch.tensor(np.vstack(coords), dtype=torch.float64), torch.tensor([7, 1, 1, 1, 1], dtype=torch.int64), torch.tensor([(0, 1), (0, 2), (0, 3), (0, 4)], dtype=torch.int64)  # noqa: E501


def build_methanol_guest(center: tuple[float, float, float] = (0.0, 0.0, 0.55)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # noqa: E501
    """Build neutral CH3OH (6 atoms: O, C, H(O), 3 H(C), 5 bonds, 0e) oriented for 18c6."""
    o_p = np.array(center, dtype=np.float64)
    c_p = o_p + np.array([0.0, 0.0, 1.43], dtype=np.float64)
    h_o = o_p + 0.96 * np.array([math.sin(math.radians(108.5)), 0.0, math.cos(math.radians(108.5))])
    ca, sa = math.cos(math.radians(19.47)), math.sin(math.radians(19.47))
    coords = [o_p, c_p, h_o] + [
        c_p + 1.09 * np.array([ca * math.cos((k + 0.5) * 2.0 * math.pi / 3.0),
                               ca * math.sin((k + 0.5) * 2.0 * math.pi / 3.0), sa]) for k in range(3)  # noqa: E501
    ]
    sp = torch.tensor([8, 6, 1, 1, 1, 1], dtype=torch.int64)
    bnds = torch.tensor([(0, 1), (0, 2), (1, 3), (1, 4), (1, 5)], dtype=torch.int64)
    return torch.tensor(np.vstack(coords), dtype=torch.float64), sp, bnds


def _build_guest(name: str, center: tuple[float, float, float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:  # noqa: E501
    if name == "NH4+": return (*build_ammonium(center), 1.0)  # noqa: E701
    if name == "CH3NH3+": return (*hg.build_methylammonium(center), 1.0)  # noqa: E701
    if name == "CH3OH": return (*build_methanol_guest(center), 0.0)  # noqa: E701
    raise ValueError(f"Unknown SAMPL guest '{name}'; expected one of {SAMPL_GUEST_ORDER}")


def _assemble_leg(
    p_s: torch.Tensor, s_s: torch.Tensor, b_s: torch.Tensor, mols_s: list[int],
    guest_slice: slice, q_net: float, n_waters: int, r_start: float, seed: int,
) -> AtomState:
    wc, ws, wb = hg._place_solvation_waters(p_s.numpy(), s_s.numpy(), n_waters, r_start, seed)
    pos = torch.cat([p_s, torch.tensor(np.vstack(wc), dtype=torch.float64)]) if wc else p_s
    sp = torch.cat([s_s, torch.tensor(ws, dtype=torch.int64)]) if ws else s_s
    bonds = torch.cat([b_s, torch.tensor(wb, dtype=torch.int64)]) if wb else b_s
    m0 = max(mols_s) + 1
    mols = mols_s + [m for m in range(m0, m0 + n_waters) for _ in range(3)]
    q0 = torch.zeros(pos.shape[0], dtype=torch.float64)
    g_n = len(range(*guest_slice.indices(pos.shape[0])))
    if abs(q_net) > 0.0: q0[guest_slice] = float(q_net) / float(g_n)  # noqa: E701
    return AtomState(pos, sp, charges=q0, total_charge=float(q_net), mol_ids=torch.tensor(mols), bonds=bonds)  # noqa: E501


def make_18c6_guest_legs(
    guest_name: str, *, n_waters: int = 12, seed: int = 2026, pbc_box_len: float | None = None,
) -> tuple[AtomState, torch.Tensor, torch.Tensor, AtomState, torch.Tensor]:
    """Build clash-free 18c6+guest complex & solvent legs (droplet or 3D-PBC box)."""
    key = (guest_name, int(n_waters), int(seed), pbc_box_len)
    if key in _LEG_CACHE:
        c0, gc, hc, s0, gs = _LEG_CACHE[key]
        return c0.with_positions(c0.positions.clone()), gc, hc, s0.with_positions(s0.positions.clone()), gs  # noqa: E501
    p_h, s_h, b_h = hg.build_18_crown_6()
    p_gc, s_gc, b_gc, q_net = _build_guest(guest_name, (0.0, 0.0, 0.55))
    p_gs, s_gs, b_gs, _ = _build_guest(guest_name, (0.0, 0.0, 0.0))
    n_h, n_g = p_h.shape[0], p_gc.shape[0]
    pc, sc, bc = torch.cat([p_h, p_gc]), torch.cat([s_h, s_gc]), torch.cat([b_h, b_gc + n_h])
    mc, ms = [0] * n_h + [1] * n_g, [0] * n_g
    if pbc_box_len is not None:
        st_c = solvate_leg_pbc(pc, sc, bc, mc, slice(n_h, n_h + n_g), q_net, pbc_box_len, seed)
        st_s = solvate_leg_pbc(p_gs, s_gs, b_gs, ms, slice(0, n_g), q_net, pbc_box_len, seed + 17)
    else:
        st_c = _assemble_leg(pc, sc, bc, mc, slice(n_h, n_h + n_g), q_net, n_waters, 4.9, seed)
        st_s = _assemble_leg(p_gs, s_gs, b_gs, ms, slice(0, n_g), q_net, n_waters, 3.3, seed)
    res = (st_c, torch.arange(n_h, n_h + n_g, dtype=torch.int64), torch.arange(n_h, dtype=torch.int64), st_s, torch.arange(n_g, dtype=torch.int64))  # noqa: E501
    if len(_LEG_CACHE) < 32: _LEG_CACHE[key] = res  # noqa: E701
    return st_c.with_positions(st_c.positions.clone()), res[1], res[2], st_s.with_positions(st_s.positions.clone()), res[4]  # noqa: E501


def evaluate_sampl_18c6_suite(
    pot: QMBMDPotential, *, n_waters: int = 12, n_windows: int = 5, steps_per_win: int = 2,
    include_nqe: bool = False, nqe_steps: int = 4, seed: int = 2026,
    pbc_box_len: float | None = None, use_holographic_rf: bool = False,
) -> SAMPLSuiteReport:
    """Run exact 4D BAR binding cycle across NH4+, CH3NH3+ & CH3OH in explicit water (K15/K16)."""
    prev_rf = pot.holographic_rf
    if use_holographic_rf and pbc_box_len is None: pot.holographic_rf = HolographicReactionField(eps_ext=78.4, r_pad=1.4)  # noqa: E501,E701
    res_l: list[SAMPLGuestResult] = []
    try:
        for idx, name in enumerate(SAMPL_GUEST_ORDER):
            gs = int(seed) + 1000 * idx
            st_c, g_c, h_c, st_s, g_s = make_18c6_guest_legs(name, n_waters=n_waters, seed=gs, pbc_box_len=pbc_box_len)  # noqa: E501
            rep = estimate_host_guest_dg_bind(
                pot, st_c, g_c, h_c, st_s, g_s, n_windows=n_windows, steps_per_win=steps_per_win,
                include_nqe=include_nqe, nqe_steps=nqe_steps, seed=gs,
            )
            res_l.append(SAMPLGuestResult(name, st_c.total_charge, SAMPL_18C6_EXP_KCAL[name], rep))
    finally: pot.holographic_rf = prev_rf  # noqa: E701
    preds = [r.report.dg_bind_nqe_kcal if include_nqe else r.report.dg_bind_kcal for r in res_l]
    errs = [p - r.exp_dg_kcal for p, r in zip(preds, res_l, strict=True)]
    rmse, mae = math.sqrt(sum(e * e for e in errs) / float(len(errs))), sum(abs(e) for e in errs) / float(len(errs))  # noqa: E501
    cats = [p for p, r in zip(preds, res_l, strict=True) if r.formal_charge > 0.0]
    neus = [p for p, r in zip(preds, res_l, strict=True) if abs(r.formal_charge) < 1e-12]
    cm, nm = sum(cats) / float(len(cats)), sum(neus) / float(len(neus))
    ov = min(min(r.report.min_overlap_complex, r.report.min_overlap_solvent) for r in res_l)
    hy = max(max(r.report.hysteresis_complex_kcal, r.report.hysteresis_solvent_kcal) for r in res_l)
    return SAMPLSuiteReport(tuple(res_l), rmse, mae, cm, nm, cm < nm, ov, hy, all(r.report.zero_posthoc_offset for r in res_l))  # noqa: E501
