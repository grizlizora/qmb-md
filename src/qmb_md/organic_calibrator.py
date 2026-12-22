"""Reliability-weighted water-orthogonal organic calibrator (A24+BBI+HSG)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_dimer
from qmb_md.periodic_table import SYMBOL_TO_Z
from qmb_md.s22_parser import S22Entry

PSI4_A24_RAW_URL = "https://raw.githubusercontent.com/psi4/psi4/master/psi4/share/psi4/databases/A24.py"
PSI4_BBI_RAW_URL = "https://raw.githubusercontent.com/psi4/psi4/master/psi4/share/psi4/databases/BBI.py"
PSI4_HSG_RAW_URL = "https://raw.githubusercontent.com/psi4/psi4/master/psi4/share/psi4/databases/HSG.py"

# Water Pauli pairs (H-H: 0,0; H-O: 0,3/3,0; O-O: 3,3) strictly frozen (0.0 gradient).
WATER_PAULI_MASK: torch.Tensor = torch.tensor(
    [[0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]],
    dtype=torch.float64,
)
_A24_OVERLAP_KEYS = frozenset({"A24-2", "A24-5", "A24-12", "A24-14", "A24-19", "A24-22", "A24-23", "A24-24"})  # noqa: E501
_ORG_PAULI_PAIRS: tuple[tuple[str, int, int], ...] = (("pauli_HC", 0, 1), ("pauli_HN", 0, 2), ("pauli_CC", 1, 1), ("pauli_CN", 1, 2), ("pauli_CO", 1, 3), ("pauli_NN", 2, 2), ("pauli_NO", 2, 3))  # noqa: E501


@dataclass(frozen=True)
class WeightedDimer:
    entry: S22Entry; weight: float; source: str  # noqa: E702


@dataclass(frozen=True)
class OrganicCalibrationReport:
    steps: int; n_dimers: int; init_loss: float; final_loss: float  # noqa: E702
    water_anchor_drift_kcal: float; zero_posthoc_offset: bool; params: dict[str, object]  # noqa: E702,E501


def filter_a24_no_overlap(entries: list[S22Entry]) -> list[S22Entry]:
    """Drop water/ammonia/methane/ethene dimers present in S22/S66 for 0% blind overlap."""
    return [e for e in entries if e.key not in _A24_OVERLAP_KEYS]


def select_diverse_entries(entries: list[S22Entry], max_count: int = 30) -> list[S22Entry]:
    """Deterministically pick evenly spaced dimers across reference binding energy range."""
    if len(entries) <= max_count: return list(entries)  # noqa: E701
    ordered = sorted(entries, key=lambda e: (e.ref_kcal, e.key))
    n = len(ordered)
    return [ordered[(i * (n - 1)) // max(1, max_count - 1)] for i in range(max_count)]


def _dimer_states(e: S22Entry) -> tuple[AtomState, AtomState, AtomState]:
    pos = torch.tensor(e.coords_ang, dtype=torch.float64)
    sp = torch.tensor([SYMBOL_TO_Z[s.upper()] for s in e.symbols], dtype=torch.int64)
    s, n = e.split_idx, len(e.symbols)
    if e.charge_a == 0 and e.charge_b == 0:
        return AtomState(pos, sp), AtomState(pos[:s], sp[:s]), AtomState(pos[s:], sp[s:])
    qa = torch.full((s,), float(e.charge_a) / float(s), dtype=torch.float64)
    qb = torch.full((n - s,), float(e.charge_b) / float(n - s), dtype=torch.float64)
    st_ab = AtomState(pos, sp, charges=torch.cat([qa, qb]), total_charge=float(e.charge_a + e.charge_b))  # noqa: E501
    return st_ab, AtomState(pos[:s], sp[:s], charges=qa, total_charge=float(e.charge_a)), AtomState(pos[s:], sp[s:], charges=qb, total_charge=float(e.charge_b))  # noqa: E501


def dimer_interaction_kcal(pot: QMBMDPotential, e: S22Entry) -> torch.Tensor:
    """Differentiable FP64 vacuum dimer interaction energy (kcal/mol, zero post-hoc offset)."""
    ab, a, b = _dimer_states(e)
    return (pot.energy(ab, allow_holographic=False) - pot.energy(a, allow_holographic=False) - pot.energy(b, allow_holographic=False)) * KCAL_PER_EV  # noqa: E501


def organic_trainable_params(pot: QMBMDPotential) -> list[nn.Parameter]:
    """Return the 12 parameter tensors encoding the 18 water-orthogonal organic DOF."""
    pr, sr, lr_m = pot.short_range.pairs, pot.short_range, pot.long_range
    return [
        pr.pauli_log_a, pr.hb_org_scale, pr.hb_n_scale, sr.c_dip_org_scale, sr.c_quad_org_scale,
        pot.polarization.pi_sqe_scale, sr.alpha_org_contract, sr.chi_m13_org, sr.c_quad_pi,
        lr_m.c6_org_scale, pr.c_het_pen_raw, pr.b_het_pen_raw,
    ]


def _water_dimer_kcal(pot: QMBMDPotential) -> float:
    w2 = make_water_dimer(2.91)
    with torch.no_grad():
        e2 = float(pot.energy(w2, allow_holographic=False).item())
        ea = float(pot.energy(AtomState(w2.positions[:3], w2.species[:3]), allow_holographic=False).item())  # noqa: E501
        eb = float(pot.energy(AtomState(w2.positions[3:], w2.species[3:]), allow_holographic=False).item())  # noqa: E501
    return (e2 - ea - eb) * KCAL_PER_EV


def calibrate_organic_reliability(
    pot: QMBMDPotential, dimers: list[WeightedDimer],
    *, steps: int = 20, lr: float = 0.04, huber_delta: float = 1.5, reg_l2: float = 0.02,
) -> OrganicCalibrationReport:
    """Fit ONLY the 12 water-orthogonal organic params via reliability-weighted Huber loss."""
    if not dimers: raise ValueError("dimers must be non-empty")  # noqa: E701
    params = organic_trainable_params(pot)
    w_sum = sum(max(0.0, float(d.weight)) for d in dimers)
    if w_sum <= 0.0: raise ValueError("Total reliability weight must be positive")  # noqa: E701
    w0_kcal, init_snap = _water_dimer_kcal(pot), [p.detach().clone() for p in params]
    best_snap = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
    mask = WATER_PAULI_MASK.to(device=params[0].device, dtype=params[0].dtype)
    triu_m, init_loss, best_loss = torch.triu(mask), float("inf"), float("inf")
    for step in range(int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), dtype=torch.float64)
        for d in dimers:
            if d.weight > 0.0:
                loss_acc = loss_acc + float(d.weight) * F.huber_loss(dimer_interaction_kcal(pot, d.entry), torch.tensor(d.entry.ref_kcal, dtype=torch.float64), delta=huber_delta)  # noqa: E501
        dp0 = (params[0] - init_snap[0]) * triu_m
        reg = (dp0 * dp0).sum() + sum(((p - p0) * (p - p0)).sum() for p, p0 in zip(params[1:], init_snap[1:], strict=True))  # noqa: E501
        loss = loss_acc / w_sum + float(reg_l2) * reg
        lv = float(loss.item())
        if step == 0: init_loss = lv  # noqa: E701
        if lv < best_loss: best_loss, best_snap = lv, [p.detach().clone() for p in params]  # noqa: E701,E501
        if step == int(steps): break  # noqa: E701
        loss.backward()  # type: ignore[no-untyped-call]
        if params[0].grad is not None:
            g0 = params[0].grad * mask
            params[0].grad.copy_(0.5 * (g0 + g0.T))
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step(); sched.step()  # noqa: E702
        with torch.no_grad():
            params[0].copy_(init_snap[0] + (params[0] - init_snap[0]).clamp(-1.0, 1.0) * mask)
            params[0].copy_(0.5 * (params[0] + params[0].T))
            for idx, (lo, hi) in ((1, (0.25, 3.0)), (2, (0.25, 3.0)), (3, (0.25, 3.0)), (4, (0.25, 3.0)), (5, (0.5, 3.0)), (6, (0.0, 0.12)), (7, (0.0, 1.0)), (8, (0.0, 0.5)), (9, (0.55, 1.15)), (10, (-6.0, 2.0)), (11, (0.5, 4.5))):  # noqa: E501
                params[idx].clamp_(lo, hi)
    with torch.no_grad():
        for p, b in zip(params, best_snap, strict=True): p.copy_(b)  # noqa: E701
    p_dict: dict[str, object] = {nm: round(float(params[0][i, j].item()), 5) for nm, i, j in _ORG_PAULI_PAIRS}  # noqa: E501
    p_dict.update({k: round(float(params[i].item()), 5) for i, k in ((1, "hb_org_scale"), (2, "hb_n_scale"), (3, "c_dip_org_scale"), (4, "c_quad_org_scale"), (5, "pi_sqe_scale"), (6, "alpha_org_contract"), (7, "chi_m13_org"), (8, "c_quad_pi"), (9, "c6_org_scale"), (10, "c_het_pen_raw"), (11, "b_het_pen_raw"))})  # noqa: E501
    return OrganicCalibrationReport(int(steps), len(dimers), init_loss, best_loss, abs(_water_dimer_kcal(pot) - w0_kcal), True, p_dict)  # noqa: E501
