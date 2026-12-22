"""Official Psi4 S22/S66 (CCSD(T)/CBS) zero-shot benchmark runner."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.periodic_table import SYMBOL_TO_Z
from qmb_md.s22_parser import (
    BOHR_TO_ANG,
    PSI4_S22_RAW_URL,
    PSI4_S66_RAW_URL,
    S22_SUBSETS,
    S22Entry,
    parse_psi4_dimer_db,
    parse_psi4_s22,
)

EV_TO_KCAL = KCAL_PER_EV

__all__ = [
    "BOHR_TO_ANG", "EV_TO_KCAL", "PSI4_S22_RAW_URL", "PSI4_S66_RAW_URL", "S22_SUBSETS",
    "S22Entry", "S22Report", "S22Result", "evaluate_s22", "fetch_psi4_db",
    "fetch_psi4_s22", "fetch_psi4_s66", "parse_psi4_dimer_db", "parse_psi4_s22",
    "pearson_corr", "spearman_corr",
]


@dataclass(frozen=True)
class S22Result:
    index: int; key: str; name: str; subset: str; n_atoms: int  # noqa: E702
    qmb_md_kcal: float; ref_kcal: float; err_kcal: float  # noqa: E702


@dataclass(frozen=True)
class S22Report:
    n_dimers: int; mae_kcal: float; rmse_kcal: float; bias_kcal: float  # noqa: E702
    pearson_r: float; spearman_rho: float; sign_matches: int  # noqa: E702
    subset_mae_kcal: dict[str, float]; subset_rmse_kcal: dict[str, float]  # noqa: E702
    wall_s: float; zero_posthoc_offset: bool; zero_shot_no_s22_training: bool  # noqa: E702
    results: list[S22Result]


def fetch_psi4_db(url: str, dest_path: Path) -> Path:
    """Download an official Psi4 database file atomically if not already cached locally."""
    if dest_path.exists() and dest_path.stat().st_size > 0: return dest_path  # noqa: E701
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310
        data = resp.read()
    tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp.write_bytes(data); tmp.replace(dest_path)  # noqa: E702
    return dest_path


def fetch_psi4_s22(dest_path: Path) -> Path:
    return fetch_psi4_db(PSI4_S22_RAW_URL, dest_path)


def fetch_psi4_s66(dest_path: Path) -> Path:
    return fetch_psi4_db(PSI4_S66_RAW_URL, dest_path)


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort"); r = np.empty_like(order, dtype=np.float64); i, n = 0, len(x)  # noqa: E501,E702
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]: j += 1  # noqa: E701
        r[order[i:j]] = 0.5 * (i + j - 1) + 1.0; i = j  # noqa: E702
    return r


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-15 or float(np.std(b)) < 1e-15: return 0.0  # noqa: E701
    return float(np.corrcoef(a, b)[0, 1])


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    return pearson_corr(_ranks(a), _ranks(b))


def evaluate_s22(entries: list[S22Entry], pot: QMBMDPotential, *, zero_shot: bool = True) -> S22Report:  # noqa: E501
    """Evaluate FP64 vacuum interaction energies on parsed Psi4 dimers (preserving charges)."""
    if not entries: raise ValueError("entries must be non-empty")  # noqa: E701
    t0 = time.perf_counter(); results: list[S22Result] = []  # noqa: E702
    with torch.no_grad():
        for e in entries:
            pos = torch.tensor(e.coords_ang, dtype=torch.float64)
            sp = torch.tensor([SYMBOL_TO_Z[s.upper()] for s in e.symbols], dtype=torch.long)
            s, n = e.split_idx, len(e.symbols)
            if e.charge_a == 0 and e.charge_b == 0:
                ab, sa, sb = AtomState(pos, sp), AtomState(pos[:s], sp[:s]), AtomState(pos[s:], sp[s:])  # noqa: E501
            else:
                qa = torch.full((s,), float(e.charge_a) / float(s), dtype=torch.float64)
                qb = torch.full((n - s,), float(e.charge_b) / float(n - s), dtype=torch.float64)
                ab = AtomState(pos, sp, charges=torch.cat([qa, qb]), total_charge=float(e.charge_a + e.charge_b))  # noqa: E501
                sa = AtomState(pos[:s], sp[:s], charges=qa, total_charge=float(e.charge_a))
                sb = AtomState(pos[s:], sp[s:], charges=qb, total_charge=float(e.charge_b))
            e_ab = float(pot.energy(ab, allow_holographic=False).item())
            e_a = float(pot.energy(sa, allow_holographic=False).item())
            e_b = float(pot.energy(sb, allow_holographic=False).item())
            de = (e_ab - e_a - e_b) * EV_TO_KCAL
            results.append(
                S22Result(e.index, e.key, e.name, e.subset, n, de, e.ref_kcal, de - e.ref_kcal)
            )
    pred = np.array([r.qmb_md_kcal for r in results], dtype=np.float64)
    ref = np.array([r.ref_kcal for r in results], dtype=np.float64); err = pred - ref  # noqa: E702
    sub_mae: dict[str, float] = {}; sub_rmse: dict[str, float] = {}  # noqa: E702
    for sub in ("H-bonded", "Dispersion", "Mixed"):
        se = np.array([r.err_kcal for r in results if r.subset == sub], dtype=np.float64)
        if len(se):
            sub_mae[sub], sub_rmse[sub] = float(np.mean(np.abs(se))), float(np.sqrt(np.mean(se * se)))  # noqa: E501
    signs = sum(1 for r in results if (r.qmb_md_kcal < 0.0) == (r.ref_kcal < 0.0))
    return S22Report(
        len(results), float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err * err))),
        float(np.mean(err)), pearson_corr(pred, ref), spearman_corr(pred, ref), signs,
        sub_mae, sub_rmse, round(time.perf_counter() - t0, 3), True, bool(zero_shot), results,
    )
