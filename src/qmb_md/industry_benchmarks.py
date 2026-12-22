"""Real industry benchmark harness: SAMPL, BindingDB multi-element & CASP (Stage 5, W5-4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from qmb_md.bindingdb_fixtures import combine_states, make_phenyl, make_zn_site_and_ligands
from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import water_monomer
from qmb_md.sampl_suite import SAMPLSuiteReport, evaluate_sampl_18c6_suite
from qmb_md.structure_io import build_casp_helix_and_decoys, load_xyz_or_pdb

__all__ = [
    "BindingDBReport", "CASPReport", "IndustrySuiteReport",
    "evaluate_bindingdb_track", "evaluate_casp_track", "load_xyz_or_pdb", "run_industry_suite",
]


@dataclass(frozen=True)
class BindingDBReport:
    zn_sulfonamide_de_kcal: float; zn_propane_de_kcal: float  # noqa: E702
    zn_coordination_strong: bool; phenyl_series_kcal: dict[str, float]  # noqa: E702
    zero_posthoc_offset: bool = True


@dataclass(frozen=True)
class CASPReport:
    native_energy_kcal: float; decoy_energies_kcal: dict[str, float]  # noqa: E702
    mean_decoy_energy_kcal: float; energy_gap_kcal: float; z_score: float  # noqa: E702
    native_rank: int; zero_posthoc_offset: bool = True  # noqa: E702


@dataclass(frozen=True)
class IndustrySuiteReport:
    sampl: SAMPLSuiteReport; bindingdb: BindingDBReport; casp: CASPReport  # noqa: E702
    zero_posthoc_offset: bool = True


def evaluate_bindingdb_track(pot: QMBMDPotential) -> BindingDBReport:
    """Evaluate multi-element Zn2+-sulfonamide coordination & halogenated phenyl series."""
    with torch.no_grad():
        rec, sul, pro = make_zn_site_and_ligands()
        e_rec = float(pot.energy(rec).item())
        de_sul = (float(pot.energy(combine_states(rec, sul)).item()) - e_rec - float(pot.energy(sul).item())) * KCAL_PER_EV  # noqa: E501
        de_pro = (float(pot.energy(combine_states(rec, pro)).item()) - e_rec - float(pot.energy(pro).item())) * KCAL_PER_EV  # noqa: E501
        cw, sw = water_monomer((6.3, 0.0, 0.0), np.diag([-1.0, 1.0, -1.0]))
        p_pkt = AtomState(
            torch.tensor(cw, dtype=torch.float64), torch.tensor(sw, dtype=torch.int64),
            mol_ids=torch.zeros(3, dtype=torch.int64), bonds=torch.tensor([(0, 1), (0, 2)]),
        )
        e_pkt = float(pot.energy(p_pkt).item())
        series: dict[str, float] = {}
        for nm, z, rcx, sh in (("C6H5F", 9, 1.35, False), ("C6H5Cl", 17, 1.74, False), ("C6H5SH", 16, 1.77, True), ("C6H6", 1, 1.085, False)):  # noqa: E501
            lig = make_phenyl(z, rcx, sh)
            series[nm] = round((float(pot.energy(combine_states(p_pkt, lig)).item()) - e_pkt - float(pot.energy(lig).item())) * KCAL_PER_EV, 3)  # noqa: E501
    return BindingDBReport(de_sul, de_pro, de_sul < -5.0 and de_sul < de_pro, series, True)


def evaluate_casp_track(pot: QMBMDPotential) -> CASPReport:
    """Discriminate native alpha-helical peptide from 3 misfolded/stretched/clashed decoys."""
    native, decoys = build_casp_helix_and_decoys()
    with torch.no_grad():
        e_nat = float(pot.energy(native).item()) * KCAL_PER_EV
        e_dec = {k: float(pot.energy(v).item()) * KCAL_PER_EV for k, v in decoys.items()}
    vals = list(e_dec.values())
    mean_d = sum(vals) / float(len(vals))
    std_d = math.sqrt(sum((x - mean_d) ** 2 for x in vals) / float(len(vals)))
    gap = mean_d - e_nat
    rank = 1 + sum(1 for x in vals if x < e_nat)
    return CASPReport(e_nat, e_dec, mean_d, gap, gap / max(1e-9, std_d), rank, True)


def run_industry_suite(
    pot: QMBMDPotential, *, n_waters: int = 8, n_windows: int = 4, steps_per_win: int = 2,
    pbc_box_len: float | None = None, use_holographic_rf: bool = False, seed: int = 2026,
) -> IndustrySuiteReport:
    """Run all 3 real industry tracks (SAMPL, BindingDB, CASP) with zero post-hoc offsets."""
    sampl = evaluate_sampl_18c6_suite(
        pot, n_waters=n_waters, n_windows=n_windows, steps_per_win=steps_per_win,
        seed=seed, pbc_box_len=pbc_box_len, use_holographic_rf=use_holographic_rf,
    )
    bdb = evaluate_bindingdb_track(pot)
    casp = evaluate_casp_track(pot)
    return IndustrySuiteReport(sampl, bdb, casp, sampl.zero_posthoc_offset and bdb.zero_posthoc_offset and casp.zero_posthoc_offset)  # noqa: E501
