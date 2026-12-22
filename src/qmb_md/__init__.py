"""QMB-MD: Quantum Many-Body Molecular Dynamics Hybrid Engine."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TypeVar

import torch

from qmb_md.contracts import AtomState, Multivector13, check_finite, resolve_device, seed_everything

__version__: str = "0.1.0"

# Deterministic single-thread CPU default avoids OpenMP barrier overhead on small FP64 MD tensors.
torch.set_num_threads(max(1, int(os.environ.get("QMB_MD_THREADS", "1"))))

T = TypeVar("T")


class PuzzleRegistry:
    """Orthogonal puzzle registry for swappable physics modules (K6)."""

    def __init__(self) -> None:
        self._items: dict[str, dict[str, object]] = {}

    def register(self, category: str, name: str) -> Callable[[T], T]:
        def _decorator(obj: T) -> T:
            self._items.setdefault(category, {})[name] = obj
            return obj

        return _decorator

    def get(self, category: str, name: str) -> object:
        return self._items[category][name]

    def list_category(self, category: str) -> tuple[str, ...]:
        return tuple(sorted(self._items.get(category, {}).keys()))


PUZZLE_REGISTRY: PuzzleRegistry = PuzzleRegistry()

from qmb_md.api import predict_binding_dg, predict_energy, run_md  # noqa: E402
from qmb_md.barrier_tunnel import (  # noqa: E402
    barrier_safe_affine_merge,
    citardauq_quartic_tunnel,
    solve_ess_beta,
    tangential_dpp_forces,
)
from qmb_md.ht_clip import mse_optimal_e_clip  # noqa: E402
from qmb_md.integrations import OpenMMForceAdapter, QMBMDCalculator  # noqa: E402
from qmb_md.io_formats import load_structure  # noqa: E402
from qmb_md.mondrian_aci import MondrianHTACI, log_iqr_stats  # noqa: E402
from qmb_md.online_diagnostics import (  # noqa: E402
    FastQuantumRing,
    QuantumRingSnapshot,
    RobustWindowStats,
    SprtChannelMonitor,
)
from qmb_md.quorum_sheaf import (  # noqa: E402
    SheafFusionResult,
    SheafLaplacianFuser,
    wfr_4d_distance,
)
from qmb_md.regime_gate import ImmuneRegimeGate  # noqa: E402
from qmb_md.relax_and_filters import (  # noqa: E402
    LandauSchmittGate,
    OustaloupFractionalFilter,
    SignedSecantRelaxer,
    binary_context_mi,
    nis_joseph_variance_update,
)
from qmb_md.spectral_guards import (  # noqa: E402
    ConfounderReport,
    detect_residual_confounder,
    pac_bayes_bound,
    qr_orthonormalize_weighted,
    qr_project_weighted,
)
from qmb_md.thermo_cycles import (  # noqa: E402
    crn_slq_logdet,
    hodge_decompose_cycle,
    quartic_bessel_minorant,
)

__all__ = [
    "AtomState", "ConfounderReport", "FastQuantumRing", "ImmuneRegimeGate",
    "LandauSchmittGate", "MondrianHTACI", "Multivector13", "OpenMMForceAdapter",
    "OustaloupFractionalFilter", "PUZZLE_REGISTRY", "PuzzleRegistry", "QMBMDCalculator",
    "QuantumRingSnapshot", "RobustWindowStats", "SheafFusionResult", "SheafLaplacianFuser",
    "SignedSecantRelaxer", "SprtChannelMonitor", "barrier_safe_affine_merge",
    "binary_context_mi", "check_finite", "citardauq_quartic_tunnel", "crn_slq_logdet",
    "detect_residual_confounder", "hodge_decompose_cycle", "load_structure", "log_iqr_stats",
    "mse_optimal_e_clip", "nis_joseph_variance_update", "pac_bayes_bound",
    "predict_binding_dg", "predict_energy", "qr_orthonormalize_weighted", "qr_project_weighted",
    "quartic_bessel_minorant", "resolve_device", "run_md", "seed_everything",
    "solve_ess_beta", "tangential_dpp_forces", "wfr_4d_distance",
]
