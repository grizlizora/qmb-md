"""Quorum-sensing multi-replica weighted ensemble (unbiased weight-conserving split/merge, W3)."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AtomState
from qmb_md.governors import CoWRollbackArena
from qmb_md.md_driver import QMBMDDriver
from qmb_md.quorum_sheaf import SheafFusionResult, SheafLaplacianFuser


@dataclass
class ReplicaSlot:
    state: AtomState
    velocities: torch.Tensor
    weight: float
    cv: float
    driver: QMBMDDriver | None = None
    replica_id: int = 0


@dataclass(frozen=True)
class QuorumTelemetry:
    cycle: int
    weight_sum: float
    min_density: float
    max_density: float
    splits: int
    merges: int
    weighted_cv_mean: float


def autoinducer_densities(cvs: list[float], weights: list[float]) -> list[float]:
    """Quorum-sensing KDE density rho(s_i) = sum_j w_j exp(-(s_i-s_j)^2/(2h^2)), adaptive h."""
    r = len(cvs)
    if r == 0: return []  # noqa: E701
    mean_s = sum(cvs) / float(r)
    var_s = sum((s - mean_s) ** 2 for s in cvs) / float(max(1, r))
    h = max(1e-3, 1.06 * math.sqrt(var_s) * (float(r) ** (-0.2)))
    inv_2h2 = 0.5 / (h * h)
    return [
        sum(weights[j] * math.exp(-((cvs[i] - cvs[j]) ** 2) * inv_2h2) for j in range(r))
        for i in range(r)
    ]


@PUZZLE_REGISTRY.register("qarzite_governors", "quorum_sensing_we")
class QuorumReplicaEnsemble:
    """Weight-conserving multi-replica controller cloning frontiers & merging crowded traps."""

    def __init__(
        self, replicas: list[ReplicaSlot], cv_fn: Callable[[AtomState], float], *,
        step_fn: Callable[[ReplicaSlot], tuple[AtomState, torch.Tensor]] | None = None,
        sheaf_fuser: SheafLaplacianFuser | None = None, seed: int = 42,
    ) -> None:
        if len(replicas) < 3:
            raise ValueError("QuorumReplicaEnsemble requires at least 3 replicas")
        self.replicas, self.cv_fn, self.step_fn = replicas, cv_fn, step_fn
        self.sheaf_fuser = sheaf_fuser
        self.last_sheaf: SheafFusionResult | None = None
        self._gen = torch.Generator().manual_seed(seed)
        self._next_id, self.cycle, self.total_splits, self.total_merges = len(replicas), 0, 0, 0
        w_tot = sum(rep.weight for rep in self.replicas)
        if w_tot <= 0.0: raise ValueError("Total replica weight must be positive")  # noqa: E701
        for rep in self.replicas:
            rep.weight /= w_tot; rep.cv = float(self.cv_fn(rep.state))  # noqa: E702

    def _clone_driver(self, drv: QMBMDDriver | None) -> QMBMDDriver | None:
        if drv is None: return None  # noqa: E701
        new_d = copy.copy(drv)
        new_d._gen = torch.Generator().manual_seed(int(torch.randint(1, 1 << 30, (), generator=self._gen).item()))  # noqa: E501
        new_d.arena, new_d.governor, new_d.buffer = CoWRollbackArena(), copy.deepcopy(drv.governor), copy.copy(drv.buffer)  # noqa: E501
        new_d.buffer._modules = drv.buffer._modules.copy(); ml_c = copy.copy(drv.buffer.ml); ml_c._modules = drv.buffer.ml._modules.copy()  # noqa: E501,E702
        pol_c = copy.copy(ml_c.polarization); pol_c._modules = ml_c.polarization._modules.copy()  # noqa: E501,E702
        pol_c.aspc = copy.deepcopy(pol_c.aspc); pol_c.aspc.reset()  # noqa: E702
        ml_c.polarization = pol_c; new_d.buffer.ml = ml_c  # noqa: E702
        inv16 = drv.buffer.last_inv16
        new_d.buffer.last_inv16 = inv16.detach().clone() if inv16 is not None else None
        new_d._f_slow = new_d._last_hyb = new_d._mm_cache = new_d._last_pos = None
        return new_d

    def resample_once(self, *, min_weight: float = 1e-9) -> tuple[int, int]:
        """Exact unbiased Huber-Kim split/merge preserving sum(w) == 1.0 & E[sum w_i f(x_i)]."""
        cvs, ws = [r.cv for r in self.replicas], [r.weight for r in self.replicas]
        dens = autoinducer_densities(cvs, ws)
        cands = [i for i, r in enumerate(self.replicas) if r.weight >= 2.0 * min_weight]
        if not cands: return 0, 0  # noqa: E701
        i_split = min(cands, key=lambda i: dens[i])
        others = [i for i in range(len(self.replicas)) if i != i_split]
        if len(others) < 2: return 0, 0  # noqa: E701
        h = max(1e-3, max(cvs) - min(cvs))
        a, b = max(
            ((x, y) for k, x in enumerate(others) for y in others[k + 1 :]),
            key=lambda ab: (dens[ab[0]] + dens[ab[1]]) / (abs(cvs[ab[0]] - cvs[ab[1]]) + 0.1 * h),
        )
        w_ab = self.replicas[a].weight + self.replicas[b].weight
        u = float(torch.rand((), generator=self._gen, dtype=torch.float64).item())
        surv, victim = (a, b) if u < (self.replicas[a].weight / max(1e-30, w_ab)) else (b, a)
        self.replicas[surv].weight = w_ab
        src = self.replicas[i_split]
        w_half = 0.5 * src.weight
        src.weight = w_half
        self.replicas[victim] = ReplicaSlot(
            state=src.state.with_positions(src.state.positions.detach().clone()),
            velocities=src.velocities.detach().clone(), weight=w_half, cv=src.cv,
            driver=self._clone_driver(src.driver), replica_id=self._next_id,
        )
        self._next_id += 1; self.total_splits += 1; self.total_merges += 1  # noqa: E702
        return 1, 1

    def run_cycle(self, *, n_md_steps: int = 1, resample: bool = True) -> QuorumTelemetry:
        """Advance all replicas independently, update CVs, and apply quorum split/merge."""
        for rep in self.replicas:
            for _ in range(max(1, int(n_md_steps))):
                if self.step_fn is not None:
                    rep.state, rep.velocities = self.step_fn(rep)
                elif rep.driver is not None:
                    rep.state, rep.velocities, _ = rep.driver.step(rep.state, rep.velocities)
                else:
                    raise ValueError("ReplicaSlot requires either driver or ensemble step_fn")
            rep.cv = float(self.cv_fn(rep.state))
        splits, merges = self.resample_once() if resample else (0, 0)
        self.cycle += 1
        cvs, ws = [r.cv for r in self.replicas], [r.weight for r in self.replicas]
        if self.sheaf_fuser is not None: self.last_sheaf = self.sheaf_fuser.fuse(cvs)  # noqa: E701
        dens = autoinducer_densities(cvs, ws)
        w_mean = sum(w * s for w, s in zip(ws, cvs, strict=True))
        return QuorumTelemetry(self.cycle, sum(ws), min(dens), max(dens), splits, merges, w_mean)
