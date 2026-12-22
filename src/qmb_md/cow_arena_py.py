"""Rust-backed CoW Point-A/Point-B phase-space rollback arena (QARZITE P5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from qmb_md.contracts import check_finite
from qmb_md.rust_bridge import create_rust_cow_arena


@dataclass(frozen=True)
class PhaseSnapshot:
    positions: torch.Tensor
    velocities: torch.Tensor
    step_index: int
    energy: float


class CoWRollbackArena:
    """QARZITE P5 Point-A/B rollback backed live by Rust PyCoWPhaseArena when available."""

    def __init__(self, n_atoms: int | None = None) -> None:
        self._rust: Any = create_rust_cow_arena(n_atoms) if n_atoms is not None else None
        self._point_a: PhaseSnapshot | None = None
        self._shape: tuple[int, int] | None = (n_atoms, 3) if n_atoms is not None else None
        self._dev: torch.device = torch.device("cpu")
        self._committed: bool = False
        self.rollbacks: int = 0

    @property
    def has_point_a(self) -> bool:
        return self._committed

    def commit_point_a(
        self, pos: torch.Tensor, vel: torch.Tensor, step_index: int, energy: float
    ) -> None:
        p, v = check_finite(pos, "cow_pos").detach(), check_finite(vel, "cow_vel").detach()
        self._dev, self._shape = p.device, (p.shape[0], 3)
        if self._rust is None:
            self._rust = create_rust_cow_arena(p.shape[0])
        if self._rust is not None:
            pf = p.cpu().to(torch.float64).reshape(-1).tolist()
            vf = v.cpu().to(torch.float64).reshape(-1).tolist()
            self._rust.stage_point_b(pf, vf)
            self._rust.commit_point_b(int(step_index), float(energy))
        else:
            self._point_a = PhaseSnapshot(p.clone(), v.clone(), int(step_index), float(energy))
        self._committed = True

    def rollback_to_point_a(self) -> PhaseSnapshot:
        if self._rust is not None and self._shape is not None:
            pr, vr, step, en = self._rust.rollback_to_point_a()
            self.rollbacks = int(self._rust.rollbacks())
            pt = torch.tensor(np.asarray(pr, np.float64).reshape(self._shape), device=self._dev)
            vt = torch.tensor(np.asarray(vr, np.float64).reshape(self._shape), device=self._dev)
            return PhaseSnapshot(pt, vt, int(step), float(en))
        if self._point_a is None:
            raise RuntimeError("No Point-A snapshot committed")
        self.rollbacks += 1
        s = self._point_a
        return PhaseSnapshot(s.positions.clone(), s.velocities.clone(), s.step_index, s.energy)
