"""Online MD diagnostics: RobustWindowStats, Wald SPRT & O(1) FastQuantumRing."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from qmb_md import PUZZLE_REGISTRY

__all__ = ["FastQuantumRing", "QuantumRingSnapshot", "RobustWindowStats", "SprtChannelMonitor"]


def _med(vals: list[float]) -> float:
    mid = len(vals) // 2
    return vals[mid] if (len(vals) % 2 == 1) else 0.5 * (vals[mid - 1] + vals[mid])


class RobustWindowStats:
    """Sliding-window median & MAD z-score estimator."""

    def __init__(self, window: int = 64, eps_floor: float = 1e-6) -> None:
        self.window, self.eps_floor = max(3, int(window)), max(1e-12, float(eps_floor))
        self._buf: deque[float] = deque(maxlen=self.window)

    def reset(self) -> None: self._buf.clear()  # noqa: E701

    def stats(self) -> tuple[float, float]:
        if not self._buf: return 0.0, 0.0  # noqa: E701
        s = sorted(self._buf)
        m = _med(s)
        return m, _med(sorted(abs(v - m) for v in s))

    def z_score(self, x: float) -> float:
        if not math.isfinite(x): return float("inf")  # noqa: E701
        if len(self._buf) < 3: return 0.0  # noqa: E701
        m, mad = self.stats()
        return (float(x) - m) / max(1.4826 * mad, self.eps_floor)

    def update(self, x: float) -> float:
        z = self.z_score(x)
        if math.isfinite(x): self._buf.append(float(x))  # noqa: E701
        return z


class SprtChannelMonitor:
    """Wald sequential probability-ratio drift monitor with immediate NaN/Inf trigger."""

    def __init__(self, mu_fault: float, sigma0: float, tau_sprt: float = 8.0) -> None:
        if mu_fault <= 0.0 or sigma0 <= 0.0 or tau_sprt <= 0.0:
            raise ValueError("mu_fault, sigma0, and tau_sprt must be strictly positive")
        self.mu_fault, self.sigma0, self.tau_sprt = float(mu_fault), float(sigma0), float(tau_sprt)
        self.stat, self.triggered = 0.0, False

    def reset(self) -> None: self.stat, self.triggered = 0.0, False  # noqa: E701

    def update(self, residual: float) -> tuple[float, bool]:
        if not math.isfinite(residual):
            self.stat, self.triggered = self.tau_sprt, True
            return self.stat, True
        inc = (self.mu_fault / (self.sigma0 * self.sigma0)) * (abs(residual) - 0.5 * self.mu_fault)
        self.stat = min(self.tau_sprt, max(0.0, self.stat + inc))
        self.triggered = self.stat >= self.tau_sprt
        return self.stat, self.triggered


@dataclass(frozen=True)
class QuantumRingSnapshot:
    s_col: float; chi_f: float; perm_entropy: float; ac1: float; pe_csd: float  # noqa: E702


@PUZZLE_REGISTRY.register("qarzite_governors", "fast_quantum_ring")
class FastQuantumRing:
    """O(1)/step incremental correlation ring with von Neumann S_col, chi_f & Bandt-Pompe PE."""

    def __init__(self, dim: int, window: int = 64, recompute_every: int = 64) -> None:
        if int(dim) < 2 or int(window) < 4:
            raise ValueError("FastQuantumRing requires dim >= 2 and window >= 4")
        self.dim, self.window, self.recompute_every = int(dim), int(window), max(1, int(recompute_every))  # noqa: E501
        self._buf = np.zeros((self.window, self.dim), dtype=np.float64)
        self._sum_x, self._sum_xx = np.zeros(self.dim, dtype=np.float64), np.zeros((self.dim, self.dim), dtype=np.float64)  # noqa: E501
        self._idx = self._count = self._steps = 0
        self._prev_rho: np.ndarray | None = None; self.last: QuantumRingSnapshot | None = None  # noqa: E702

    def _pe_and_ac1(self) -> tuple[float, float]:
        rows = self._buf[: self._count] if self._count < self.window else np.concatenate((self._buf[self._idx :], self._buf[: self._idx]), axis=0)  # noqa: E501
        s = np.asarray(rows.mean(axis=1), dtype=np.float64)
        m = int(s.shape[0])
        if m < 4: return 1.0, 0.0  # noqa: E701
        counts: dict[tuple[int, int, int], int] = {}
        for t in range(m - 2):
            a, b, c = float(s[t]), float(s[t + 1]), float(s[t + 2])
            pat = (0 if a <= b else 1, 0 if b <= c else 1, 0 if a <= c else 1)
            counts[pat] = counts.get(pat, 0) + 1
        pe = -sum((v / (m - 2)) * math.log(v / (m - 2)) for v in counts.values()) / math.log(6.0)
        s0, s1 = s[:-1] - float(s[:-1].mean()), s[1:] - float(s[1:].mean())
        den = math.sqrt(float(np.dot(s0, s0) * np.dot(s1, s1)))
        ac1 = max(-1.0, min(1.0, float(np.dot(s0, s1)) / den)) if den > 1e-12 else 0.0
        return max(0.0, min(1.0, pe)), ac1

    def update(self, vec: Sequence[float] | np.ndarray | torch.Tensor) -> QuantumRingSnapshot:
        arr = vec.detach().cpu().to(torch.float64).numpy().reshape(-1) if isinstance(vec, torch.Tensor) else np.asarray(vec, dtype=np.float64).reshape(-1)  # noqa: E501
        if arr.shape[0] != self.dim or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Expected finite 1D vector of length {self.dim}")
        if self._count == self.window:
            old = self._buf[self._idx]
            self._sum_x -= old; self._sum_xx -= np.outer(old, old)  # noqa: E702
        self._buf[self._idx] = arr; self._sum_x += arr; self._sum_xx += np.outer(arr, arr)  # noqa: E702
        self._idx = (self._idx + 1) % self.window
        self._count, self._steps = min(self.window, self._count + 1), self._steps + 1
        if self._steps % self.recompute_every == 0:
            act = self._buf[: self._count]
            self._sum_x, self._sum_xx = act.sum(axis=0), act.T @ act
        mean = self._sum_x / float(self._count)
        cov = (self._sum_xx / float(self._count)) - np.outer(mean, mean)
        std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        c_raw = np.clip(cov / np.outer(std, std), -1.0, 1.0)
        corr = 0.5 * (c_raw + c_raw.T); np.fill_diagonal(corr, 1.0)  # noqa: E702
        rho = corr / float(self.dim)
        eigs = np.maximum(np.linalg.eigvalsh(rho), 0.0)
        eigs /= max(float(eigs.sum()), 1e-12)
        h_vn = -sum(float(ev) * math.log(float(ev)) for ev in eigs if ev > 1e-15)
        s_col = max(0.0, min(1.0, 1.0 - h_vn / math.log(float(self.dim))))
        chi_f = float(np.linalg.norm(rho - self._prev_rho, ord="fro")) if self._prev_rho is not None else 0.0  # noqa: E501
        self._prev_rho = rho; pe, ac1 = self._pe_and_ac1()  # noqa: E702
        self.last = QuantumRingSnapshot(s_col, chi_f, pe, ac1, 0.5 * (max(0.0, ac1) + (1.0 - pe)))
        return self.last
