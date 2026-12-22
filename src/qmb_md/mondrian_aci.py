"""Mondrian group-stratified Horvitz-Thompson Adaptive Conformal Inference."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.ht_clip import mse_optimal_e_clip

__all__ = ["MondrianHTACI", "log_iqr_stats", "mse_optimal_e_clip"]


def _q_sorted(vals: list[float], q: float) -> float:
    n = len(vals)
    if n == 1: return vals[0]  # noqa: E701
    pos = max(0.0, min(1.0, float(q))) * float(n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    return vals[lo] * (1.0 - (pos - float(lo))) + vals[hi] * (pos - float(lo))


def log_iqr_stats(scores: Sequence[float] | torch.Tensor) -> tuple[float, float]:
    """Return (median(ln r), max(Q75(ln r) - Q25(ln r), 0.15)) for scale-invariant conformal."""
    raw = (
        scores.detach().to(torch.float64).reshape(-1).tolist()
        if isinstance(scores, torch.Tensor) else [float(v) for v in scores]
    )
    logs = sorted(math.log(max(v, 1e-12)) for v in raw if math.isfinite(v))
    if not logs: return 0.0, 0.15  # noqa: E701
    return _q_sorted(logs, 0.5), max(_q_sorted(logs, 0.75) - _q_sorted(logs, 0.25), 0.15)


@PUZZLE_REGISTRY.register("qarzite_governors", "mondrian_ht_aci")
class MondrianHTACI:
    """Group-stratified finite-sample conformal governor with HT selective-audit & ESS scaling."""

    def __init__(
        self, alpha_target: float = 0.05, gamma_base: float = 0.05, *,
        ess_window: int = 32, max_scores_per_stratum: int = 256, log_iqr_norm: bool = False,
        min_propensity: float = 0.05, default_quantile: float = 0.15,
        adaptive_e_clip: bool = False,
    ) -> None:
        self.alpha_target = min(0.999, max(0.001, float(alpha_target)))
        self.gamma_base = max(1e-4, float(gamma_base))
        self.ess_window, self.max_scores = max(1, int(ess_window)), max(1, int(max_scores_per_stratum))  # noqa: E501
        self.log_iqr_norm, self.adaptive_e_clip = bool(log_iqr_norm), bool(adaptive_e_clip)
        self.min_propensity = max(1e-3, float(min_propensity))
        self.last_e_clip, self.default_quantile = self.min_propensity, float(default_quantile)
        self._alphas: dict[str, float] = {}
        self._scores: dict[str, deque[float]] = {}
        self._weights: dict[str, deque[float]] = {}
        self._props: dict[str, deque[float]] = {}
        self._errs: dict[str, deque[float]] = {}

    def _ensure(self, stratum: str) -> None:
        if stratum not in self._alphas:
            self._alphas[stratum] = self.alpha_target
            self._scores[stratum] = deque(maxlen=self.max_scores)
            self._weights[stratum] = deque(maxlen=self.ess_window)
            if self.adaptive_e_clip:
                self._props[stratum] = deque(maxlen=self.ess_window)
                self._errs[stratum] = deque(maxlen=self.ess_window)

    def alpha(self, stratum: str = "default") -> float:
        self._ensure(stratum); return self._alphas[stratum]  # noqa: E702

    def strata(self) -> tuple[str, ...]: return tuple(sorted(self._alphas.keys()))  # noqa: E701

    def add_scores(self, stratum: str, scores: Sequence[float] | torch.Tensor) -> None:
        self._ensure(stratum)
        vals = (
            scores.detach().to(torch.float64).reshape(-1).tolist()
            if isinstance(scores, torch.Tensor) else [float(v) for v in scores]
        )
        for v in vals:
            if math.isfinite(v):
                self._scores[stratum].append(float(v))

    def ess_ratio(self, stratum: str = "default") -> float:
        self._ensure(stratum)
        ws = self._weights[stratum]
        if not ws: return 1.0  # noqa: E701
        s1, s2 = sum(ws), sum(w * w for w in ws)
        return 0.0 if s2 <= 1e-30 else (s1 * s1) / (float(len(ws)) * s2)

    def step_size(self, stratum: str = "default") -> float:
        return min(0.15, max(0.008, self.gamma_base * math.sqrt(max(self.ess_ratio(stratum), 0.1))))

    def normalize_score(self, score: float, stratum: str = "default") -> float:
        self._ensure(stratum)
        med, iqr = log_iqr_stats(self._scores[stratum])
        return (math.log(max(float(score), 1e-12)) - med) / iqr

    def quantile(self, stratum: str = "default") -> float:
        self._ensure(stratum)
        buf = self._scores[stratum]
        n_g = len(buf)
        if n_g == 0: return self.default_quantile  # noqa: E701
        k_g = min(n_g, max(1, math.ceil((n_g + 1) * (1.0 - self._alphas[stratum]))))
        return sorted(buf)[k_g - 1]

    def normalized_quantile(self, stratum: str = "default") -> float:
        return self.normalize_score(self.quantile(stratum), stratum)

    def update(
        self, stratum: str, score: float, *, observed: bool = True,
        propensity: float = 1.0, err: bool | None = None,
    ) -> tuple[float, float]:
        """Apply unbiased Horvitz-Thompson selective-audit ACI update for stratum."""
        self._ensure(stratum)
        tau_prev = self.quantile(stratum)
        if err is not None: err_val = 1.0 if err else 0.0  # noqa: E701
        elif observed and self.log_iqr_norm and self._scores[stratum]:
            err_val = 1.0 if self.normalize_score(score, stratum) > self.normalized_quantile(stratum) else 0.0  # noqa: E501
        elif observed: err_val = 1.0 if float(score) > tau_prev else 0.0  # noqa: E701
        else: err_val = 0.0  # noqa: E701
        c_eff = self.min_propensity
        if self.adaptive_e_clip:
            self._props[stratum].append(float(propensity))
            self._errs[stratum].append(err_val if observed else 0.0)
            c_eff = mse_optimal_e_clip(self._props[stratum], self._errs[stratum])
            self.last_e_clip = c_eff
        w_ht = (1.0 / max(float(propensity), c_eff)) if observed else 0.0
        self._weights[stratum].append(w_ht)
        gamma_t = self.step_size(stratum)
        a_new = self._alphas[stratum] + gamma_t * (self.alpha_target - w_ht * err_val)
        self._alphas[stratum] = min(0.999, max(0.001, a_new))
        if observed and math.isfinite(score):
            self._scores[stratum].append(float(score))
        return self.quantile(stratum), self._alphas[stratum]
