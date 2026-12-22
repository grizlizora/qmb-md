"""QARZITE 3-axis R_QM(t), HysteresisGate, Conformal ACI, Adaptive Knee-Point & CoW Arena."""

from __future__ import annotations

import math

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import check_finite
from qmb_md.cow_arena_py import CoWRollbackArena, PhaseSnapshot
from qmb_md.mondrian_aci import MondrianHTACI

__all__ = [
    "AdaptiveKneeGovernor", "CoWRollbackArena", "HysteresisGate", "PhaseSnapshot",
    "QarziteRadiusGovernor", "calibrate_conformal_tau", "update_conformal_tau",
]


class HysteresisGate:
    """Surprise hysteresis gate (tau_exit = 0.7 * tau_enter)."""

    def __init__(self, tau_enter: float = 0.15, cooldown_steps: int = 0) -> None:
        self.tau_enter = max(1e-6, float(tau_enter))
        self.tau_exit = 0.7 * self.tau_enter
        self.cooldown_steps = max(0, int(cooldown_steps))
        self._cooldown_left, self.active = 0, False

    def set_tau(self, tau_enter: float) -> float:
        self.tau_enter = max(1e-6, float(tau_enter))
        self.tau_exit = 0.7 * self.tau_enter
        return self.tau_enter

    def calibrate(self, scores: torch.Tensor, k_std: float = 2.0) -> float:
        flat = check_finite(scores, "hysteresis_scores").detach().to(torch.float64).reshape(-1)
        std = float(flat.std(unbiased=False).item()) if flat.numel() > 1 else 0.0
        return self.set_tau(float(flat.mean().item()) + k_std * std)

    def step(self, score: float, *, emergency: bool = False) -> bool:
        if emergency:
            self.active, self._cooldown_left = True, self.cooldown_steps
            return True
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return self.active
        nxt = (score > self.tau_exit) if self.active else (score > self.tau_enter)
        if nxt != self.active:
            self.active, self._cooldown_left = nxt, self.cooldown_steps
        return self.active


def calibrate_conformal_tau(scores: torch.Tensor, alpha: float = 0.05) -> float:
    w = check_finite(scores, "conformal_scores").detach().to(torch.float64).reshape(-1)
    n = w.numel()
    q = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / max(1, n)))
    return float(torch.quantile(w, q).item())


def update_conformal_tau(
    tau_max: float, violated: bool, alpha: float = 0.05, gamma: float = 0.05,
    tau_min: float = 1e-4, tau_max_cap: float = 10.0,
) -> float:
    val = float(tau_max + gamma * ((1.0 if violated else 0.0) - alpha))
    return max(float(tau_min), min(float(tau_max_cap), val))


@PUZZLE_REGISTRY.register("qarzite_governors", "adaptive_knee_point")
class AdaptiveKneeGovernor:
    """QARZITE P2 Adaptive Knee-Point detector setting u_opt = u_knee - delta_guard."""

    def __init__(self, delta_guard: float = 0.10) -> None:
        self.delta_guard = float(delta_guard)

    def detect_u_opt(self, u_grid: torch.Tensor, metric: torch.Tensor) -> tuple[float, float]:
        u = check_finite(u_grid, "u_grid").detach().to(torch.float64).reshape(-1)
        y = check_finite(metric, "metric").detach().to(torch.float64).reshape(-1)
        if u.numel() < 3 or u.numel() != y.numel():
            raise ValueError("u_grid and metric must be 1D tensors of identical length >= 3")
        u_end = float(u[-1].item())
        span = float((y.max() - y.min()).item())
        if span < 1e-6:
            return u_end, u_end
        un = (u - u[0]) / (u[-1] - u[0]).clamp_min(1e-12)
        yn = (y - y.min()) / span
        dy = yn[-1] - yn[0]
        dev = torch.abs(dy * un - (yn - yn[0])) / math.hypot(1.0, float(dy.item()))
        if float(dev.max().item()) < 1e-4:
            return u_end, u_end
        u_knee = float(u[int(torch.argmax(dev).item())].item())
        u_opt = max(float(u[0].item()), u_knee - self.delta_guard * float((u[-1] - u[0]).item()))
        return u_opt, u_knee


@PUZZLE_REGISTRY.register("qarzite_governors", "three_axis_radius")
class QarziteRadiusGovernor:
    """QARZITE P3/P4 3-axis adaptive R_QM(t) wired with Conformal ACI & HysteresisGate."""

    def __init__(
        self, r_min: float = 3.5, r_max: float = 8.5, buffer_width: float = 2.0,
        tau_enter: float = 0.15, cooldown_steps: int = 4, alpha_aci: float = 0.05,
        mondrian_aci: MondrianHTACI | None = None,
    ) -> None:
        self.r_min, self.r_max = float(r_min), float(r_max)
        self.buffer_width, self.r_in = float(buffer_width), float(r_min)
        self.alpha_aci, self.mondrian_aci = float(alpha_aci), mondrian_aci
        self.gate = HysteresisGate(tau_enter=tau_enter, cooldown_steps=cooldown_steps)

    def calibrate_conformal(self, val_scores: torch.Tensor) -> float:
        return self.gate.set_tau(calibrate_conformal_tau(val_scores, alpha=self.alpha_aci))

    def update(
        self, uncertainty: float, force_grad_norm: float, hydration_span: float,
        roi_gain: float = 1.5, *, stratum: str = "default",
        observed: bool = True, propensity: float = 1.0,
    ) -> tuple[float, float]:
        r_unc = self.r_min + 2.5 * max(0.0, uncertainty)
        r_grad = self.r_min + 1.2 * math.log1p(max(0.0, force_grad_norm))
        target = max(self.r_min, min(self.r_max, max(r_unc, r_grad, hydration_span)))
        if self.mondrian_aci is not None:
            self.gate.set_tau(self.mondrian_aci.quantile(stratum))
        violated = uncertainty > self.gate.tau_enter
        emergency = uncertainty > 2.5 * self.gate.tau_enter
        gate_on = self.gate.step(uncertainty, emergency=emergency)
        if self.mondrian_aci is not None:
            tau_n, _ = self.mondrian_aci.update(stratum, uncertainty, observed=observed, propensity=propensity, err=violated)  # noqa: E501
            self.gate.set_tau(tau_n)
        else:
            self.gate.set_tau(update_conformal_tau(self.gate.tau_enter, violated=violated, alpha=self.alpha_aci))  # noqa: E501
        if emergency or (gate_on and roi_gain > 1.0):
            self.r_in = 0.7 * self.r_in + 0.3 * target
        elif not self.gate.active:
            self.r_in = max(self.r_min, 0.9 * self.r_in + 0.1 * self.r_min)
        return self.r_in, self.r_in + self.buffer_width
