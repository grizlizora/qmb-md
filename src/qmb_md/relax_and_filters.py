"""Anharmonic SignedSecantRelaxer, Oustaloup filter, Landau gate, context MI & Joseph NIS."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence

import torch

__all__ = [
    "LandauSchmittGate", "OustaloupFractionalFilter", "SignedSecantRelaxer",
    "binary_context_mi", "cubic_hermite_alpha", "nis_joseph_variance_update",
]


def cubic_hermite_alpha(f0: float, g0: float, f1: float, g1: float, step: float) -> float:
    """0-eval Nocedal & Wright Eq. 3.59 cubic Hermite minimizer clamped to [0.1, 0.9] * step."""
    st = max(1e-12, float(step))
    d1 = float(g0) + float(g1) - 3.0 * (float(f1) - float(f0)) / st
    d2 = math.sqrt(max(d1 * d1 - float(g0) * float(g1), 0.0))
    den = float(g1) - float(g0) + 2.0 * d2
    alpha = st * (1.0 - (float(g1) + d2 - d1) / den) if abs(den) > 1e-15 else 0.5 * st
    return max(0.1 * st, min(0.9 * st, alpha))


class SignedSecantRelaxer:
    """Limited-memory signed-secant relaxer with polar negative-curvature & r^-12 WallState cap."""

    def __init__(self, memory: int = 6, max_step: float = 0.25) -> None:
        self.memory, self.max_step = max(1, int(memory)), max(1e-4, float(max_step))

    def minimize(self, energy_grad_fn: Callable[[torch.Tensor], tuple[float, torch.Tensor]], x0: torch.Tensor, steps: int = 40, g_tol: float = 1e-5) -> tuple[torch.Tensor, float, int]:  # noqa: E501
        x = x0.detach().to(torch.float64).clone()
        e, g = energy_grad_fn(x); g = g.detach().to(torch.float64)  # noqa: E702
        hist: deque[tuple[torch.Tensor, torch.Tensor, float]] = deque(maxlen=self.memory)
        wall_g_prev, iters = float(g.norm().item()), 0
        for k in range(1, max(1, int(steps)) + 1):
            gn = float(g.norm().item())
            if not math.isfinite(e) or not math.isfinite(gn) or gn <= float(g_tol): break  # noqa: E701
            q, alphas = g.clone(), []
            for s_i, y_i, rho_i in reversed(hist):
                a_i = rho_i * float((s_i * q).sum().item()); alphas.append(a_i); q = q - a_i * y_i  # noqa: E702
            gamma = (float((hist[-1][0] * hist[-1][1]).sum().item()) / float(hist[-1][1].square().sum().clamp_min(1e-15).item())) if hist else (1.0 / max(gn, 1.0))  # noqa: E501
            r = gamma * q
            for (s_i, y_i, rho_i), a_i in zip(hist, reversed(alphas), strict=True):
                r = r + s_i * (a_i - rho_i * float((y_i * r).sum().item()))
            d = -r if float(((-r) * g).sum().item()) < 0.0 else -g
            cap = self.max_step / (1.0 + math.sqrt(max(0.0, gn / max(wall_g_prev, 1e-12) - 2.0)))
            dn = float(d.norm().item())
            if dn > cap: d = d * (cap / max(dn, 1e-15))  # noqa: E701
            g0_d, step = float((g * d).sum().item()), 1.0
            x_n = x + step * d; e_n, g_n = energy_grad_fn(x_n); g_n = g_n.detach().to(torch.float64)  # noqa: E702,E501
            for _ in range(4):
                if math.isfinite(e_n) and bool(torch.isfinite(g_n).all().item()) and e_n <= e + 1e-4 * step * g0_d: break  # noqa: E701,E501
                step = cubic_hermite_alpha(e, g0_d, e_n, float((g_n * d).sum().item()), step) if math.isfinite(e_n) else 0.25 * step  # noqa: E501
                x_n = x + step * d; e_n, g_n = energy_grad_fn(x_n); g_n = g_n.detach().to(torch.float64)  # noqa: E702,E501
            if not math.isfinite(e_n) or not bool(torch.isfinite(g_n).all().item()) or e_n > e:
                hist.clear(); wall_g_prev = gn; iters = k; continue  # noqa: E702
            s_vec, y_vec = x_n - x, g_n - g; ss = float(s_vec.square().sum().item())  # noqa: E702
            if ss > 1e-24:
                lam = float((s_vec * y_vec).sum().item()) / ss
                y_t = (((1.0 - 0.25) * abs(lam) - 0.5 * lam) * s_vec + 0.25 * y_vec) if lam < 0.0 else y_vec  # noqa: E501
                sy = float((s_vec * y_t).sum().item())
                if sy > 1e-18: hist.append((s_vec, y_t, 1.0 / sy))  # noqa: E701
            wall_g_prev, x, e, g, iters = gn, x_n, e_n, g_n, k
        return x.to(x0.dtype), float(e), iters


class OustaloupFractionalFilter:
    """Zero-buffer O(K) cascaded Tustin pole-zero fractional derivative D_t^alpha."""

    def __init__(self, alpha: float = 0.5, omega_lo: float = 1e-3, omega_hi: float = 1.0, order: int = 4, dt: float = 1.0) -> None:  # noqa: E501
        k_n, self.gain = max(1, int(order)), float(omega_hi) ** float(alpha)
        ratio, c_t = float(omega_hi) / max(float(omega_lo), 1e-12), 2.0 / max(float(dt), 1e-12)
        self._stages: list[tuple[float, float, float]] = []
        for k in range(k_n):
            wz = float(omega_lo) * (ratio ** ((k + 0.5 - 0.5 * float(alpha)) / float(k_n)))
            wp = float(omega_lo) * (ratio ** ((k + 0.5 + 0.5 * float(alpha)) / float(k_n)))
            den = c_t + wp
            self._stages.append(((c_t + wz) / den, (-c_t + wz) / den, (-c_t + wp) / den))
        self._xp, self._yp = [0.0] * k_n, [0.0] * k_n

    def reset(self) -> None: self._xp, self._yp = [0.0] * len(self._xp), [0.0] * len(self._yp)  # noqa: E701,E501

    def step(self, x: float) -> float:
        cur = float(x)
        for i, (b0, b1, a1) in enumerate(self._stages):
            y = b0 * cur + b1 * self._xp[i] - a1 * self._yp[i]
            self._xp[i], self._yp[i], cur = cur, y, y
        return float(self.gain * cur)


class LandauSchmittGate:
    """Zero-magic-constant Landau cusp catastrophe gate: q^3 - q - (2/(3 sqrt 3)) h = 0."""

    def __init__(self, sigma_floor: float = 1e-6) -> None:
        self.sigma_floor, self._n, self._mean, self._m2 = max(1e-12, float(sigma_floor)), 0, 0.0, 0.0  # noqa: E501
        self.q, self.active = -1.0, False

    def step(self, y: float, y_ref: float) -> bool:
        r = float(y) - float(y_ref)
        self._n += 1; delta = r - self._mean; self._mean += delta / float(self._n); self._m2 += delta * (r - self._mean)  # noqa: E702,E501
        std = math.sqrt(self._m2 / float(self._n - 1)) if self._n > 1 else self.sigma_floor
        h = (r - self._mean) / max(std, self.sigma_floor) if self._n > 1 else 0.0
        c_h = (2.0 / (3.0 * math.sqrt(3.0))) * h
        q = 1.2 if h > 1.0 else (-1.2 if h < -1.0 else (1.0 if self.active else -1.0))
        for _ in range(5):
            df = 3.0 * q * q - 1.0
            if abs(df) > 1e-9: q -= (q * q * q - q - c_h) / df  # noqa: E701
        self.q, self.active = q, q > 0.0; return self.active  # noqa: E702


def binary_context_mi(records: Sequence[tuple[int, int]]) -> float:
    """Empirical mutual information I(error; context) in nats."""
    n = len(records)
    if n == 0: return 0.0  # noqa: E701
    joint: dict[tuple[int, int], int] = {}; ce: dict[int, int] = {}; cc: dict[int, int] = {}  # noqa: E702,E501
    for e_b, c_b in records:
        ei, ci = int(e_b), int(c_b); joint[(ei, ci)] = joint.get((ei, ci), 0) + 1  # noqa: E702
        ce[ei], cc[ci] = ce.get(ei, 0) + 1, cc.get(ci, 0) + 1
    return max(0.0, sum((cnt / n) * math.log((cnt * n) / (ce[e] * cc[c])) for (e, c), cnt in joint.items()))  # noqa: E501


def nis_joseph_variance_update(
    prior_var: float, h_sens: float, obs_noise_var: float,
    innovation_sq: float | None = None, adapt_rate: float = 0.12,
) -> float:
    """Strictly-positive Joseph-form posterior variance with bounded NIS inflation in [1, 12]."""
    p, h, r0 = max(float(prior_var), 1e-12), float(h_sens), max(float(obs_noise_var), 1e-12)
    scale = min(12.0, max(1.0, 1.0 + float(adapt_rate) * max(0.0, max(0.0, float(innovation_sq)) / (h * h * p + r0) - 1.0))) if innovation_sq is not None else 1.0  # noqa: E501
    r_eff = r0 * scale
    k_g = (p * h) / (h * h * p + r_eff)
    return max(1e-15, ((1.0 - k_g * h) ** 2) * p + (k_g * k_g) * r_eff)
