"""Time-reversible Kolafa ASPC polarization predictor with automatic safety reset (W6-2)."""

from __future__ import annotations

import torch

_KOLAFA_B: dict[int, tuple[float, ...]] = {
    1: (1.0,),
    2: (2.0, -1.0),
    3: (2.5, -2.0, 0.5),
    4: (2.8, -2.8, 1.2, -0.2),
}


class ASPCPredictor:
    """Per-subsystem Kolafa ASPC predictor (k <= 4) for coupled SQE + Thole PCG warm-starts."""

    def __init__(self, max_order: int = 4, max_disp_ang: float = 0.5) -> None:
        self.max_order = max(1, min(4, int(max_order)))
        self.max_disp_ang = max(1e-3, float(max_disp_ang))
        self._slots: dict[tuple[int, int], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

    def reset(self) -> None:
        self._slots.clear()

    @property
    def history_len(self) -> int:
        return max((len(s[1]) for s in self._slots.values()), default=0)

    def predict(
        self, positions: torch.Tensor, expected_dim: int | None = None
    ) -> torch.Tensor | None:
        """Return Kolafa time-reversible extrapolated x0 or None on topology/jump reset."""
        p_cur = positions.detach()
        n = int(p_cur.shape[0])
        if expected_dim is None:
            cand = [k for k in self._slots if k[0] == n]
            if not cand:
                return None
            key = cand[-1]
        else:
            key = (n, int(expected_dim))
        slot = self._slots.get(key)
        if slot is None or not slot[1]:
            return None
        pos_h, sol_h = slot
        p_last, x_last = pos_h[-1], sol_h[-1]
        if p_cur.shape != p_last.shape or p_cur.device != p_last.device:
            self._slots.pop(key, None)
            return None
        max_move = float((p_cur - p_last).norm(dim=-1).max().item()) if n > 0 else 0.0
        if max_move > self.max_disp_ang:
            self._slots.pop(key, None)
            return None
        k = len(sol_h)
        coeffs = _KOLAFA_B[k]
        x0 = torch.zeros_like(x_last)
        for m, b_m in enumerate(coeffs):
            x0.add_(sol_h[k - 1 - m], alpha=b_m)
        return x0

    def record(self, positions: torch.Tensor, x_sol: torch.Tensor) -> None:
        """Append detached FP64 clones of (positions, converged solution) into the ring buffer."""
        p_c = positions.detach().to(dtype=torch.float64).clone()
        x_c = x_sol.detach().to(dtype=torch.float64).clone()
        key = (int(p_c.shape[0]), int(x_c.numel()))
        if key not in self._slots:
            if len(self._slots) >= 4:
                self._slots.pop(next(iter(self._slots)))
            self._slots[key] = ([], [])
        pos_h, sol_h = self._slots[key]
        pos_h.append(p_c)
        sol_h.append(x_c)
        if len(sol_h) > self.max_order:
            del pos_h[:-self.max_order]
            del sol_h[:-self.max_order]
