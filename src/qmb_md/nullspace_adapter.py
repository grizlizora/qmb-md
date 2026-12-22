"""Nullspace ligand adaptation via CoWFastLinear + AnchorBuffer (Puzzle D)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md.cow_anchor import AnchorBuffer, module_sha256, project_nullspace_grad
from qmb_md.regime_gate import ImmuneRegimeGate

__all__ = [
    "AnchorBuffer", "CoWFastLinear", "ImmuneRegimeGate",
    "module_sha256", "project_nullspace_grad",
]


@PUZZLE_REGISTRY.register("quantum_bio_hybrids", "cow_nullspace_ligand_adapter")
class CoWFastLinear(nn.Module):
    """Frozen base + surprise-gated sticky nullspace fast-weight ligand delta."""

    def __init__(
        self, in_features: int, out_features: int, rank: int = 8,
        tau_gate: float = 0.15, scale: float = 1.0, seed: int = 42,
        *, use_smooth_gate: bool = False,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, dtype=torch.float64)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.tau_enter = max(1e-6, float(tau_gate))
        self.tau_exit, self.scale, self._active = 0.7 * self.tau_enter, float(scale), False
        self.use_smooth_gate = bool(use_smooth_gate)
        self.regime_gate = ImmuneRegimeGate(in_features)
        self._h_bias: torch.Tensor
        self._fast_a: torch.Tensor
        self.register_buffer("_h_bias", torch.linspace(-2.5, 2.5, rank, dtype=torch.float64))
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer(
            "_fast_a", torch.randn((in_features, rank), generator=gen, dtype=torch.float64) * 0.7
        )
        self.fast_b = nn.Parameter(torch.zeros((rank, out_features), dtype=torch.float64))
        self._anchor = AnchorBuffer(max_size=16)

    def record_anchor(self, x: torch.Tensor, target: torch.Tensor, max_size: int = 16) -> None:
        self._anchor.record(x, target, max_size=max_size)

    def fit_regime_boundary(self, support_x: torch.Tensor) -> bool:
        anc = self._anchor.gather(support_x.device, support_x.dtype)
        return self.regime_gate.fit_self_boundary(anc[0], support_x) if anc is not None else False

    def reset_gate(self) -> None:
        self._active = False

    def base_sha256(self) -> str:
        return module_sha256(self.base.weight, self.base.bias)

    def _hidden(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self._fast_a.to(device=x.device, dtype=x.dtype)
        u = pre + self._h_bias.to(device=x.device, dtype=x.dtype)
        return 0.4 * pre + 1.4 * (F.silu(u + 1.0) - 2.0 * F.silu(u) + F.silu(u - 1.0))

    def _eval_active(self, x: torch.Tensor) -> torch.Tensor:
        base_out: torch.Tensor = self.base(x)
        delta = self.scale * (self._hidden(x) @ self.fast_b)
        if self.use_smooth_gate and bool(self.regime_gate.active.item()):
            return base_out + self.regime_gate.alpha(x) * delta
        return base_out + delta

    def forward(self, x: torch.Tensor, surprise: float | None = None) -> torch.Tensor:
        """Apply frozen base + smooth C1 or sticky fast delta."""
        if self.use_smooth_gate and bool(self.regime_gate.active.item()):
            return self._eval_active(x)
        if surprise is not None:
            thr = self.tau_exit if self._active else self.tau_enter
            self._active = surprise > thr
        if not self._active:
            base_out: torch.Tensor = self.base(x)
            return base_out
        return self._eval_active(x)

    def guarded_adapt_step(
        self, x: torch.Tensor, target: torch.Tensor, surprise: float, lr: float = 0.08,
        max_anchor_drift: float = 1.05, mu_nullspace: float | None = 1e4,
    ) -> tuple[float, bool]:
        """Adapt fast_b strictly in bulk-water anchor nullspace with CoW Point-A rollback."""
        anc = self._anchor.gather(x.device, x.dtype)
        snap_gate = self.regime_gate.snapshot() if self.use_smooth_gate else None
        if self.use_smooth_gate and anc is not None and not bool(self.regime_gate.active.item()):
            self.regime_gate.fit_self_boundary(anc[0], x)
        with torch.no_grad():
            loss_a = float(F.mse_loss(self.forward(x, surprise), target).item())
            anc_a = float(F.mse_loss(self._eval_active(anc[0]), anc[1]).item()) if anc else None
            h_anc = self._hidden(anc[0]) if anc is not None else None
            lip = max(1.0, float(self._hidden(x).square().sum(dim=-1).mean().item()))
        gate_live = (self.use_smooth_gate and bool(self.regime_gate.active.item())) or self._active
        if not gate_live:
            return loss_a, False
        snap_b = self.fast_b.detach().clone()
        with torch.enable_grad():
            g_b = torch.autograd.grad(
                F.mse_loss(self.forward(x.detach(), surprise), target.detach()), self.fast_b
            )[0]
        if h_anc is not None:
            g_b = project_nullspace_grad(g_b, h_anc, mu=mu_nullspace)
        with torch.no_grad():
            self.fast_b.sub_((lr / lip) * g_b)
            loss_b = float(F.mse_loss(self.forward(x, surprise), target).item())
            anc_b = float(F.mse_loss(self._eval_active(anc[0]), anc[1]).item()) if anc else None
        drift = anc_a is not None and anc_b is not None and anc_b > max_anchor_drift * max(anc_a, 1e-8)  # noqa: E501
        if drift and anc_a is not None and anc_b is not None and anc is not None and torch.isfinite(torch.tensor(loss_b)):  # noqa: E501
            c_fac = 0.9 * max(0.0, (max_anchor_drift - 1.0) * max(anc_a, 1e-8)) / max(anc_b - anc_a, 1e-12)  # noqa: E501
            if 0.0 < c_fac < 1.0:
                with torch.no_grad():
                    self.fast_b.copy_(snap_b + c_fac * (self.fast_b - snap_b))
                    loss_b = float(F.mse_loss(self.forward(x, surprise), target).item())
                    anc_b = float(F.mse_loss(self._eval_active(anc[0]), anc[1]).item())
                drift = anc_b > max_anchor_drift * max(anc_a, 1e-8)
        if not torch.isfinite(torch.tensor(loss_b)) or loss_b >= loss_a or drift:
            with torch.no_grad():
                self.fast_b.copy_(snap_b)
                if snap_gate is not None:
                    self.regime_gate.restore(snap_gate)
            return loss_a, True
        return loss_b, False
