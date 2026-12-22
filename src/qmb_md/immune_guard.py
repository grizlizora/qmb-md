"""Thymus Immune Self-Manifold Guard over 16D O(3)-invariant M13 descriptors (W3, L2)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AtomState


@PUZZLE_REGISTRY.register("qarzite_governors", "thymus_immune_guard")
class ThymusImmuneGuard(nn.Module):
    """Conservative self-manifold uncertainty u(x) & C^inf soft-wall U_immune(x) on inv16."""

    proto_mean: torch.Tensor
    proto_inv_std: torch.Tensor
    tau_self_buf: torch.Tensor
    _fitted_buf: torch.Tensor

    def __init__(
        self, *, dim: int = 16, tau_self: float = 2.5, lambda_imm: float = 0.02, beta: float = 4.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.lambda_imm = float(lambda_imm)
        self.beta = float(beta)
        self.register_buffer("proto_mean", torch.zeros(self.dim, dtype=torch.float64))
        self.register_buffer("proto_inv_std", torch.ones(self.dim, dtype=torch.float64))
        self.register_buffer("tau_self_buf", torch.tensor(float(tau_self), dtype=torch.float64))
        self.register_buffer("_fitted_buf", torch.tensor(False, dtype=torch.bool))

    @property
    def tau_self(self) -> float: return float(self.tau_self_buf.item())  # noqa: E701

    @tau_self.setter
    def tau_self(self, val: float) -> None: self.tau_self_buf.fill_(float(val))  # noqa: E701

    @property
    def _fitted(self) -> bool: return bool(self._fitted_buf.item())  # noqa: E701

    @_fitted.setter
    def _fitted(self, val: bool) -> None: self._fitted_buf.fill_(bool(val))  # noqa: E701

    def fit_descriptors(self, descriptors: torch.Tensor, *, tau_quantile: float = 0.98) -> float:
        """Fit self-manifold prototype mean, inverse scale, and threshold on valid inv16 samples."""
        if descriptors.ndim != 2 or descriptors.shape[1] != self.dim:
            raise ValueError(f"Expected descriptors [M, {self.dim}], got {descriptors.shape}")
        x = descriptors.detach().to(torch.float64)
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False).clamp_min(0.05)
        self.proto_mean.copy_(mean.to(self.proto_mean.device))
        self.proto_inv_std.copy_((1.0 / std).to(self.proto_inv_std.device))
        self._fitted = True
        u_vals = self.atom_uncertainty(x.to(self.proto_mean.device))
        q = float(torch.quantile(u_vals, min(0.999, max(0.5, tau_quantile))).item())
        self.tau_self = max(1.2, q * 1.15)
        return self.tau_self

    def fit_from_states(self, states: list[AtomState], potential: nn.Module) -> float:
        """Extract inv16 descriptors across reference states and fit the immune self-manifold."""
        feats = []
        with torch.no_grad():
            for st in states:
                sr = potential.short_range(st.to_fp64_safe())  # type: ignore[operator]
                feats.append(sr.inv16.detach())
        return self.fit_descriptors(torch.cat(feats, dim=0))

    def atom_uncertainty(self, inv16: torch.Tensor) -> torch.Tensor:
        """C^inf smooth O(3)-invariant per-atom structural Mahalanobis distance u_i(x) >= 0."""
        mean = self.proto_mean.to(device=inv16.device, dtype=inv16.dtype)
        inv_s = self.proto_inv_std.to(device=inv16.device, dtype=inv16.dtype)
        z = (inv16 - mean) * inv_s
        eps = 1e-4
        return torch.sqrt((z * z).mean(dim=-1) + eps * eps) - eps

    def system_uncertainty(self, inv16: torch.Tensor) -> float:
        """Return live worst-atom structural uncertainty u_sys(x) for QARZITE radius governor."""
        return float(self.atom_uncertainty(inv16).detach().max().item())

    def soft_wall_energy(self, inv16: torch.Tensor) -> torch.Tensor:
        """Conservative C^inf soft-wall U_immune(x) = lambda * sum softplus(u_i - tau_self)^2."""
        if not self._fitted:
            return torch.zeros((), device=inv16.device, dtype=inv16.dtype)
        u = self.atom_uncertainty(inv16)
        excess = F.softplus(self.beta * (u - self.tau_self)) / self.beta
        return self.lambda_imm * (excess * excess).sum()
