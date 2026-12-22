"""Invariant-residual orthogonal duality & Gaussian entropy chain rule (W8-2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md import PUZZLE_REGISTRY


@dataclass(frozen=True)
class ResidualSpaceReport:
    d_total: int
    d_inv: int
    d_res: int
    h_total_nats: float
    h_inv_nats: float
    h_cond_nats: float
    chain_rule_error_nats: float
    leakage_norm: float


def _gauss_entropy(mat: torch.Tensor) -> float:
    d = int(mat.shape[0])
    if d == 0:
        return 0.0
    sym = 0.5 * (mat + mat.T)
    sign, logdet = torch.linalg.slogdet(sym)
    if float(sign.item()) <= 0.0:
        raise ValueError("Covariance matrix must be symmetric positive definite")
    return 0.5 * (d * math.log(2.0 * math.pi * math.e) + float(logdet.item()))


@PUZZLE_REGISTRY.register("quantum_bio_hybrids", "invariant_residual_duality")
class InvariantResidualDuality:
    """SVD orthogonal split delta = delta_inv + delta_res with exact entropy chain rule."""

    def __init__(self, constraint_matrix: torch.Tensor, svd_tol: float = 1e-10) -> None:
        a = constraint_matrix.detach().to(dtype=torch.float64)
        if a.ndim != 2 or a.shape[1] == 0:
            raise ValueError(f"Expected 2D constraint matrix (m, d), got {tuple(a.shape)}")
        _, s_vals, vh = torch.linalg.svd(a, full_matrices=True)
        s_scale = max(1.0, float(s_vals[0].item())) if s_vals.numel() > 0 else 1.0
        r = int((s_vals > float(svd_tol) * s_scale).sum().item())
        self.constraint_matrix: torch.Tensor = a
        self.d_total: int = int(a.shape[1])
        self.d_inv: int = r
        self.d_res: int = self.d_total - r
        self.v_inv: torch.Tensor = vh[:r].T.contiguous()
        self.v_res: torch.Tensor = vh[r:].T.contiguous()

    def decompose(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact orthogonal split (delta_inv, delta_res) for 1D (d,) or ND (..., d)."""
        d64 = delta.to(device=self.v_inv.device, dtype=torch.float64)
        if d64.shape[-1] != self.d_total:
            raise ValueError(f"Last dim must equal d_total={self.d_total}, got {d64.shape[-1]}")
        d_inv = torch.zeros_like(d64) if self.d_inv == 0 else (d64 @ self.v_inv) @ self.v_inv.T
        return d_inv, d64 - d_inv

    def entropy_budget(
        self,
        cov: torch.Tensor,
        delta_probe: torch.Tensor | None = None,
        jitter: float = 1e-12,
    ) -> ResidualSpaceReport:
        """Compute exact Gaussian entropy chain rule H(X) = H_inv + H(X|inv) via Schur."""
        dev = self.v_inv.device
        if not math.isfinite(float(jitter)) or float(jitter) < 0.0:
            raise ValueError(f"jitter must be finite and >= 0.0, got {jitter}")
        sig = cov.detach().to(device=dev, dtype=torch.float64)
        if sig.shape != (self.d_total, self.d_total) or not bool(torch.isfinite(sig).all().item()):
            raise ValueError(f"Expected finite cov ({self.d_total}, {self.d_total}), got {tuple(sig.shape)}")  # noqa: E501
        sig = 0.5 * (sig + sig.T) + float(jitter) * torch.eye(self.d_total, device=dev, dtype=torch.float64)  # noqa: E501
        h_total = _gauss_entropy(sig)
        if self.d_inv == 0:
            h_inv = 0.0
            h_cond = _gauss_entropy(self.v_res.T @ sig @ self.v_res)
        elif self.d_res == 0:
            h_inv = _gauss_entropy(self.v_inv.T @ sig @ self.v_inv)
            h_cond = 0.0
        else:
            sig_rr = self.v_inv.T @ sig @ self.v_inv
            sig_pp = self.v_res.T @ sig @ self.v_res
            sig_pr = self.v_res.T @ sig @ self.v_inv
            schur = sig_pp - sig_pr @ torch.linalg.solve(sig_rr, sig_pr.T)
            h_inv = _gauss_entropy(sig_rr)
            h_cond = _gauss_entropy(schur)
        if delta_probe is None:
            raw = torch.linspace(1.0, float(self.d_total), self.d_total, device=dev, dtype=torch.float64)  # noqa: E501
            probe = raw / torch.linalg.norm(raw).clamp_min(1e-12)
        else:
            probe = delta_probe.detach().to(device=dev, dtype=torch.float64)
        _, d_res_vec = self.decompose(probe)
        leak = (
            float(torch.linalg.norm(self.constraint_matrix @ d_res_vec).item())
            if d_res_vec.ndim == 1
            else float(torch.linalg.norm(d_res_vec @ self.constraint_matrix.T).item())
        )
        return ResidualSpaceReport(
            d_total=self.d_total,
            d_inv=self.d_inv,
            d_res=self.d_res,
            h_total_nats=h_total,
            h_inv_nats=h_inv,
            h_cond_nats=h_cond,
            chain_rule_error_nats=abs(h_total - (h_inv + h_cond)),
            leakage_norm=leak,
        )

    def sample_residual_perturbation(
        self, n_samples: int = 1, scale: float = 1e-2, seed: int = 2026,
    ) -> torch.Tensor:
        """Generate deterministic FP64 perturbations strictly inside ker(A)."""
        n = int(n_samples)
        if n < 0:
            raise ValueError(f"n_samples must be >= 0, got {n}")
        if self.d_res == 0 or n == 0:
            return torch.zeros((n, self.d_total), device=self.v_res.device, dtype=torch.float64)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn((n, self.d_res), generator=gen, dtype=torch.float64).to(self.v_res.device)
        return (z @ self.v_res.T) * float(scale)
