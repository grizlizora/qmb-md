"""Marchenko-Pastur confounder detector, PAC-Bayes bound & 2-pass DGKS weighted QR."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md.contracts import check_finite

__all__ = [
    "ConfounderReport",
    "detect_residual_confounder",
    "pac_bayes_bound",
    "qr_orthonormalize_weighted",
    "qr_project_weighted",
]


@dataclass(frozen=True)
class ConfounderReport:
    """Spectral Marchenko-Pastur residual confounder diagnostic report."""

    detected: bool
    lambda_max: float
    lambda_plus_mp: float
    spike_ratio: float
    sigma_bulk_sq: float
    v0: torch.Tensor


def detect_residual_confounder(
    residuals: torch.Tensor, margin: float = 1.25
) -> ConfounderReport:
    """Detect low-rank structured confounders in centered residuals via MP spectral edge."""
    r = check_finite(residuals, "residuals").detach().to(torch.float64)
    if r.ndim != 2 or r.size(0) < 2 or r.size(1) < 2:
        raise ValueError("residuals must be a 2D tensor with shape (n >= 2, d >= 2)")
    n, d = int(r.size(0)), int(r.size(1))
    rc = r - r.mean(dim=0, keepdim=True)
    _, s_vals, vh = torch.linalg.svd(rc, full_matrices=False)
    s2 = s_vals.square()
    lam_max = float(s2[0].item()) / float(n)
    bulk_med = float(torch.median(s2[1:]).item()) / float(n) if s2.numel() > 1 else 0.0
    sigma_bulk_sq = bulk_med + 1e-12
    lam_plus = sigma_bulk_sq * ((1.0 + math.sqrt(float(d) / float(n))) ** 2)
    spike_ratio = lam_max / max(lam_plus, 1e-30)
    detected = lam_max > float(margin) * lam_plus
    return ConfounderReport(
        detected=detected,
        lambda_max=lam_max,
        lambda_plus_mp=lam_plus,
        spike_ratio=spike_ratio,
        sigma_bulk_sq=sigma_bulk_sq,
        v0=vh[0].detach().clone(),
    )


def pac_bayes_bound(
    emp_risk: float, kl_div: float, n_samples: int, delta: float = 0.05
) -> float:
    """McAllester PAC-Bayes generalization upper bound in FP64."""
    if not math.isfinite(emp_risk) or not math.isfinite(kl_div) or kl_div < 0.0:
        raise ValueError("emp_risk must be finite and kl_div must be finite and >= 0")
    if int(n_samples) < 1 or not (0.0 < float(delta) < 1.0):
        raise ValueError("n_samples must be >= 1 and delta must lie in (0, 1)")
    n = float(int(n_samples))
    pen = math.sqrt((float(kl_div) + math.log(2.0 * math.sqrt(n) / float(delta))) / (2.0 * n))
    return float(emp_risk) + pen


def _resolve_weights(
    m: int, weights: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    if weights is None:
        return torch.ones(m, device=device, dtype=torch.float64)
    w = check_finite(weights, "weights").detach().to(device=device, dtype=torch.float64).reshape(-1)
    if w.numel() != m or bool((w <= 0.0).any().item()):
        raise ValueError("weights must be a strictly positive 1D tensor matching basis rows")
    return w


def qr_orthonormalize_weighted(
    basis: torch.Tensor,
    weights: torch.Tensor | None = None,
    tol: float = 1e-10,
) -> torch.Tensor:
    """2-pass DGKS reorthogonalized MGS in positive diagonal metric W = diag(w)."""
    a = check_finite(basis, "basis").detach().to(torch.float64)
    if a.ndim != 2:
        raise ValueError("basis must be a 2D tensor of shape (m, k)")
    m, k = int(a.size(0)), int(a.size(1))
    w = _resolve_weights(m, weights, a.device)
    qs: list[torch.Tensor] = []
    for j in range(k):
        q = a[:, j].clone()
        n0 = float(torch.sqrt((w * q * q).sum().clamp_min(0.0)).item())
        if n0 <= 1e-30:
            continue
        for _ in range(2):
            for qi in qs:
                q = q - (w * qi * q).sum() * qi
        n1 = float(torch.sqrt((w * q * q).sum().clamp_min(0.0)).item())
        if n1 > float(tol) * n0:
            qs.append(q / n1)
    if not qs:
        return torch.zeros((m, 0), device=a.device, dtype=torch.float64)
    return torch.stack(qs, dim=1)


def qr_project_weighted(
    basis: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None = None,
    tol: float = 1e-10,
) -> torch.Tensor:
    """Project target onto span(basis) in positive diagonal metric W = diag(w) via 2-pass DGKS."""
    a = check_finite(basis, "basis").detach().to(torch.float64)
    y = check_finite(target, "target").detach().to(device=a.device, dtype=torch.float64)
    squeeze = y.ndim == 1
    y2 = y.unsqueeze(-1) if squeeze else y
    if y2.ndim != 2 or y2.size(0) != a.size(0):
        raise ValueError("target must have shape (m,) or (m, p) matching basis rows")
    w = _resolve_weights(int(a.size(0)), weights, a.device)
    q_mat = qr_orthonormalize_weighted(a, weights=w, tol=tol)
    if q_mat.size(1) == 0:
        out = torch.zeros_like(y2)
    else:
        coeffs = q_mat.T @ (w.unsqueeze(-1) * y2)
        out = q_mat @ coeffs
    res = out.squeeze(-1) if squeeze else out
    return res.to(target.dtype)
