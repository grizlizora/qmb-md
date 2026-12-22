"""Diversity Anchor Replay Buffer & exact nullspace gradient projection."""

from __future__ import annotations

import hashlib

import torch

from qmb_md.spectral_guards import qr_project_weighted


def module_sha256(weight: torch.Tensor, bias: torch.Tensor | None) -> str:
    """Deterministic SHA-256 of frozen base weights/bias."""
    h = hashlib.sha256()
    for t in (weight, bias):
        if t is not None:
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def project_nullspace_grad(
    g_b: torch.Tensor, h_anc: torch.Tensor, mu: float | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project gradient into anchor nullspace (exact SVD/DGKS when R > N, Tikhonov else)."""
    hf, gf = h_anc.detach().to(torch.float64), g_b.detach().to(torch.float64)
    n, r = hf.size(0), gf.size(0)
    if n < r:
        if weights is not None:
            w = weights.detach().to(device=hf.device, dtype=torch.float64).reshape(-1)
            if w.numel() == r:
                w_pos = w.clamp_min(1e-12)
                proj = gf - qr_project_weighted(hf.T / w_pos.unsqueeze(-1), gf, weights=w_pos, tol=1e-12)  # noqa: E501
                return proj.to(g_b.dtype)
            if w.numel() == n:
                hw = hf * torch.sqrt(w.clamp_min(0.0)).unsqueeze(-1)
                return (gf - qr_project_weighted(hw.T, gf, tol=1e-12)).to(g_b.dtype)
            raise ValueError("weights must match anchor count n or feature dim r")
        _, s_vals, vh = torch.linalg.svd(hf, full_matrices=False)
        s_max = float(s_vals.max().item()) if s_vals.numel() > 0 else 0.0
        s_min = float(s_vals.min().item()) if s_vals.numel() > 0 else 0.0
        if s_max > 0.0 and (s_max / max(s_min, 1e-30)) > 1e6:
            return (gf - qr_project_weighted(hf.T, gf, tol=1e-12)).to(g_b.dtype)
        v_row = vh[s_vals > (1e-12 * s_vals.max().clamp_min(1e-15))]
        proj_svd: torch.Tensor = gf - v_row.T @ (v_row @ gf)
        return proj_svd.to(g_b.dtype)
    mu_eff = (0.5 / max(1, n)) if mu is None else float(mu)
    scale = (hf.square().sum() / float(max(1, r))).clamp_min(1e-12)
    if weights is not None:
        w = weights.detach().to(device=hf.device, dtype=torch.float64).reshape(-1)
        if w.numel() == n:
            gram = torch.eye(r, device=hf.device, dtype=torch.float64) + (mu_eff / scale) * (hf.T @ (w.clamp_min(0.0).unsqueeze(-1) * hf))  # noqa: E501
        elif w.numel() == r:
            gram = torch.diag(w.clamp_min(1e-12)) + (mu_eff / scale) * (hf.T @ hf)
        else:
            raise ValueError("weights must match anchor count n or feature dim r")
    else:
        gram = torch.eye(r, device=hf.device, dtype=torch.float64) + (mu_eff / scale) * (hf.T @ hf)
    solved: torch.Tensor = torch.linalg.solve(gram, gf)
    return solved.to(g_b.dtype)


class AnchorBuffer:
    """Bounded diversity replay buffer evicting closest redundant pair."""

    def __init__(self, max_size: int = 16) -> None:
        self.max_size = max(1, int(max_size))
        self.x: torch.Tensor | None = None
        self.target: torch.Tensor | None = None

    def _evict_closest(
        self, x: torch.Tensor, t: torch.Tensor, cap: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        while x.size(0) > cap:
            dmat = torch.cdist(x.to(torch.float64), x.to(torch.float64))
            dmat.fill_diagonal_(float("inf"))
            i, j = divmod(int(dmat.argmin().item()), x.size(0))
            keep = torch.arange(x.size(0), device=x.device) != min(i, j)
            x, t = x[keep], t[keep]
        return x, t

    def record(self, x: torch.Tensor, target: torch.Tensor, max_size: int | None = None) -> None:
        if x.size(0) == 0 or target.size(0) == 0:
            return
        cap = max(1, int(max_size)) if max_size is not None else self.max_size
        self.max_size = cap
        xd, td = x.detach().clone(), target.detach().clone()
        if self.x is None or self.target is None:
            self.x, self.target = self._evict_closest(xd, td, cap)
            return
        cat_x = torch.cat([self.x.to(xd.device, xd.dtype), xd], dim=0)
        cat_t = torch.cat([self.target.to(td.device, td.dtype), td], dim=0)
        self.x, self.target = self._evict_closest(cat_x, cat_t, cap)

    def gather(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.x is None or self.target is None:
            return None
        return self.x.to(device, dtype), self.target.to(device, dtype)
