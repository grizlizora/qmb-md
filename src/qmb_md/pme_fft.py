"""Exact O(N log N) 4th-order B-spline 3D PME-FFT (translation-invariant PBC & open)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md.contracts import KE_EV_ANG
from qmb_md.pme_kernels import open_hockney_influence, pme_influence, smooth_fft_dim

_OFF_CACHE: dict[torch.device, torch.Tensor] = {}


def _bspline4(t: torch.Tensor) -> torch.Tensor:
    """Exact C^2 cubic cardinal B-spline weights [N, 3, 4] for fractional offset t in [0, 1)."""
    om, t2, t3 = 1.0 - t, t * t, t * t * t
    w0 = (om * om * om) / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    return torch.stack([w0, w1, w2, t3 / 6.0], dim=-1)


def _bspline_spread_gather(
    u_frac: torch.Tensor, dims: tuple[int, int, int], periodic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flat 3D mesh indices [N, 64] & C^2 cubic B-spline weights [N, 64]."""
    dev, dt = u_frac.device, u_frac.dtype
    m_t = torch.tensor(dims, device=dev, dtype=dt)
    u = (u_frac - torch.floor(u_frac)) * m_t if periodic else u_frac
    g0 = torch.floor(u).to(torch.int64)
    w = _bspline4(u - g0.to(dt))
    offs = _OFF_CACHE.get(dev)
    if offs is None:
        offs = torch.tensor([-1, 0, 1, 2], device=dev, dtype=torch.int64)
        _OFF_CACHE[dev] = offs
    mx, my, mz = dims
    ix, iy, iz = (g0[:, 0:1] + offs) % mx, (g0[:, 1:2] + offs) % my, (g0[:, 2:3] + offs) % mz
    flat = (ix[:, :, None, None] * my + iy[:, None, :, None]) * mz + iz[:, None, None, :]
    wt = w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]
    return flat.reshape(-1, 64), wt.reshape(-1, 64)


@dataclass(frozen=True)
class PMEBasis:
    """O(N log N) C^2 cubic B-spline 3D PME-FFT operator (Bochner-PSD, zero [N,N])."""

    dims: tuple[int, int, int]
    flat_idx: torch.Tensor
    flat_1d: torch.Tensor
    weights: torch.Tensor
    g_k: torch.Tensor
    j_self: float
    j_bg: torch.Tensor | None = None
    w_scale: torch.Tensor | None = None

    def apply_j(self, q: torch.Tensor) -> torch.Tensor:
        mx, my, mz = self.dims
        qs = q * self.w_scale if self.w_scale is not None else q
        mesh = torch.zeros(mx * my * mz, device=q.device, dtype=q.dtype)
        vals = (self.weights * qs.unsqueeze(-1)).reshape(-1)
        mesh = (
            mesh.index_add_(0, self.flat_1d, vals)
            if not torch.is_grad_enabled()
            else mesh.index_add(0, self.flat_1d, vals)
        )
        phi_m: torch.Tensor = torch.fft.irfftn(
            torch.fft.rfftn(mesh.reshape(mx, my, mz)) * self.g_k, s=self.dims
        ).reshape(-1)
        out: torch.Tensor = (phi_m.index_select(0, self.flat_1d).view(-1, 64) * self.weights).sum(dim=-1) - self.j_self * qs  # noqa: E501
        if self.j_bg is not None:
            out = out - self.j_bg * qs.sum()
        return out * self.w_scale if self.w_scale is not None else out

    def apply_j_into(
        self, q: torch.Tensor, mesh: torch.Tensor, out: torch.Tensor,
        w_d: torch.Tensor, gk_d: torch.Tensor, jbg: float,
        ws_d: torch.Tensor | None = None,
    ) -> None:
        """Zero-alloc detached PME operator writing directly into pre-allocated out buffer."""
        mx, my, mz = self.dims
        qs = q * ws_d if ws_d is not None else q
        mesh.zero_()
        mesh.index_add_(0, self.flat_1d, (w_d * qs.unsqueeze(-1)).reshape(-1))
        phi_m = torch.fft.irfftn(torch.fft.rfftn(mesh.view(mx, my, mz)) * gk_d, s=self.dims).reshape(-1)  # noqa: E501
        torch.sum(phi_m.index_select(0, self.flat_1d).view(-1, 64) * w_d, dim=-1, out=out)
        out.add_(qs, alpha=-self.j_self)
        if jbg != 0.0: out.add_(jbg * float(qs.sum().item()), alpha=-1.0)  # noqa: E701
        if ws_d is not None: out.mul_(ws_d)  # noqa: E701

    def energy_atoms(self, q: torch.Tensor) -> torch.Tensor:
        return 0.5 * q * self.apply_j(q)


def build_pme_basis(
    pos: torch.Tensor, cell: torch.Tensor, alpha: float, *, h_target: float = 0.85,
) -> PMEBasis:
    """Build exact translation-invariant periodic 3D B-spline PME-FFT basis."""
    c = cell.to(device=pos.device, dtype=pos.dtype)
    lens = torch.linalg.norm(c.detach(), dim=1)
    d3 = (
        smooth_fft_dim(math.ceil(float(lens[0].item()) / h_target)),
        smooth_fft_dim(math.ceil(float(lens[1].item()) / h_target)),
        smooth_fft_dim(math.ceil(float(lens[2].item()) / h_target)),
    )
    pos_rel = pos - pos.mean(dim=0, keepdim=True)
    flat_idx, weights = _bspline_spread_gather(pos_rel @ torch.linalg.inv(c), d3, periodic=True)
    j_self = KE_EV_ANG * 2.0 * alpha / math.sqrt(math.pi)
    vol = torch.abs(torch.linalg.det(c)).clamp_min(1e-9)
    j_bg = KE_EV_ANG * (math.pi / (alpha * alpha * vol))
    g_k = pme_influence(c, d3, alpha)
    return PMEBasis(d3, flat_idx, flat_idx.reshape(-1), weights, g_k, j_self, j_bg)


def build_open_pme_basis(
    pos: torch.Tensor, alpha: float, *, h_target: float = 0.95,
) -> PMEBasis:
    """Build 2x zero-padded translation-invariant Hockney-Eastwood 3D FFT (zero wrap)."""
    dev, dt = pos.device, pos.dtype
    pos_rel = pos - pos.mean(dim=0, keepdim=True)
    origin = torch.floor(pos_rel.detach().min(dim=0).values - 0.5)
    span = torch.ceil(pos_rel.detach().max(dim=0).values - origin + 0.5).clamp_min(2.0)
    mb = [max(8, math.ceil(float(span[k].item()) / h_target) + 4) for k in range(3)]
    dims = (smooth_fft_dim(2 * mb[0]), smooth_fft_dim(2 * mb[1]), smooth_fft_dim(2 * mb[2]))
    h_v = (span + 4.0 * h_target) / torch.tensor(mb, device=dev, dtype=dt)
    flat_idx, weights = _bspline_spread_gather((pos_rel - origin) / h_v + 2.0, dims, periodic=False)
    g_k, j_self = open_hockney_influence(dims, h_v, alpha, dev, dt)
    return PMEBasis(dims, flat_idx, flat_idx.reshape(-1), weights, g_k, j_self)
