"""3D PME-FFT influence functions, Euler B-spline modulus & FFT grid helpers (SPLIT-FIRST)."""

from __future__ import annotations

import math

import torch

from qmb_md.contracts import KE_EV_ANG

_InfKey = tuple[bytes, tuple[int, int, int], float, str, str]
_INFLUENCE_CACHE: dict[_InfKey, torch.Tensor] = {}
_GRID_CACHE: dict[
    tuple[tuple[int, int, int], torch.device, torch.dtype],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def smooth_fft_dim(n_min: int) -> int:
    """Smallest 2-3-5 smooth integer >= max(12, n_min) for fast PocketFFT."""
    n = max(12, int(n_min))
    while True:
        x = n
        for p in (2, 3, 5):
            while x % p == 0:
                x //= p
        if x == 1:
            return n
        n += 1


def euler_b2(dims: tuple[int, int, int], dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    """Exact squared modulus |b_4(m)|^2 for 4th-order cubic cardinal B-splines."""
    mx, my, mz = dims
    fx = torch.fft.fftfreq(mx, d=1.0 / mx, device=dev, dtype=dt)
    fy = torch.fft.fftfreq(my, d=1.0 / my, device=dev, dtype=dt)
    fz = torch.fft.rfftfreq(mz, d=1.0 / mz, device=dev, dtype=dt)
    bx = (2.0 + torch.cos(2.0 * math.pi * fx / mx)) / 3.0
    by = (2.0 + torch.cos(2.0 * math.pi * fy / my)) / 3.0
    bz = (2.0 + torch.cos(2.0 * math.pi * fz / mz)) / 3.0
    return (bx[:, None, None] * by[None, :, None] * bz[None, None, :]) ** 2


def pme_influence(cell: torch.Tensor, dims: tuple[int, int, int], alpha: float) -> torch.Tensor:
    """Cached Bochner-PSD periodic Ewald reciprocal influence G(k) / |b_4(k)|^2."""
    use_cache = not cell.requires_grad
    key = (
        cell.detach().cpu().numpy().tobytes(), dims, round(alpha, 10),
        str(cell.device), str(cell.dtype),
    )
    if use_cache:
        cached = _INFLUENCE_CACHE.get(key)
        if cached is not None:
            return cached
    dev, dt = cell.device, cell.dtype
    mx, my, mz = dims
    g_key = (dims, dev, dt)
    grid = _GRID_CACHE.get(g_key)
    if grid is None:
        fx = torch.fft.fftfreq(mx, d=1.0 / mx, device=dev, dtype=dt)
        fy = torch.fft.fftfreq(my, d=1.0 / my, device=dev, dtype=dt)
        fz = torch.fft.rfftfreq(mz, d=1.0 / mz, device=dev, dtype=dt)
        gx, gy, gz = torch.meshgrid(fx, fy, fz, indexing="ij")
        grid = (gx, gy, gz, euler_b2(dims, dev, dt))
        _GRID_CACHE[g_key] = grid
        while len(_GRID_CACHE) > 16:
            del _GRID_CACHE[next(iter(_GRID_CACHE))]
    gx, gy, gz, b2 = grid
    vol = torch.abs(torch.linalg.det(cell)).clamp_min(1e-9)
    b_mat = 2.0 * math.pi * torch.linalg.inv(cell).T
    k_vec = gx[..., None] * b_mat[0] + gy[..., None] * b_mat[1] + gz[..., None] * b_mat[2]
    k2 = (k_vec * k_vec).sum(dim=-1)
    g = torch.zeros_like(k2)
    nz = k2 > 1e-18
    pref = KE_EV_ANG * (4.0 * math.pi / vol) * float(mx * my * mz)
    g[nz] = pref * torch.exp(-k2[nz] / (4.0 * alpha * alpha)) / (k2[nz] * b2[nz])
    if use_cache:
        _INFLUENCE_CACHE[key] = g
        while len(_INFLUENCE_CACHE) > 16:
            del _INFLUENCE_CACHE[next(iter(_INFLUENCE_CACHE))]
    return g


def open_hockney_influence(
    dims: tuple[int, int, int], h_v: torch.Tensor, alpha: float,
    dev: torch.device, dt: torch.dtype,
) -> tuple[torch.Tensor, float]:
    """2x zero-padded Hockney-Eastwood Green's function for isolated erf(alpha*r)/r."""
    ax = [
        torch.minimum(a := torch.arange(m, device=dev, dtype=dt), m - a) * h_v[i]
        for i, m in enumerate(dims)
    ]
    rr = torch.sqrt(
        ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2
    )
    j_self = KE_EV_ANG * 2.0 * alpha / math.sqrt(math.pi)
    g_r = torch.where(rr > 1e-12, KE_EV_ANG * torch.erf(alpha * rr) / rr.clamp_min(1e-12), j_self)
    return torch.fft.rfftn(g_r).real / euler_b2(dims, dev, dt), j_self
