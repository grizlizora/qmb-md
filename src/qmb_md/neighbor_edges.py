"""Differentiable CSR sparse neighbor edge builder wired to Rust O(N) triclinic cell-list."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from qmb_md.contracts import AtomState
from qmb_md.rust_bridge import build_pbc_neighbors_csr

_OPEN_TRIU: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _open_triu(n: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (n, dev)
    if key not in _OPEN_TRIU:
        ij = torch.triu_indices(n, n, offset=1, device=dev)
        _OPEN_TRIU[key] = (ij[0], ij[1])
    return _OPEN_TRIU[key]


def soft_min(x: torch.Tensor, cap: float, beta: float = 12.0) -> torch.Tensor:
    """C^inf smooth upper cap replacing torch.clamp(x, max=cap) with zero C^0 kink."""
    return cap - F.softplus(beta * (cap - x)) / beta


def build_differentiable_csr_edges(
    state: AtomState, r_cap: float, *, force_python: bool = False, undirected: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build O(N*z) sparse neighbor edges via Rust triclinic cell-list with exact autograd disp."""
    dev, dtype, n = state.positions.device, state.positions.dtype, state.n_atoms
    if not any(state.pbc) and not force_python and n <= 96:
        if n <= 1:
            z = torch.zeros(0, device=dev, dtype=torch.int64)
            return z, z, torch.zeros((0, 3), device=dev, dtype=dtype)
        u, v = _open_triu(n, dev)
        raw = state.positions.index_select(0, v) - state.positions.index_select(0, u)
        with torch.no_grad():
            m = (raw.detach() * raw.detach()).sum(dim=-1) <= (float(r_cap) * float(r_cap))
        u, v, raw = u[m], v[m], raw[m]
        if undirected:
            return u, v, raw
        return torch.cat([u, v]), torch.cat([v, u]), torch.cat([raw, -raw])
    pos_np = state.positions.detach().cpu().numpy().astype(np.float64)
    cell_np = (
        state.cell.detach().cpu().numpy().astype(np.float64) if state.cell is not None else None
    )
    indptr, indices, disp_np, _ = build_pbc_neighbors_csr(
        pos_np, cell_np, state.pbc, r_cap, force_python=force_python
    )
    src_np = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr).astype(np.int64))
    dst_np = indices.astype(np.int64)
    if undirected and dst_np.size > 0:
        m_np = src_np < dst_np
        src_np, dst_np, disp_np = src_np[m_np], dst_np[m_np], disp_np[m_np]
    src = torch.from_numpy(src_np).to(dev)
    dst = torch.from_numpy(dst_np).to(dev)
    if dst.numel() == 0:
        return src, dst, torch.zeros((0, 3), device=dev, dtype=dtype)
    raw = state.positions.index_select(0, dst) - state.positions.index_select(0, src)
    if state.cell is not None and any(state.pbc):
        disp_t = torch.from_numpy(disp_np).to(device=dev, dtype=dtype)
        if state.cell.requires_grad:
            c = state.cell.to(device=dev, dtype=dtype)
            n_img = torch.round((raw.detach() - disp_t) @ torch.linalg.inv(c.detach())).detach()
            return src, dst, raw - n_img @ c
        return src, dst, raw - (raw.detach() - disp_t)
    return src, dst, raw


def edge_distances_4d(
    state: AtomState, src: torch.Tensor, dst: torch.Tensor, disp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (r2, r) including exact 4D w-axis separation r^2 = |disp|^2 + (w_j - w_i)^2."""
    r2 = (disp * disp).sum(dim=-1)
    if state.w_coords is not None and src.numel() > 0:
        dw = state.w_coords[dst] - state.w_coords[src]
        r2 = r2 + dw * dw
    return r2, torch.sqrt(r2 + 1e-18)
