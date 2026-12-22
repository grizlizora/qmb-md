"""Streaming liquid-water observables: RDF g(r), density, Yeh-Hummer D_inf & dH_vap (Gate 3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from qmb_md.barostat import AMU_ANG3_TO_G_CM3
from qmb_md.contracts import KB_EV_PER_K, KCAL_PER_EV

KB_SI: float = 1.380649e-23
YEH_HUMMER_XI: float = 2.837297
ANG2_PER_FS_TO_M2_PER_S: float = 1e-5


@dataclass(frozen=True)
class LiquidObservablesReport:
    """Summary of Gate 3 liquid-water structural, dynamical & thermodynamic observables."""

    r_oo_ang: list[float]
    g_oo: list[float]
    r_oo_first_peak_ang: float
    g_oo_first_peak: float
    density_g_cm3: float
    d_pbc_m2_s: float
    d_inf_m2_s: float
    dh_vap_kcal_mol: float


def compute_rdf(
    pos_frames: list[torch.Tensor], species: torch.Tensor,
    cell_frames: list[torch.Tensor], pbc: tuple[bool, bool, bool],
    z_a: int, z_b: int, *, r_max: float = 6.0, n_bins: int = 60,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triclinic-MIC normalized radial distribution function g_{ab}(r) (ideal gas -> 1.0)."""
    if not pos_frames or len(pos_frames) != len(cell_frames):
        raise ValueError("pos_frames and cell_frames must be non-empty and same length")
    idx_a = torch.nonzero(species == z_a, as_tuple=False).reshape(-1)
    idx_b = torch.nonzero(species == z_b, as_tuple=False).reshape(-1)
    na, nb = int(idx_a.numel()), int(idx_b.numel())
    if na == 0 or nb == 0:
        raise ValueError(f"No atoms found for species ({z_a}, {z_b})")
    dev = pos_frames[0].device
    edges = torch.linspace(0.0, float(r_max), n_bins + 1, device=dev, dtype=torch.float64)
    dr = float(r_max) / float(n_bins)
    hist = torch.zeros(n_bins, device=dev, dtype=torch.float64)
    vol_sum = 0.0
    same = z_a == z_b
    for pos, cell in zip(pos_frames, cell_frames, strict=True):
        p64, c64 = pos.detach().to(torch.float64), cell.detach().to(torch.float64)
        vol_sum += float(torch.abs(torch.linalg.det(c64)).clamp_min(1e-9).item())
        diff = p64[idx_b].unsqueeze(0) - p64[idx_a].unsqueeze(1)
        if any(pbc):
            mask = torch.tensor(pbc, device=dev, dtype=torch.float64)
            diff = diff - (torch.round(diff @ torch.linalg.inv(c64)) * mask) @ c64
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-18)
        dist = dist[~torch.eye(na, device=dev, dtype=torch.bool)] if same else dist.reshape(-1)
        valid = dist[(dist > 1e-6) & (dist < r_max)]
        if valid.numel() > 0:
            bins = torch.floor(valid / dr).to(torch.int64).clamp(0, n_bins - 1)
            hist.index_add_(0, bins, torch.ones_like(valid))
    vol_avg = vol_sum / float(len(pos_frames))
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho_b = float(nb - (1 if same else 0)) / vol_avg
    norm = float(len(pos_frames)) * float(na) * rho_b * shell_vol
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist / norm.clamp_min(1e-18)


def running_density_g_cm3(masses_amu: torch.Tensor, cell_frames: list[torch.Tensor]) -> float:
    """Mean liquid mass density <rho> across trajectory frames in g/cm^3."""
    m_tot = float(masses_amu.sum().item())
    rhos = [
        m_tot * AMU_ANG3_TO_G_CM3 / float(torch.abs(torch.linalg.det(c.detach())).clamp_min(1e-9))
        for c in cell_frames
    ]
    return sum(rhos) / float(max(1, len(rhos)))


def self_diffusion_yeh_hummer(
    unwrapped_frames: list[torch.Tensor], dt_frame_fs: float, box_len_ang: float,
    temperature_k: float, *, viscosity_pa_s: float = 8.9e-4,
) -> tuple[float, float]:
    """Compute unwrapped MSD D_PBC and Yeh-Hummer D_inf = D_PBC + xi*kT/(6*pi*eta*L) [m^2/s]."""
    if len(unwrapped_frames) < 2:
        raise ValueError("Need at least 2 unwrapped frames for MSD diffusion")
    traj = torch.stack([f.detach().to(torch.float64) for f in unwrapped_frames], dim=0)
    n_t = traj.shape[0]
    max_lag = max(1, n_t // 2)
    lags, msds = [], []
    for lag in range(1, max_lag + 1):
        d = traj[lag:] - traj[:-lag]
        lags.append(float(lag) * float(dt_frame_fs))
        msds.append(float((d * d).sum(dim=-1).mean().item()))
    if len(lags) == 1:
        slope = msds[0] / max(1e-9, lags[0])
    else:
        t_t = torch.tensor(lags, dtype=torch.float64)
        m_t = torch.tensor(msds, dtype=torch.float64)
        dt_c = t_t - t_t.mean()
        slope = float((dt_c * (m_t - m_t.mean())).sum() / (dt_c * dt_c).sum().clamp_min(1e-18))
    d_pbc = max(0.0, slope / 6.0) * ANG2_PER_FS_TO_M2_PER_S
    l_m = max(1e-12, float(box_len_ang) * 1e-10)
    delta_yh = (YEH_HUMMER_XI * KB_SI * float(temperature_k)) / (
        6.0 * math.pi * max(1e-9, float(viscosity_pa_s)) * l_m
    )
    return d_pbc, d_pbc + delta_yh


def enthalpy_of_vaporization_kcal(
    e_liq_ev: float, n_mol: int, e_gas_ev: float, temperature_k: float
) -> float:
    """Exact enthalpy of vaporization dH_vap = E_gas - E_liq/N_mol + k_B T in kcal/mol."""
    dh_ev = float(e_gas_ev) - float(e_liq_ev) / float(max(1, n_mol)) + KB_EV_PER_K * temperature_k
    return dh_ev * KCAL_PER_EV
