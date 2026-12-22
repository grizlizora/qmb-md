"""Physical unit conversions, atomic parameters, and C^2 quintic switching helpers."""

from __future__ import annotations

import torch

from qmb_md.periodic_table import (
    ATOMIC_MASS_AMU,
    C6_EV_ANG6,
    COVALENT_RADIUS_ANG,
    ELECTRONEGATIVITY_EV,
    HARDNESS_EV,
    POLARIZABILITY_ANG3,
)

EV_PER_KCAL: float = 0.0433641153087705
KCAL_PER_EV: float = 1.0 / EV_PER_KCAL
KB_EV_PER_K: float = 8.617333262145e-5
KE_EV_ANG: float = 14.39964547842567  # e^2 / (4 * pi * eps_0) in eV * Angstrom
AMU_TO_EV_FS2_ANG2: float = 103.64269574711572
HBAR_EV_FS: float = 0.6582119569

__all__ = [
    "AMU_TO_EV_FS2_ANG2", "ATOMIC_MASS_AMU", "C6_EV_ANG6", "COVALENT_RADIUS_ANG",
    "ELECTRONEGATIVITY_EV", "EV_PER_KCAL", "HARDNESS_EV", "HBAR_EV_FS", "KB_EV_PER_K",
    "KCAL_PER_EV", "KE_EV_ANG", "POLARIZABILITY_ANG3", "lookup_species_tensor",
    "minimum_image_disp", "pbc_min_half_length", "quintic_band", "quintic_cutoff",
]


_LUT_CACHE: dict[tuple[int, float, torch.device, torch.dtype], torch.Tensor] = {}


def lookup_species_tensor(
    species: torch.Tensor, table: dict[int, float], default: float, dtype: torch.dtype
) -> torch.Tensor:
    """Vectorized C++ tensor LUT mapping atomic numbers [N] to physical parameters (zero loops)."""
    key = (id(table), float(default), species.device, dtype)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        vals = [table.get(z, default) for z in range(119)]
        lut = torch.tensor(vals, device=species.device, dtype=dtype)
        _LUT_CACHE[key] = lut
    return lut[species.clamp(0, 118)]


def quintic_cutoff(r: torch.Tensor, r_cut: torch.Tensor | float) -> torch.Tensor:
    """Exact C^2-smooth quintic switching envelope f(r_c)=f'(r_c)=f''(r_c)=0."""
    u = torch.clamp(r / r_cut, min=0.0, max=1.0)
    return 1.0 - (u * u * u) * (10.0 + u * (-15.0 + 6.0 * u))


def quintic_band(r: torch.Tensor, r_in: float, r_out: float) -> torch.Tensor:
    """C^2-smooth band switch: 1 for r <= r_in, 0 for r >= r_out."""
    u = torch.clamp((r - r_in) / max(1e-6, r_out - r_in), min=0.0, max=1.0)
    return 1.0 - (u * u * u) * (10.0 + u * (-15.0 + 6.0 * u))


def minimum_image_disp(
    pos: torch.Tensor, cell: torch.Tensor | None, pbc: tuple[bool, bool, bool]
) -> torch.Tensor:
    """Differentiable pairwise displacement r_j - r_i [N, N, 3] with triclinic PBC MIC."""
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)
    if cell is None or not any(pbc):
        return diff
    c = cell.to(dtype=pos.dtype, device=pos.device)
    mask = torch.tensor(pbc, device=pos.device, dtype=pos.dtype)
    return diff - (torch.round(diff @ torch.linalg.inv(c)) * mask).detach() @ c


def pbc_min_half_length(cell: torch.Tensor | None, pbc: tuple[bool, bool, bool]) -> float | None:
    """Return 0.49 * min perpendicular lattice thickness for smooth periodic cutoffs (K7)."""
    if cell is None or not any(pbc):
        return None
    inv_norms = torch.linalg.norm(torch.linalg.inv(cell.detach().to(torch.float64)), dim=0)
    return 0.49 * min(1.0 / float(inv_norms[k].item()) for k in range(3) if pbc[k])
