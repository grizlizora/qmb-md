"""Typed physical contracts, device dispatch, and multivector types (U5, K3, K12)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from qmb_md import constants as _c
from qmb_md.constants import ATOMIC_MASS_AMU, lookup_species_tensor
from qmb_md.periodic_table import mass_amu

AMU_TO_EV_FS2_ANG2, C6_EV_ANG6 = _c.AMU_TO_EV_FS2_ANG2, _c.C6_EV_ANG6
COVALENT_RADIUS_ANG, ELECTRONEGATIVITY_EV = _c.COVALENT_RADIUS_ANG, _c.ELECTRONEGATIVITY_EV
EV_PER_KCAL, HARDNESS_EV, HBAR_EV_FS = _c.EV_PER_KCAL, _c.HARDNESS_EV, _c.HBAR_EV_FS
KB_EV_PER_K, KCAL_PER_EV, KE_EV_ANG = _c.KB_EV_PER_K, _c.KCAL_PER_EV, _c.KE_EV_ANG
POLARIZABILITY_ANG3, minimum_image_disp, pbc_min_half_length = (
    _c.POLARIZABILITY_ANG3, _c.minimum_image_disp, _c.pbc_min_half_length,
)

__all__ = [
    "AMU_TO_EV_FS2_ANG2", "ATOMIC_MASS_AMU", "AtomState", "C6_EV_ANG6", "COVALENT_RADIUS_ANG",
    "ELECTRONEGATIVITY_EV", "EV_PER_KCAL", "HARDNESS_EV", "HBAR_EV_FS", "KB_EV_PER_K",
    "KCAL_PER_EV", "KE_EV_ANG", "Multivector13", "POLARIZABILITY_ANG3", "check_finite",
    "lookup_species_tensor", "minimum_image_disp", "pbc_min_half_length",
    "resolve_device", "seed_everything",
]


def check_finite(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(tensor).all().item()):
        raise FloatingPointError(f"Non-finite values detected in '{name}'")
    return tensor


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def resolve_device(preferred: str = "auto", *, require_fp64: bool = True) -> torch.device:
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    if not require_fp64 and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _of64(t: torch.Tensor | None, d: torch.device) -> torch.Tensor | None:
    return None if t is None else t.to(device=d).to(dtype=torch.float64)


def _odev(t: torch.Tensor | None, d: torch.device) -> torch.Tensor | None:
    return None if t is None else t.to(device=d)


@dataclass(frozen=True)
class AtomState:
    positions: torch.Tensor
    species: torch.Tensor
    charges: torch.Tensor | None = None
    cell: torch.Tensor | None = None
    pbc: tuple[bool, bool, bool] = (False, False, False)
    total_charge: float = 0.0
    velocities: torch.Tensor | None = None
    masses: torch.Tensor | None = None
    mol_ids: torch.Tensor | None = None
    bonds: torch.Tensor | None = None
    w_coords: torch.Tensor | None = None

    def __post_init__(self) -> None:
        n = self.positions.shape[0]
        if self.positions.ndim != 2 or self.positions.shape[1] != 3 or self.species.shape != (n,):
            raise ValueError(f"Invalid positions/species shape for N={n}")
        check_finite(self.positions, "positions")
        for opt, sh, nm in (
            (self.charges, (n,), "charges"), (self.velocities, (n, 3), "velocities"),
            (self.masses, (n,), "masses"), (self.cell, (3, 3), "cell"), (self.w_coords, (n,), "w"),
        ):
            if opt is not None:
                if tuple(opt.shape) != sh:
                    raise ValueError(f"{nm} must be {sh}, got {tuple(opt.shape)}")
                check_finite(opt, nm)
        if self.mol_ids is not None and self.mol_ids.shape != (n,):
            raise ValueError(f"mol_ids must be ({n},)")
        if self.bonds is not None and (self.bonds.ndim != 2 or self.bonds.shape[1] != 2):
            raise ValueError("bonds must have shape [B, 2]")

    @property
    def n_atoms(self) -> int: return int(self.positions.shape[0])

    def resolved_masses(self) -> torch.Tensor:
        if self.masses is not None:
            return self.masses.to(device=self.positions.device, dtype=self.positions.dtype)
        return mass_amu(self.species, self.positions.dtype)

    def with_positions(self, positions: torch.Tensor) -> AtomState: return replace(self, positions=positions)  # noqa: E501,E701
    def with_cell(self, positions: torch.Tensor, cell: torch.Tensor | None) -> AtomState: return replace(self, positions=positions, cell=cell)  # noqa: E501,E701
    def with_w_coords(self, w_coords: torch.Tensor | None) -> AtomState: return replace(self, w_coords=w_coords)  # noqa: E501,E701

    def to_fp64_safe(self) -> AtomState:
        d = self.positions.device
        opts = (self.charges, self.cell, self.velocities, self.masses, self.w_coords)
        devs = (self.species, self.mol_ids, self.bonds)
        if d.type != "mps" and self.positions.dtype == torch.float64 and all(t is None or (t.dtype == torch.float64 and t.device == d) for t in opts) and all(t is None or t.device == d for t in devs): return self  # noqa: E501,E701
        dev = resolve_device("auto", require_fp64=True) if d.type == "mps" else d
        return AtomState(
            self.positions.to(device=dev).to(dtype=torch.float64), self.species.to(device=dev),
            _of64(self.charges, dev), _of64(self.cell, dev), self.pbc, self.total_charge,
            _of64(self.velocities, dev), _of64(self.masses, dev),
            _odev(self.mol_ids, dev), _odev(self.bonds, dev), _of64(self.w_coords, dev),
        )


@dataclass(frozen=True)
class Multivector13:
    data: torch.Tensor
    def __post_init__(self) -> None:
        if self.data.shape[-1] != 13: raise ValueError(f"Multivector13 last dim != 13: {self.data.shape[-1]}")  # noqa: E501,E701
    @property
    def scalar(self) -> torch.Tensor: return self.data[..., 0:1]
    @property
    def vector(self) -> torch.Tensor: return self.data[..., 1:4]
    @property
    def bivector(self) -> torch.Tensor: return self.data[..., 4:7]
    @property
    def trivector(self) -> torch.Tensor: return self.data[..., 7:8]
    @property
    def quadrupole(self) -> torch.Tensor: return self.data[..., 8:13]
