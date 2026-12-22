"""Holographic 2D boundary reaction-field screen (AdS/CFT Kirkwood-Onsager, W6-1)."""

from __future__ import annotations

import math

import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md.constants import KE_EV_ANG
from qmb_md.contracts import AtomState
from qmb_md.gb_sasa import GBSASASolvation


@PUZZLE_REGISTRY.register("long_range_fields", "holographic_2d_reaction_field")
class HolographicReactionField(nn.Module):
    """Exact Kirkwood-Onsager l=0 Born + l=1 Onsager 2D boundary dielectric screen."""

    def __init__(
        self, eps_ext: float = 78.4, *, r_cav_ang: float | None = None,
        r_pad: float = 1.4, soft_beta: float = 4.0,
        k_wall: float = 0.0, r_wall_ang: float | None = None,
        mode: str = "single_sphere",
    ) -> None:
        super().__init__()
        if not math.isfinite(float(eps_ext)) or float(eps_ext) < 1.0:
            raise ValueError(f"eps_ext must be finite and >= 1.0, got {eps_ext}")
        if mode not in ("single_sphere", "gb_sasa"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'single_sphere' or 'gb_sasa'")
        self.eps_ext, self.mode = float(eps_ext), str(mode)
        self.r_cav_ang = None if r_cav_ang is None else max(0.5, float(r_cav_ang))
        self.r_pad = max(0.0, float(r_pad))
        self.soft_beta = max(0.5, float(soft_beta))
        self.k_wall = max(0.0, float(k_wall))
        self.r_wall_ang = r_wall_ang
        self.gb_sasa: GBSASASolvation | None = (
            GBSASASolvation(eps_ext=self.eps_ext) if self.mode == "gb_sasa" else None
        )

    @property
    def g0_born(self) -> float:
        return 1.0 - 1.0 / self.eps_ext

    @property
    def g1_onsager(self) -> float:
        return 2.0 * (self.eps_ext - 1.0) / (2.0 * self.eps_ext + 1.0)

    def cavity_geometry(self, state: AtomState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return geometric center [3], relative coords [N, 3], and smooth C^inf R_cav."""
        pos = state.positions
        center = pos.mean(dim=0)
        r_rel = pos - center.unsqueeze(0)
        if self.r_cav_ang is not None:
            r_cav = torch.tensor(self.r_cav_ang, device=pos.device, dtype=pos.dtype)
        else:
            r_i = torch.sqrt((r_rel * r_rel).sum(dim=-1) + 1e-12)
            r_cav = (torch.logsumexp(self.soft_beta * r_i, dim=0) / self.soft_beta) + self.r_pad
        return center, r_rel, r_cav

    def onsager_coupling(self, state: AtomState) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return (r_rel, g1/R^3) for single_sphere, or None for self-contained gb_sasa/PBC."""
        if self.gb_sasa is not None:
            return self.gb_sasa.onsager_coupling(state)
        if any(state.pbc) or state.n_atoms == 0:
            return None
        _, r_rel, r_cav = self.cavity_geometry(state)
        return r_rel, (self.g1_onsager / (r_cav * r_cav * r_cav))

    def forward(
        self, state: AtomState, charges: torch.Tensor, dipoles_total: torch.Tensor,
    ) -> torch.Tensor:
        """Exact conservative boundary reaction-field energy + optional C^2 droplet wall."""
        pos = state.positions
        if any(state.pbc) or state.n_atoms == 0:
            return torch.zeros((), device=pos.device, dtype=pos.dtype)
        if self.gb_sasa is not None:
            return self.gb_sasa.forward(state, charges, dipoles_total)
        _, r_rel, r_cav = self.cavity_geometry(state)
        q_tot = charges.sum()
        m_vec = (charges.unsqueeze(-1) * r_rel + dipoles_total).sum(dim=0)
        e_born = -0.5 * KE_EV_ANG * self.g0_born * (q_tot * q_tot) / r_cav
        e_ons = -0.5 * KE_EV_ANG * self.g1_onsager * (m_vec * m_vec).sum() / (r_cav * r_cav * r_cav)
        e_tot = e_born + e_ons
        if self.k_wall > 0.0:
            if self.r_wall_ang is not None:
                r_w = torch.tensor(self.r_wall_ang, device=pos.device, dtype=pos.dtype)
            elif self.r_cav_ang is not None:
                r_w = torch.tensor(max(0.5, self.r_cav_ang - self.r_pad), device=pos.device, dtype=pos.dtype)  # noqa: E501
            else:
                r_w = (r_cav - self.r_pad - math.log(max(state.n_atoms, 2)) / self.soft_beta).clamp_min(0.5)  # noqa: E501
            r_i = torch.sqrt((r_rel * r_rel).sum(dim=-1) + 1e-12)
            exc = torch.relu(r_i - r_w)
            e_tot = e_tot + (self.k_wall / 3.0) * (exc * exc * exc).sum()
        return e_tot
