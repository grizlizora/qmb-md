"""8-parameter strictly NSD Gaussian-GB + multi-directional 3D COSMO solvation."""

from __future__ import annotations

import math

import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY
from qmb_md.constants import EV_PER_KCAL
from qmb_md.contracts import AtomState
from qmb_md.gb_sasa_helpers import (
    gaussian_gb_kernel,
    obc2_born_radii,
    smooth_hhs_sasa_and_probe,
    solve_solvation_sqe,
)
from qmb_md.gb_sasa_probe import compute_cosmo_hbond_terms
from qmb_md.periodic_table import alpha0_ang3
from qmb_md.topology import infer_topology


@PUZZLE_REGISTRY.register("long_range_fields", "gb_sasa")
class GBSASASolvation(nn.Module):
    """Conservative FP64 8-param NSD Gaussian-GB + HHS SASA + 3D COSMO shell."""

    def __init__(self, eps_ext: float = 78.4) -> None:
        super().__init__()
        if not math.isfinite(float(eps_ext)) or float(eps_ext) < 1.0:
            raise ValueError(f"eps_ext must be finite and >= 1.0, got {eps_ext}")
        self.eps_ext = float(eps_ext)
        self.gamma_cav = nn.Parameter(torch.tensor(0.020, dtype=torch.float64))
        self.c_disp = nn.Parameter(torch.tensor(0.010, dtype=torch.float64))
        self.c_pi = nn.Parameter(torch.tensor(0.015, dtype=torch.float64))
        self.c_don_oh = nn.Parameter(torch.tensor(4.00, dtype=torch.float64))
        self.c_don_nh = nn.Parameter(torch.tensor(4.00, dtype=torch.float64))
        self.c_acc_o = nn.Parameter(torch.tensor(4.00, dtype=torch.float64))
        self.c_acc_n = nn.Parameter(torch.tensor(4.00, dtype=torch.float64))
        self.c_gb = nn.Parameter(torch.tensor(1.00, dtype=torch.float64))

    @property
    def g0_born(self) -> float:
        return 1.0 - 1.0 / self.eps_ext

    def _geometry(
        self, state: AtomState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = state.positions
        n, dev, dt = state.n_atoms, pos.device, pos.dtype
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        eye = torch.eye(n, device=dev, dtype=dt)
        off = 1.0 - eye
        r2 = (diff * diff).sum(dim=-1)
        return diff, r2, torch.sqrt(r2 + eye + 1e-12 * off), off

    def gb_kernel(self, state: AtomState) -> torch.Tensor:
        """Compute strictly NSD Gaussian-GB matrix J_Gauss(R_B) [N, N] in eV / e^2."""
        pos = state.positions
        n, dev, dt = state.n_atoms, pos.device, pos.dtype
        if n == 0:
            return torch.zeros((0, 0), device=dev, dtype=dt)
        diff, r2, r_safe, off = self._geometry(state)
        _, _, r_vdw, _, _ = smooth_hhs_sasa_and_probe(pos, state.species, diff, r_safe, off)
        r_b = obc2_born_radii(r_safe, off, r_vdw)
        return gaussian_gb_kernel(r2, r_b, self.g0_born)

    def basis_features(self, state: AtomState) -> tuple[torch.Tensor, ...]:
        """Compute the 8 differentiable physical basis terms (7 kcal/mol features + 1 eV GB)."""
        pos, sp = state.positions, state.species
        n, dev, dt = state.n_atoms, pos.device, pos.dtype
        z = torch.zeros((), device=dev, dtype=dt)
        if any(state.pbc) or n == 0:
            return z, z, z, z, z, z, z, z
        topo = infer_topology(state)
        diff, r2, r_safe, off = self._geometry(state)
        a_i, _, r_vdw, s_probe, w_cov = smooth_hhs_sasa_and_probe(pos, sp, diff, r_safe, off)
        r_b = obc2_born_radii(r_safe, off, r_vdw)
        j_gauss = gaussian_gb_kernel(r2, r_b, self.g0_born)
        q_solv = solve_solvation_sqe(state, topo, r2, r_b, self.g0_born)

        deg = torch.zeros(n, device=dev, dtype=torch.int64)
        if topo.bonds.shape[0] > 0:
            ones = torch.ones(topo.bonds.shape[0], device=dev, dtype=torch.int64)
            deg = deg.index_add(0, topo.bonds[:, 0], ones).index_add(0, topo.bonds[:, 1], ones)
        a_tot = a_i.sum()
        disp_f = (torch.sqrt(alpha0_ang3(sp, dt) / 1.76) * a_i).sum()
        is_pi = (((sp == 6) & (deg <= 3)) | ((sp == 7) & (deg <= 2)) | (((sp == 8) | (sp == 16)) & (deg == 1))).to(dt)  # noqa: E501
        pi_f = (is_pi * torch.sigmoid(10.0 * (0.05 - q_solv)) * a_i).sum()

        don_oh, don_nh, acc_o, acc_n = compute_cosmo_hbond_terms(
            pos, sp, topo, deg, r_safe, r_vdw, w_cov, q_solv, s_probe
        )
        e_gb_ev = 0.5 * (q_solv * (j_gauss @ q_solv)).sum()
        return a_tot, disp_f, pi_f, don_oh, don_nh, acc_o, acc_n, e_gb_ev

    def onsager_coupling(self, state: AtomState) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Self-contained differentiable GB+probe solvation needs no extra SCRF adjoint solve."""
        _ = state
        return None

    def forward(
        self, state: AtomState, charges: torch.Tensor, dipoles_total: torch.Tensor,
    ) -> torch.Tensor:
        """Exact conservative 8-parameter NSD Gaussian-GB + HHS SASA + 3D COSMO energy."""
        _, _ = charges, dipoles_total
        pos = state.positions
        if any(state.pbc) or state.n_atoms == 0:
            return torch.zeros((), device=pos.device, dtype=pos.dtype)
        a_tot, disp_f, pi_f, don_oh, don_nh, acc_o, acc_n, e_gb_ev = self.basis_features(state)
        e_nonpol = EV_PER_KCAL * (
            self.gamma_cav * a_tot - self.c_disp * disp_f - self.c_pi * pi_f
            - self.c_don_oh * don_oh - self.c_don_nh * don_nh
            - self.c_acc_o * acc_o - self.c_acc_n * acc_n
        )
        return self.c_gb * e_gb_ev + e_nonpol
