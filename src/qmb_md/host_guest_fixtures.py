"""Chemically valid 18-crown-6 + CH3NH3+ host-guest & explicit-water fixtures (Stage 3, W3-2)."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md.contracts import AtomState
from qmb_md.fixtures import rot_axes, water_monomer


def build_18_crown_6() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build neutral D3d 18-crown-6 (C12H24O6, 42 atoms) with exact covalent bonds."""
    r_o, z_o = 2.83, 0.22
    ox = [
        np.array([r_o * math.cos(k * math.pi / 3.0), r_o * math.sin(k * math.pi / 3.0),
                  z_o if (k % 2 == 0) else -z_o]) for k in range(6)
    ]
    coords: list[np.ndarray] = list(ox)
    species, bonds, c_triplets = [8] * 6, [], []
    for k in range(6):
        k1, mid = (k + 1) % 6, 0.5 * (ox[k] + ox[(k + 1) % 6])
        phi_m = (k + 0.5) * math.pi / 3.0
        u_rad = np.array([math.cos(phi_m), math.sin(phi_m), 0.0])
        u_tan = (ox[k1] - ox[k]) / float(np.linalg.norm(ox[k1] - ox[k]))
        ia, ib = len(coords), len(coords) + 1
        coords.extend([mid - 0.77 * u_tan + 1.27 * u_rad, mid + 0.77 * u_tan + 1.27 * u_rad])
        species.extend([6, 6]); bonds.extend([(k, ia), (ia, ib), (ib, k1)])  # noqa: E702
        c_triplets.extend([(ia, k, ib), (ib, k1, ia)])
    cos_h, sin_h = math.cos(math.radians(54.735)), math.sin(math.radians(54.735))
    for ic, i_a, i_b in c_triplets:
        c_p = coords[ic]
        ua = (coords[i_a] - c_p) / float(np.linalg.norm(coords[i_a] - c_p))
        ub = (coords[i_b] - c_p) / float(np.linalg.norm(coords[i_b] - c_p))
        u_bis = -(ua + ub) / float(np.linalg.norm(ua + ub))
        u_p = np.cross(ua, ub); u_p = u_p / float(np.linalg.norm(u_p))  # noqa: E702
        ih1, ih2 = len(coords), len(coords) + 1
        coords.extend([c_p + 1.09 * (cos_h * u_bis + sin_h * u_p),
                       c_p + 1.09 * (cos_h * u_bis - sin_h * u_p)])
        species.extend([1, 1]); bonds.extend([(ic, ih1), (ic, ih2)])  # noqa: E702
    return torch.tensor(np.vstack(coords), dtype=torch.float64), torch.tensor(species), torch.tensor(bonds)  # noqa: E501


def build_methylammonium(
    center: tuple[float, float, float] = (0.0, 0.0, 0.55)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build CH3NH3+ (8 atoms: N, C, 3 H(N) downward, 3 H(C) upward) with exact bonds."""
    n_p = np.array(center, dtype=np.float64)
    c_p = n_p + np.array([0.0, 0.0, 1.47], dtype=np.float64)
    ca, sa = math.cos(math.radians(19.47)), math.sin(math.radians(19.47))
    coords = [n_p, c_p]
    for k in range(3):
        p1, p2 = k * 2.0 * math.pi / 3.0, (k + 0.5) * 2.0 * math.pi / 3.0
        coords.append(n_p + 1.01 * np.array([ca * math.cos(p1), ca * math.sin(p1), -sa]))
        coords.append(c_p + 1.09 * np.array([ca * math.cos(p2), ca * math.sin(p2), sa]))
    coords = [coords[i] for i in (0, 1, 2, 4, 6, 3, 5, 7)]
    sp = torch.tensor([7, 6, 1, 1, 1, 1, 1, 1], dtype=torch.int64)
    bnds = torch.tensor([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)])
    return torch.tensor(np.vstack(coords), dtype=torch.float64), sp, bnds


def _place_solvation_waters(
    solute_pos: np.ndarray, solute_sp: np.ndarray, n_waters: int, r_start: float, seed: int
) -> tuple[list[np.ndarray], list[int], list[tuple[int, int]]]:
    """Place clash-free explicit waters (heavy-atom dist >= 2.75 A, all-atom >= 1.95 A)."""
    rng = np.random.default_rng(seed)
    heavy, all_pts = solute_pos[solute_sp > 1], solute_pos.copy()
    w_coords: list[np.ndarray] = []
    w_specs: list[int] = []
    w_bonds: list[tuple[int, int]] = []
    n_base, golden = solute_pos.shape[0], math.pi * (3.0 - math.sqrt(5.0))
    placed, attempt, n_sh = 0, 0, max(12, n_waters)
    while placed < n_waters and attempt < 4000:
        shell, idx = divmod(attempt, n_sh); attempt += 1  # noqa: E702
        y = 1.0 - 2.0 * ((idx + 0.5) / float(n_sh))
        r_xy = math.sqrt(max(0.0, 1.0 - y * y))
        th = golden * (idx + 7 * shell) + float(rng.uniform(-0.15, 0.15))
        rad = r_start + 1.15 * float(shell) + float(rng.uniform(0.0, 0.35))
        o_pos = np.array([r_xy * math.cos(th), r_xy * math.sin(th), y]) * rad
        if float(np.linalg.norm(heavy - o_pos, axis=-1).min()) < 2.75:
            continue
        u_out = o_pos / float(np.linalg.norm(o_pos))
        ref = np.array([0.0, 0.0, 1.0]) if abs(u_out[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
        c_w, s_w = water_monomer(tuple(o_pos.tolist()), rot_axes(u_out, ref))
        if float(np.linalg.norm(all_pts[:, None, :] - c_w[None, :, :], axis=-1).min()) < 1.95:
            continue
        off = n_base + 3 * placed
        w_coords.append(c_w); w_specs.extend(s_w); w_bonds.extend([(off, off + 1), (off, off + 2)])  # noqa: E702
        heavy, all_pts = np.vstack([heavy, o_pos[None, :]]), np.vstack([all_pts, c_w])
        placed += 1
    if placed < n_waters:
        raise RuntimeError(f"Only placed {placed}/{n_waters} clash-free waters")
    return w_coords, w_specs, w_bonds


def _assemble_solvated(
    p_s: torch.Tensor, s_s: torch.Tensor, b_s: torch.Tensor, mols_s: list[int],
    guest_slice: slice, n_waters: int, r_start: float, seed: int,
) -> AtomState:
    wc, ws, wb = _place_solvation_waters(p_s.numpy(), s_s.numpy(), n_waters, r_start, seed)
    pos = torch.cat([p_s, torch.tensor(np.vstack(wc), dtype=torch.float64)]) if wc else p_s
    sp = torch.cat([s_s, torch.tensor(ws, dtype=torch.int64)]) if ws else s_s
    bonds = torch.cat([b_s, torch.tensor(wb, dtype=torch.int64)]) if wb else b_s
    m0 = max(mols_s) + 1
    mols = mols_s + [m for m in range(m0, m0 + n_waters) for _ in range(3)]
    q0 = torch.zeros(pos.shape[0], dtype=torch.float64)
    g_n = len(range(*guest_slice.indices(pos.shape[0])))
    q0[guest_slice] = 1.0 / float(g_n)
    return AtomState(pos, sp, charges=q0, total_charge=1.0, mol_ids=torch.tensor(mols), bonds=bonds)


def make_18c6_menh3_complex(
    n_waters: int = 12, seed: int = 2026
) -> tuple[AtomState, torch.Tensor, torch.Tensor]:
    """Build 18-crown-6 (mol 0) + CH3NH3+ (mol 1, +1) + n_waters clash-free explicit waters."""
    p_h, s_h, b_h = build_18_crown_6()
    p_g, s_g, b_g = build_methylammonium((0.0, 0.0, 0.55))
    n_h, n_g = p_h.shape[0], p_g.shape[0]
    st = _assemble_solvated(
        torch.cat([p_h, p_g]), torch.cat([s_h, s_g]), torch.cat([b_h, b_g + n_h]),
        [0] * n_h + [1] * n_g, slice(n_h, n_h + n_g), n_waters, 4.9, seed,
    )
    return st, torch.arange(n_h, n_h + n_g, dtype=torch.int64), torch.arange(n_h, dtype=torch.int64)


def make_menh3_water_cluster(
    n_waters: int = 12, seed: int = 2026
) -> tuple[AtomState, torch.Tensor]:
    """Build matching solvent leg: CH3NH3+ (mol 0, +1) + n_waters clash-free explicit waters."""
    p_g, s_g, b_g = build_methylammonium((0.0, 0.0, 0.0))
    n_g = p_g.shape[0]
    st = _assemble_solvated(p_g, s_g, b_g, [0] * n_g, slice(0, n_g), n_waters, 3.3, seed)
    return st, torch.arange(n_g, dtype=torch.int64)
