"""3D-PBC explicit water box solvation with clash filtering & SD relaxation (Stage 5, W5-3)."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import rot_axes, water_monomer
from qmb_md.pol_helpers import fragment_base_charges
from qmb_md.topology import infer_topology


def _mic_dists(a: np.ndarray, b: np.ndarray, box_len: float) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    diff -= np.round(diff / box_len) * box_len
    out: np.ndarray = np.linalg.norm(diff, axis=-1)
    return out


def _rand_rot(rng: np.random.Generator) -> np.ndarray:
    u = rng.normal(size=3)
    h = rng.normal(size=3)
    return rot_axes(u / max(1e-12, float(np.linalg.norm(u))), h)


def solvate_in_pbc_box(
    solute: AtomState, *, box_len: float = 16.0, min_dist: float = 2.6,
    sd_steps: int = 6, seed: int = 2026, pot: QMBMDPotential | None = None,
) -> AtomState:
    """Pack any solute/complex in a 3D-PBC water box preserving charges, bonds & mol_ids."""
    st_s = solute.to_fp64_safe()
    bl = float(box_len)
    if bl < 8.0:
        raise ValueError(f"box_len must be >= 8.0 A, got {bl}")
    tp_s = infer_topology(st_s)
    n_s = st_s.n_atoms
    pos_s = st_s.positions.detach().cpu().numpy().astype(np.float64)
    pos_s = pos_s - pos_s.mean(axis=0, keepdims=True) + 0.5 * bl
    sp_s = st_s.species.detach().cpu().numpy().astype(np.int64)
    heavy_s = pos_s[sp_s > 1]
    if heavy_s.shape[0] == 0:
        heavy_s = pos_s
    q_s = (
        st_s.charges.detach().cpu().to(torch.float64)
        if st_s.charges is not None else fragment_base_charges(st_s, tp_s).detach().cpu()
    )
    mols_s = tp_s.mol_ids.detach().cpu().tolist()
    b_s = tp_s.bonds.detach().cpu().tolist()
    n_side = max(3, int(round(bl / 3.105)))
    step = bl / float(n_side)
    rng = np.random.default_rng(int(seed))
    w_coords: list[np.ndarray] = []; w_ox: list[np.ndarray] = []  # noqa: E702
    w_specs: list[int] = []; w_bonds: list[tuple[int, int]] = []  # noqa: E702
    h_cut = max(1.85, float(min_dist) - 0.65)
    n_w = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                o_pos = np.array([(ix + 0.5) * step, (iy + 0.5) * step, (iz + 0.5) * step])
                if float(_mic_dists(o_pos[None, :], heavy_s, bl).min()) < float(min_dist):
                    continue
                if float(_mic_dists(o_pos[None, :], pos_s, bl).min()) < h_cut + 0.2:
                    continue
                if w_ox and float(_mic_dists(o_pos[None, :], np.asarray(w_ox), bl).min()) < 2.4:
                    continue
                placed_w = np.vstack(w_coords) if w_coords else None
                c_w, s_w = None, None
                for _ in range(8):
                    cand, sw_c = water_monomer(tuple(o_pos.tolist()), _rand_rot(rng))
                    if float(_mic_dists(cand, pos_s, bl).min()) < h_cut: continue  # noqa: E701
                    if placed_w is not None and float(_mic_dists(cand, placed_w, bl).min()) < 1.65: continue  # noqa: E501,E701
                    c_w, s_w = cand, sw_c; break  # noqa: E702
                if c_w is None or s_w is None: continue  # noqa: E701
                off = n_s + 3 * n_w
                w_ox.append(o_pos); w_coords.append(c_w)  # noqa: E702
                w_specs.extend(s_w)
                w_bonds.extend([(off, off + 1), (off, off + 2)])
                n_w += 1
    if n_w == 0:
        raise RuntimeError(f"No clash-free waters fit in box_len={bl} with min_dist={min_dist}")
    pos_all = np.vstack([pos_s] + w_coords)
    sp_all = np.concatenate([sp_s, np.asarray(w_specs, dtype=np.int64)])
    m0 = (max(mols_s) + 1) if mols_s else 0
    mols_all = mols_s + [m for m in range(m0, m0 + n_w) for _ in range(3)]
    bonds_all = b_s + w_bonds
    q_all = torch.zeros(pos_all.shape[0], dtype=torch.float64)
    q_all[:n_s] = q_s
    b_t = (
        torch.tensor(bonds_all, dtype=torch.int64)
        if bonds_all else torch.zeros((0, 2), dtype=torch.int64)
    )
    cur = AtomState(
        torch.tensor(pos_all, dtype=torch.float64), torch.tensor(sp_all, dtype=torch.int64),
        charges=q_all, cell=torch.eye(3, dtype=torch.float64) * bl, pbc=(True, True, True),
        total_charge=float(st_s.total_charge), mol_ids=torch.tensor(mols_all, dtype=torch.int64),
        bonds=b_t,
    )
    if sd_steps > 0:
        pot_u = QMBMDPotential(use_polarization=True) if pot is None else pot
        max_step = min(0.015, max(0.005, 0.15 / float(max(1, sd_steps))))
        for _ in range(int(sd_steps)):
            _, f = pot_u.energy_and_forces(cur)
            disp = 0.03 * f; disp[:n_s] = 0.0  # noqa: E702
            disp = disp * (max_step / disp.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)  # noqa: E501
            cur = cur.with_positions(cur.positions + disp)
    return cur


def solvate_leg_pbc(
    p_s: torch.Tensor, s_s: torch.Tensor, b_s: torch.Tensor, mols_s: list[int],
    guest_slice: slice, q_net: float, box_len: float, seed: int,
) -> AtomState:
    """Build a charged solute/complex AtomState and solvate it in a 3D-PBC water box."""
    q0 = torch.zeros(p_s.shape[0], dtype=torch.float64)
    g_n = len(range(*guest_slice.indices(p_s.shape[0])))
    if abs(q_net) > 0.0: q0[guest_slice] = float(q_net) / float(g_n)  # noqa: E701
    sol = AtomState(p_s, s_s, charges=q0, total_charge=float(q_net), mol_ids=torch.tensor(mols_s, dtype=torch.int64), bonds=b_s)  # noqa: E501
    return solvate_in_pbc_box(sol, box_len=float(box_len), sd_steps=2, seed=seed)


def min_solute_solvent_dist_pbc(state: AtomState, n_solute: int) -> float:
    """Compute exact minimum heavy-atom distance between solute [:n_solute] and solvent."""
    pos = state.positions.detach().cpu().numpy().astype(np.float64)
    sp = state.species.detach().cpu().numpy().astype(np.int64)
    sol_h = pos[:n_solute][sp[:n_solute] > 1]
    if sol_h.shape[0] == 0: sol_h = pos[:n_solute]  # noqa: E701
    wat_o = pos[n_solute:][sp[n_solute:] > 1]
    if wat_o.shape[0] == 0: return math.inf  # noqa: E701
    if state.cell is not None and any(state.pbc):
        return float(_mic_dists(sol_h, wat_o, float(state.cell[0, 0].item())).min())
    return float(np.linalg.norm(sol_h[:, None, :] - wat_o[None, :, :], axis=-1).min())
