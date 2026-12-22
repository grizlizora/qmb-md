"""Shared physical water cluster, 64-water periodic box, and methanol-water fixtures."""

from __future__ import annotations

import math

import numpy as np
import torch
from numpy.typing import NDArray

from qmb_md.contracts import AtomState

R_OH, HALF_HOH = 0.9572, math.radians(104.52 * 0.5)


def water_monomer(
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0), rot: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], list[int]]:
    c, s = R_OH * math.cos(HALF_HOH), R_OH * math.sin(HALF_HOH)
    local = np.array([[0.0, 0.0, 0.0], [c, s, 0.0], [c, -s, 0.0]], dtype=np.float64)
    if rot is not None:
        local = local @ rot.T
    return local + np.asarray(origin, dtype=np.float64), [8, 1, 1]


def rot_axes(h_dir: NDArray[np.float64], hint: NDArray[np.float64]) -> NDArray[np.float64]:
    e1 = h_dir / max(float(np.linalg.norm(h_dir)), 1e-12)
    e2 = hint - np.dot(hint, e1) * e1
    if float(np.linalg.norm(e2)) < 1e-8:
        alt = np.array([0.0, 0.0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e2 = alt - np.dot(alt, e1) * e1
    e2 = e2 / float(np.linalg.norm(e2))
    return np.stack([e1, e2, np.cross(e1, e2)], axis=1)


def orient_donor(u_hb: NDArray[np.float64], free: NDArray[np.float64]) -> NDArray[np.float64]:
    e1 = u_hb / max(float(np.linalg.norm(u_hb)), 1e-12)
    e2 = -free + np.dot(free, e1) * e1
    if float(np.linalg.norm(e2)) < 1e-8:
        alt = np.array([0.0, 0.0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e2 = alt - np.dot(alt, e1) * e1
    e2 = e2 / float(np.linalg.norm(e2))
    c, s = math.cos(-HALF_HOH), math.sin(-HALF_HOH)
    rot_m = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    out: NDArray[np.float64] = np.stack([e1, e2, np.cross(e1, e2)], axis=1) @ rot_m
    return out


def water_bonds_and_mols(n_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    mols = torch.arange(n_w, dtype=torch.int64).repeat_interleave(3)
    pairs = [(3 * m, 3 * m + h) for m in range(n_w) for h in (1, 2)]
    return mols, torch.tensor(pairs, dtype=torch.int64)


def place_waters(oxygens: NDArray[np.float64], donors_in: list[tuple[int, int]]) -> AtomState:
    n, center = oxygens.shape[0], oxygens.mean(axis=0)
    donors: list[list[int]] = [[] for _ in range(n)]
    for i, j in donors_in:
        donors[i].append(j)
    coords, specs = [], []
    for i in range(n):
        oi, tgts = oxygens[i], donors[i]
        out = oi - center + np.array([0.0, 0.0, 0.8 * (1.0 - 2.0 * (i % 2))])
        if len(tgts) >= 2:
            u1 = (oxygens[tgts[0]] - oi) / float(np.linalg.norm(oxygens[tgts[0]] - oi))
            u2 = (oxygens[tgts[1]] - oi) / float(np.linalg.norm(oxygens[tgts[1]] - oi))
            rot = rot_axes(u1 + u2, u1 - u2)
        elif len(tgts) == 1:
            rot = orient_donor(oxygens[tgts[0]] - oi, out)
        else:
            rot = rot_axes(out, np.array([0.0, 0.0, 1.0]))
        c_w, s_w = water_monomer(tuple(oi.tolist()), rot)
        coords.append(c_w)
        specs.extend(s_w)
    mols, bonds = water_bonds_and_mols(n)
    pos = torch.tensor(np.vstack(coords), dtype=torch.float64)
    return AtomState(pos, torch.tensor(specs, dtype=torch.int64), mol_ids=mols, bonds=bonds)


def make_water_dimer(r_oo: float = 2.91) -> AtomState:
    r1 = orient_donor(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    c1, s1 = water_monomer((0.0, 0.0, 0.0), r1)
    t = math.radians(57.0)
    r2 = rot_axes(np.array([math.cos(t), 0.0, math.sin(t)]), np.array([0.0, 1.0, 0.0]))
    c2, s2 = water_monomer((r_oo, 0.0, 0.0), r2)
    mols, bonds = water_bonds_and_mols(2)
    pos = torch.tensor(np.vstack([c1, c2]), dtype=torch.float64)
    return AtomState(pos, torch.tensor(s1 + s2, dtype=torch.int64), mol_ids=mols, bonds=bonds)


def make_water_trimer(r_oo: float = 2.85) -> AtomState:
    rad = r_oo / math.sqrt(3.0)
    ang = [2.0 * math.pi * k / 3.0 for k in range(3)]
    ox = np.array([[rad * math.cos(a), rad * math.sin(a), 0.0] for a in ang])
    return place_waters(ox, [(0, 1), (1, 2), (2, 0)])


def make_water_hexamers() -> dict[str, AtomState]:
    from qmb_md.hexamer_fixtures import build_water_hexamers

    return build_water_hexamers()


def make_water_box_n(n_side: int = 4, box_len: float | None = None) -> AtomState:
    bl = float(n_side) * 3.105 if box_len is None else float(box_len)
    step, coords, specs = bl / float(n_side), [], []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                a = 0.5 * (ix + 2 * iy + 3 * iz)
                d_v = np.array([math.cos(a), math.sin(a), 0.3])
                rot = rot_axes(d_v, np.array([0.0, 0.0, 1.0]))
                org = ((ix + 0.5) * step, (iy + 0.5) * step, (iz + 0.5) * step)
                c_w, s_w = water_monomer(org, rot)
                coords.append(c_w)
                specs.extend(s_w)
    mols, bonds = water_bonds_and_mols(n_side ** 3)
    pos = torch.tensor(np.vstack(coords), dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * bl
    return AtomState(
        pos, torch.tensor(specs, dtype=torch.int64), cell=cell,
        pbc=(True, True, True), mol_ids=mols, bonds=bonds,
    )


def make_water_box_64(box_len: float = 12.42) -> AtomState:
    return make_water_box_n(4, box_len)


def make_methanol_water_cluster(total_charge: float = 0.0) -> tuple[AtomState, torch.Tensor]:
    from qmb_md.hexamer_fixtures import build_methanol_water_cluster

    return build_methanol_water_cluster(total_charge=total_charge)
