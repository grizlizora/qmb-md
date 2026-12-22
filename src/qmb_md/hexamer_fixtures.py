"""Canonical water hexamer isomers and equilibrium solvated methanol cluster builders."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md.contracts import AtomState
from qmb_md.fixtures import place_waters, water_monomer


def build_water_hexamers() -> dict[str, AtomState]:
    r = 2.86
    o_r = np.array([
        [r * math.cos(k * math.pi / 3), r * math.sin(k * math.pi / 3), 0.14 * (1 - 2 * (k % 2))]
        for k in range(6)
    ])
    o_b = np.array([
        [-r, 0.0, 0.45], [0.0, 0.0, 0.0], [0.90 * r, 0.0, 0.44 * r],
        [0.90 * r, r, 0.44 * r], [0.0, r, 0.0], [-r, r, 0.45],
    ])
    o_c = np.array([
        [0.0, 0.0, 0.0], [r, 0.0, 0.0], [r, r, 0.0], [0.0, r, -0.32 * r],
        [0.5 * r, 0.0, 0.866 * r], [0.5 * r, r, 0.866 * r],
    ])
    rad3 = r / math.sqrt(3.0)
    o_p = np.array([
        [rad3 * math.cos(2 * math.pi * k / 3), rad3 * math.sin(2 * math.pi * k / 3), z]
        for z in (0.0, r) for k in range(3)
    ])
    p_edges = [(0, 1), (1, 2), (2, 0), (3, 5), (5, 4), (4, 3), (0, 3), (4, 1), (2, 5)]
    c_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 1), (5, 4), (2, 5)]
    b_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4)]
    return {
        "Prism": place_waters(o_p, p_edges),
        "Cage": place_waters(o_c, c_edges),
        "Book": place_waters(o_b, b_edges),
        "Ring": place_waters(o_r, [(k, (k + 1) % 6) for k in range(6)]),
    }


def build_methanol_water_cluster(total_charge: float = 0.0) -> tuple[AtomState, torch.Tensor]:
    a_ch, a_oh = math.radians(109.47), math.radians(108.5)
    sc, cc = math.sin(a_ch), math.cos(a_ch)
    lig = np.array([
        [0.0, 0.0, 0.0],
        [1.43, 0.0, 0.0],
        [1.43 - 0.9572 * math.cos(a_oh), 0.9572 * math.sin(a_oh), 0.0],
        [1.09 * cc, 1.09 * sc, 0.0],
        [1.09 * cc, -0.5 * 1.09 * sc, 0.8660254 * 1.09 * sc],
        [1.09 * cc, -0.5 * 1.09 * sc, -0.8660254 * 1.09 * sc],
    ], dtype=np.float64)
    coords, specs, mols = [lig], [6, 8, 1, 1, 1, 1], [0] * 6
    origins = [(4.1, 1.3, 0.0), (0.5, 4.5, 0.4), (-4.2, -0.5, 0.6), (0.0, -5.8, -0.4)]
    for idx, op in enumerate(origins, 1):
        c_w, s_w = water_monomer(op)
        coords.append(c_w)
        specs.extend(s_w)
        mols.extend([idx] * 3)
    bonds = torch.tensor(
        [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5)]
        + [(6 + 3 * k, 6 + 3 * k + h) for k in range(len(origins)) for h in (1, 2)],
        dtype=torch.int64,
    )
    pos = torch.tensor(np.vstack(coords), dtype=torch.float64)
    st = AtomState(
        pos, torch.tensor(specs, dtype=torch.int64), total_charge=total_charge,
        mol_ids=torch.tensor(mols, dtype=torch.int64), bonds=bonds,
    )
    return st, torch.arange(6, dtype=torch.int64)
