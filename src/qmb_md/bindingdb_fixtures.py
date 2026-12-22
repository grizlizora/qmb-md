"""Multi-element BindingDB fixtures: Zn2+-sulfonamide & halogenated phenyl series (W5-4)."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md.contracts import AtomState
from qmb_md.topology import infer_topology


def combine_states(a: AtomState, b: AtomState) -> AtomState:
    """Concatenate two AtomState fragments preserving exact mol_ids, bonds & charges."""
    na, nb = a.n_atoms, b.n_atoms
    tpa = infer_topology(a) if (a.bonds is None or a.mol_ids is None) else None
    tpb = infer_topology(b) if (b.bonds is None or b.mol_ids is None) else None
    ma = a.mol_ids if a.mol_ids is not None else (tpa.mol_ids if tpa is not None else torch.zeros(na, dtype=torch.int64))  # noqa: E501
    mb_r = b.mol_ids if b.mol_ids is not None else (tpb.mol_ids if tpb is not None else torch.zeros(nb, dtype=torch.int64))  # noqa: E501
    mb = mb_r + int(ma.max().item()) + 1
    ba = a.bonds if a.bonds is not None else (tpa.bonds if tpa is not None else torch.zeros((0, 2), dtype=torch.int64))  # noqa: E501
    bb_r = b.bonds if b.bonds is not None else (tpb.bonds if tpb is not None else torch.zeros((0, 2), dtype=torch.int64))  # noqa: E501
    bb = (bb_r + na) if bb_r.shape[0] > 0 else torch.zeros((0, 2), dtype=torch.int64)
    qa = a.charges if a.charges is not None else torch.full((na,), float(a.total_charge) / max(1, na), dtype=torch.float64)  # noqa: E501
    qb = b.charges if b.charges is not None else torch.full((nb,), float(b.total_charge) / max(1, nb), dtype=torch.float64)  # noqa: E501
    return AtomState(
        torch.cat([a.positions, b.positions]), torch.cat([a.species, b.species]),
        charges=torch.cat([qa, qb]), total_charge=a.total_charge + b.total_charge,
        mol_ids=torch.cat([ma, mb]), bonds=torch.cat([ba, bb]),
    )


def make_zn_site_and_ligands() -> tuple[AtomState, AtomState, AtomState]:
    """Build Zn2+-bis-amine active site (+2e), sulfonamide CH3SO2NH2 & propane control."""
    pts: list[list[float]] = [[0.0, 0.0, 0.0]]
    sp, bnds, mols, qs = [30], [], [0], [2.0]
    for m_idx, d_vec in enumerate(([1.0, 0.0, -0.7], [-1.0, 0.0, -0.7]), start=1):
        u = np.asarray(d_vec, dtype=np.float64); u /= float(np.linalg.norm(u))  # noqa: E702
        p_n = 2.05 * u; i_n = len(pts); pts.append(p_n.tolist()); sp.append(7); mols.append(m_idx); qs.append(0.0)  # noqa: E501,E702
        e1 = np.array([0.0, 1.0, 0.0]); e2 = np.cross(u, e1); e2 /= float(np.linalg.norm(e2))  # noqa: E702
        for k in range(3):
            ph = k * 2.0 * math.pi / 3.0
            p_h = p_n + 1.01 * (0.38 * u + 0.92 * (math.cos(ph) * e1 + math.sin(ph) * e2))
            bnds.append((i_n, len(pts))); pts.append(p_h.tolist()); sp.append(1); mols.append(m_idx); qs.append(0.0)  # noqa: E501,E702
    rec = AtomState(
        torch.tensor(pts, dtype=torch.float64), torch.tensor(sp, dtype=torch.int64),
        charges=torch.tensor(qs, dtype=torch.float64), total_charge=2.0,
        mol_ids=torch.tensor(mols, dtype=torch.int64), bonds=torch.tensor(bnds, dtype=torch.int64),
    )
    sul_p = torch.tensor([
        [-1.10, 0.00, 3.25], [0.00, 0.00, 2.05], [-1.25, 1.22, 4.00], [-1.95, -0.75, 2.35],
        [-0.45, -1.10, 4.45], [0.58, 0.78, 2.34], [0.58, -0.78, 2.34],
        [-1.18, -1.35, 5.22], [-0.15, -2.02, 3.94], [0.43, -0.66, 4.92],
    ], dtype=torch.float64)
    sul_s = torch.tensor([16, 7, 8, 8, 6, 1, 1, 1, 1, 1], dtype=torch.int64)
    sul_b = torch.tensor([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (4, 7), (4, 8), (4, 9)])
    sul = AtomState(sul_p, sul_s, mol_ids=torch.zeros(10, dtype=torch.int64), bonds=sul_b)
    pr_p = torch.tensor([
        [0.0, 0.0, 3.35], [1.26, 0.0, 4.22], [-1.26, 0.0, 4.22],
        [0.0, 0.89, 2.72], [0.0, -0.89, 2.72], [2.15, 0.0, 3.60], [1.28, 0.89, 4.86],
        [1.28, -0.89, 4.86], [-2.15, 0.0, 3.60], [-1.28, 0.89, 4.86], [-1.28, -0.89, 4.86],
    ], dtype=torch.float64)
    pr_s = torch.tensor([6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int64)
    pr_b = torch.tensor([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7), (2, 8), (2, 9), (2, 10)])  # noqa: E501
    pro = AtomState(pr_p, pr_s, mol_ids=torch.zeros(11, dtype=torch.int64), bonds=pr_b)
    return rec, sul, pro


def make_phenyl(sub_z: int, r_cx: float, add_sh: bool = False) -> AtomState:
    """Build planar C6H5-X (X in {F, Cl, SH, H}) with exact aromatic sp2 bond graph."""
    pts, sp, bnds = [], [], []
    for k in range(6):
        th = k * math.pi / 3.0
        pts.append([1.395 * math.cos(th), 1.395 * math.sin(th), 0.0]); sp.append(6)  # noqa: E702
        bnds.append((k, (k + 1) % 6))
    for k in range(6):
        th = k * math.pi / 3.0
        r, z = (r_cx, sub_z) if k == 0 else (1.085, 1)
        bnds.append((k, len(pts)))
        pts.append([(1.395 + r) * math.cos(th), (1.395 + r) * math.sin(th), 0.0]); sp.append(z)  # noqa: E702
    if add_sh:
        bnds.append((6, len(pts)))
        pts.append([1.395 + r_cx + 0.65, 1.17, 0.0]); sp.append(1)  # noqa: E702
    return AtomState(
        torch.tensor(pts, dtype=torch.float64), torch.tensor(sp, dtype=torch.int64),
        mol_ids=torch.zeros(len(pts), dtype=torch.int64), bonds=torch.tensor(bnds, dtype=torch.int64),  # noqa: E501
    )
