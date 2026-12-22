"""O(N) CSR covalent topology, molecular fragment inference, and vectorized PBC COMs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from qmb_md.contracts import AtomState
from qmb_md.periodic_table import COVALENT_RADIUS_ANG, MAX_VALENCE
from qmb_md.rust_bridge import build_pbc_neighbors_csr
from qmb_md.torsions import infer_dihedrals_and_impropers


@dataclass(frozen=True)
class MolecularTopology:
    """Connected fragments, covalent bonds [B,2], angles [A,3], dihedrals, impropers & polar_h."""

    mol_ids: torch.Tensor; bonds: torch.Tensor; angles: torch.Tensor  # noqa: E702
    n_mols: int; polar_h: torch.Tensor | None = None  # noqa: E702
    dihedrals: torch.Tensor | None = None; impropers: torch.Tensor | None = None  # noqa: E702
    all_hcno: bool = False; all_water_3: bool = False  # noqa: E702


_TOPO_CACHE: list[tuple[tuple[int, int, int, int, int, int, int, str], torch.Tensor, torch.Tensor, torch.Tensor, MolecularTopology]] = []  # noqa: E501


def infer_topology(state: AtomState) -> MolecularTopology:
    """O(N) Rust-CSR covalent bond, angle, and molecular fragment inference (zero [N,N])."""
    n, dev = state.n_atoms, state.positions.device
    tkey: tuple[int, int, int, int, int, int, int, str] | None = None
    if state.bonds is not None and state.mol_ids is not None:
        tkey = (id(state.bonds), id(state.mol_ids), n, int(state.species.data_ptr()), int(state.bonds._version), int(state.mol_ids._version), int(state.species._version), str(dev))  # noqa: E501
        for k_c, b_ref, m_ref, s_ref, tp_c in _TOPO_CACHE:
            if k_c == tkey and b_ref is state.bonds and m_ref is state.mol_ids and s_ref is state.species:  # noqa: E501
                return tp_c
    sp_list = [int(z) for z in state.species.detach().cpu().tolist()]
    mol_hint = (
        [int(m) for m in state.mol_ids.detach().cpu().tolist()]
        if state.mol_ids is not None else None
    )
    if state.bonds is not None:
        bond_pairs = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in state.bonds.detach().cpu().tolist() if int(u) != int(v)})  # noqa: E501
    else:
        pos_np = state.positions.detach().cpu().numpy().astype(np.float64)
        cell_np = (
            state.cell.detach().cpu().numpy().astype(np.float64)
            if state.cell is not None else None
        )
        r_s = max(2.2, 2.65 * max((COVALENT_RADIUS_ANG.get(z, 1.2) for z in sp_list), default=0.76))
        indptr, indices, _, dists = build_pbc_neighbors_csr(pos_np, cell_np, state.pbc, r_s)
        cands: list[tuple[float, int, int]] = []
        for i in range(n):
            rc_i = COVALENT_RADIUS_ANG.get(sp_list[i], 1.2)
            for k in range(int(indptr[i]), int(indptr[i + 1])):
                j = int(indices[k])
                if j <= i or (mol_hint is not None and mol_hint[i] != mol_hint[j]):
                    continue
                d_ij = float(dists[k])
                if 0.35 < d_ij <= 1.30 * (rc_i + COVALENT_RADIUS_ANG.get(sp_list[j], 1.2)):
                    cands.append((d_ij, i, j))
        cands.sort()
        deg, bond_pairs = [0] * n, []
        for _, i, j in cands:
            if deg[i] < MAX_VALENCE.get(sp_list[i], 4) and deg[j] < MAX_VALENCE.get(sp_list[j], 4):
                bond_pairs.append((i, j))
                deg[i] += 1
                deg[j] += 1
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in bond_pairs: adj[u].append(v); adj[v].append(u)  # noqa: E701,E702
    ang_list = [
        (nbrs[a], j, nbrs[b])
        for j in range(n)
        for nbrs in (sorted(adj[j]),)
        for a in range(len(nbrs))
        for b in range(a + 1, len(nbrs))
    ]
    if mol_hint is not None:
        uniq = sorted(set(mol_hint))
        remap = {m: idx for idx, m in enumerate(uniq)}
        mols, n_mols = [remap[m] for m in mol_hint], len(uniq)
    else:
        mols, n_mols = [-1] * n, 0
        for start in range(n):
            if mols[start] != -1:
                continue
            stack, mols[start] = [start], n_mols
            while stack:
                for nxt in adj[stack.pop()]:
                    if mols[nxt] == -1:
                        mols[nxt] = n_mols
                        stack.append(nxt)
            n_mols += 1
    b_t = torch.tensor(bond_pairs, device=dev, dtype=torch.int64) if bond_pairs else torch.zeros((0, 2), device=dev, dtype=torch.int64)  # noqa: E501
    a_t = torch.tensor(ang_list, device=dev, dtype=torch.int64) if ang_list else torch.zeros((0, 3), device=dev, dtype=torch.int64)  # noqa: E501
    ph = [False] * n
    for u, v in bond_pairs:
        if sp_list[u] == 1 and sp_list[v] in (7, 8): ph[u] = True  # noqa: E701
        if sp_list[v] == 1 and sp_list[u] in (7, 8): ph[v] = True  # noqa: E701
    m_sp: list[list[int]] = [[] for _ in range(n_mols)]
    for i, m in enumerate(mols): m_sp[m].append(sp_list[i])  # noqa: E701
    all_w3 = (n_mols > 0) and (len(bond_pairs) == n_mols * 2) and all(len(adj[i]) == (2 if sp_list[i] == 8 else 1) for i in range(n)) and all(sorted(s) == [1, 1, 8] for s in m_sp)  # noqa: E501
    z4 = torch.zeros((0, 4), device=dev, dtype=torch.int64)
    d_t, i_t = (z4, z4) if all_w3 else infer_dihedrals_and_impropers(b_t, state.species, n)
    all_hcno = all(z in (1, 6, 7, 8) for z in sp_list)
    tp = MolecularTopology(torch.tensor(mols, device=dev, dtype=torch.int64), b_t, a_t, n_mols, torch.tensor(ph, device=dev, dtype=torch.bool), d_t, i_t, all_hcno, all_w3)  # noqa: E501
    if tkey is not None and state.bonds is not None and state.mol_ids is not None:
        _TOPO_CACHE.append((tkey, state.bonds, state.mol_ids, state.species, tp)); del _TOPO_CACHE[:-16]  # noqa: E501,E702
    return tp


def molecular_coms_unwrapped(
    pos: torch.Tensor, masses: torch.Tensor, topo: MolecularTopology,
    cell: torch.Tensor | None, pbc: tuple[bool, bool, bool],
) -> torch.Tensor:
    """Vectorized differentiable PBC-unwrapped molecular centers of mass [M, 3] (zero loops)."""
    dtype, dev, m_ids, n_m = pos.dtype, pos.device, topo.mol_ids, topo.n_mols
    n = pos.shape[0]
    rev_idx = torch.arange(n - 1, -1, -1, device=dev, dtype=torch.int64)
    anchor_idx = torch.zeros(n_m, device=dev, dtype=torch.int64)
    anchor_idx.index_copy_(0, m_ids[rev_idx], rev_idx)
    anchor_pos = pos[anchor_idx[m_ids]]
    rel = pos - anchor_pos
    if cell is not None and any(pbc):
        c = cell.to(dtype=dtype, device=dev)
        mask = torch.tensor(pbc, device=dev, dtype=dtype)
        rel = rel - (torch.round(rel @ torch.linalg.inv(c)) * mask).detach() @ c
    unwrapped = anchor_pos + rel
    m_sum = torch.zeros(n_m, device=dev, dtype=dtype).index_add_(0, m_ids, masses)
    num = torch.zeros((n_m, 3), device=dev, dtype=dtype).index_add_(
        0, m_ids, unwrapped * masses.unsqueeze(-1)
    )
    return num / m_sum.clamp_min(1e-12).unsqueeze(-1)
