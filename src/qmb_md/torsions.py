"""Automatic proper dihedral / sp2 improper inference & C^inf atan2-free energies (W5-2)."""

from __future__ import annotations

import torch


def _mic_vec(
    v: torch.Tensor, cell: torch.Tensor | None, pbc: tuple[bool, bool, bool]
) -> torch.Tensor:
    if cell is None or not any(pbc):
        return v
    c = cell.to(dtype=v.dtype, device=v.device)
    mask = torch.tensor(pbc, device=v.device, dtype=v.dtype)
    return v - (torch.round(v @ torch.linalg.inv(c)) * mask).detach() @ c


def infer_dihedrals_and_impropers(
    bonds: torch.Tensor, species: torch.Tensor, n_atoms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract proper dihedrals (i,j,k,l) & sp2 C/N improper quartets (c,a,b,d) from bonds."""
    dev = bonds.device
    if bonds.shape[0] == 0:
        z = torch.zeros((0, 4), device=dev, dtype=torch.int64)
        return z, z.clone()
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    b_list = [(int(u), int(v)) for u, v in bonds.detach().cpu().tolist()]
    for u, v in b_list:
        adj[u].append(v)
        adj[v].append(u)
    for nbrs in adj:
        nbrs.sort()
    diheds: list[tuple[int, int, int, int]] = []
    for u, v in b_list:
        j, k = (u, v) if u < v else (v, u)
        for i in adj[j]:
            if i == k:
                continue
            for ll in adj[k]:
                if ll != j and ll != i:
                    diheds.append((i, j, k, ll))
    sp = [int(z) for z in species.detach().cpu().tolist()]
    imps = [
        (c, adj[c][0], adj[c][1], adj[c][2])
        for c in range(n_atoms)
        if len(adj[c]) == 3 and (
            sp[c] == 6 or (sp[c] == 7 and any(sp[nb] == 6 and len(adj[nb]) == 3 for nb in adj[c]))
        )
    ]
    d_t = (
        torch.tensor(diheds, device=dev, dtype=torch.int64)
        if diheds else torch.zeros((0, 4), device=dev, dtype=torch.int64)
    )
    i_t = (
        torch.tensor(imps, device=dev, dtype=torch.int64)
        if imps else torch.zeros((0, 4), device=dev, dtype=torch.int64)
    )
    return d_t, i_t


def torsion_and_improper_energy(
    pos: torch.Tensor, dihedrals: torch.Tensor | None, impropers: torch.Tensor | None,
    cell: torch.Tensor | None, pbc: tuple[bool, bool, bool],
    k_tor: torch.Tensor, k_imp: torch.Tensor,
) -> torch.Tensor:
    """C^inf conservative per-atom dihedral (atan2-free cos(2p)/cos(3p)) & improper energy."""
    n, dev, dt = pos.shape[0], pos.device, pos.dtype
    e_atoms = torch.zeros(n, device=dev, dtype=dt)
    if dihedrals is not None and dihedrals.shape[0] > 0:
        di, dj, dk, dl = dihedrals[:, 0], dihedrals[:, 1], dihedrals[:, 2], dihedrals[:, 3]
        b1 = _mic_vec(pos[dj] - pos[di], cell, pbc)
        b2 = _mic_vec(pos[dk] - pos[dj], cell, pbc)
        b3 = _mic_vec(pos[dl] - pos[dk], cell, pbc)
        n1 = torch.linalg.cross(b1, b2, dim=-1)
        n2 = torch.linalg.cross(b2, b3, dim=-1)
        r1 = torch.sqrt((n1 * n1).sum(dim=-1) + 1e-12)
        r2 = torch.sqrt((n2 * n2).sum(dim=-1) + 1e-12)
        c = (n1 * n2).sum(dim=-1) / (r1 * r2)
        cos2 = 2.0 * c * c - 1.0
        cos3 = 4.0 * c * c * c - 3.0 * c
        et = 0.25 * k_tor * (0.35 * (1.0 - cos2) + 0.65 * (1.0 + cos3))
        e_atoms = e_atoms.index_add(0, dihedrals.T.reshape(-1), et.repeat(4))
    if impropers is not None and impropers.shape[0] > 0:
        ic, ia, ib, id_ = impropers[:, 0], impropers[:, 1], impropers[:, 2], impropers[:, 3]
        va = _mic_vec(pos[ia] - pos[ic], cell, pbc)
        vb = _mic_vec(pos[ib] - pos[ic], cell, pbc)
        vd = _mic_vec(pos[id_] - pos[ic], cell, pbc)
        ua = va / torch.sqrt((va * va).sum(dim=-1, keepdim=True) + 1e-12)
        ub = vb / torch.sqrt((vb * vb).sum(dim=-1, keepdim=True) + 1e-12)
        ud = vd / torch.sqrt((vd * vd).sum(dim=-1, keepdim=True) + 1e-12)
        vol = (torch.linalg.cross(ua, ub, dim=-1) * ud).sum(dim=-1)
        ei = 0.25 * k_imp * (vol * vol)
        e_atoms = e_atoms.index_add(0, impropers.T.reshape(-1), ei.repeat(4))
    return e_atoms
