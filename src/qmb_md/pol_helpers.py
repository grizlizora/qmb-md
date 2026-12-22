"""Thole damping, fragment charges, cached 1-2/1-3 exclusion mask & matrix-free PCG dispatch."""

from __future__ import annotations

import numpy as np
import torch

from qmb_md import rust_bridge
from qmb_md.contracts import AtomState
from qmb_md.pme_fft import PMEBasis
from qmb_md.pol_pcg_py import pcg_pol_torch
from qmb_md.topology import MolecularTopology

_EXCL_CACHE: list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]] = []
_BOND_U32_CACHE: list[tuple[torch.Tensor, bytes, bytes]] = []


def thole_damping(u: torch.Tensor, a: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Thole exponential damping factors (f_v, f_e, f_t) with Taylor guard for au < 1e-3."""
    au = a * u; exp_au, au2 = torch.exp(-au), au * au; au3 = au2 * au; sm = au < 1e-3  # noqa: E702
    fv = torch.where(sm, 0.5 * au - au3 / 12.0, 1.0 - (1.0 + 0.5 * au) * exp_au)
    fe = torch.where(sm, (au3 / 6.0) * (1.0 - 0.75 * au + 0.3 * au2), 1.0 - (1.0 + au + 0.5 * au2) * exp_au)  # noqa: E501
    ft = torch.where(sm, (au3 * au / 24.0) * (1.0 - 0.8 * au + au2 / 3.0), 1.0 - (1.0 + au + 0.5 * au2 + au3 / 6.0) * exp_au)  # noqa: E501
    return fv, fe, ft


def fragment_base_charges(state: AtomState, topo: MolecularTopology) -> torch.Tensor:
    """Assign net charge strictly to charged/non-water fragments so neutral waters stay Q=0."""
    n, dev, dtype = state.n_atoms, state.positions.device, state.positions.dtype
    if state.charges is None and abs(state.total_charge) < 1e-15:
        return torch.zeros(n, device=dev, dtype=dtype)
    if state.charges is not None:
        q_in = state.charges.detach().to(device=dev, dtype=dtype)
        q_m = torch.zeros(topo.n_mols, device=dev, dtype=dtype).index_add_(0, topo.mol_ids, q_in)
        cnt = torch.zeros(topo.n_mols, device=dev, dtype=dtype).index_add_(
            0, topo.mol_ids, torch.ones(n, device=dev, dtype=dtype)
        )
        return (q_m / cnt.clamp_min(1.0))[topo.mol_ids]
    q0 = torch.zeros(n, device=dev, dtype=dtype)
    m_ids = topo.mol_ids.detach().cpu().tolist()
    sp = state.species.detach().cpu().tolist()
    mol_atoms: list[list[int]] = [[] for _ in range(topo.n_mols)]
    for i, m in enumerate(m_ids):
        mol_atoms[m].append(i)
    non_water = [m for m, a in enumerate(mol_atoms) if sorted(sp[i] for i in a) != [1, 1, 8]]
    targets = non_water if non_water else [0]
    q_each = float(state.total_charge) / float(len(targets))
    for m in targets:
        q0[mol_atoms[m]] = q_each / float(len(mol_atoms[m]))
    return q0


def exclusion_mask_12_13(
    n_atoms: int, topo: MolecularTopology, src: torch.Tensor, dst: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Return 0.0 on 1-2 bonded & 1-3 angle-connected pairs, 1.0 elsewhere (cached keys)."""
    if src.numel() == 0 or (topo.bonds.shape[0] == 0 and topo.angles.shape[0] == 0):
        return torch.ones(src.shape[0], device=src.device, dtype=dtype)
    if topo.all_water_3:
        return (topo.mol_ids[src] != topo.mol_ids[dst]).to(dtype)
    ex_keys: torch.Tensor | None = None
    for b_ref, a_ref, n_ref, ek in _EXCL_CACHE:
        if b_ref is topo.bonds and a_ref is topo.angles and n_ref == n_atoms:
            ex_keys = ek
            break
    if ex_keys is None:
        pairs = []
        if topo.bonds.shape[0] > 0:
            u, v = topo.bonds[:, 0], topo.bonds[:, 1]
            pairs.extend([u * n_atoms + v, v * n_atoms + u])
        if topo.angles.shape[0] > 0:
            a, c = topo.angles[:, 0], topo.angles[:, 2]
            pairs.extend([a * n_atoms + c, c * n_atoms + a])
        ex_keys = torch.unique(torch.cat(pairs)).sort().values
        _EXCL_CACHE.append((topo.bonds, topo.angles, n_atoms, ex_keys))
        del _EXCL_CACHE[:-16]
    e_keys = src * n_atoms + dst
    idx = torch.searchsorted(ex_keys, e_keys).clamp_max(ex_keys.numel() - 1)
    return torch.as_tensor(~(ex_keys[idx] == e_keys), device=src.device, dtype=dtype)


def solve_pol_matrix_free(
    n: int, topo: MolecularTopology, bond_w: torch.Tensor, eta: torch.Tensor,
    inv_alpha: torch.Tensor, s_w: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
    j_edge: torch.Tensor, c_e: torch.Tensor, c_t: torch.Tensor, disp: torch.Tensor,
    pme: PMEBasis | None, kappa_sqe: float, ke: float, rhs: torch.Tensor,
    max_iters: int = 96, tol: float = 1e-10, *, x0: torch.Tensor | None = None,
    onsager_r_rel: torch.Tensor | None = None, onsager_k: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Dispatch CSR/PME solves to Rust matrix-free PCG (or Torch PCG for SCRF/non-CPU)."""
    dev, dtype = rhs.device, rhs.dtype
    rc = getattr(rust_bridge, "_RUST", None)
    if dev.type == "cpu" and rc is not None and onsager_k >= 0.0:
        def _f(t: torch.Tensor) -> bytes:
            a = t.detach().numpy()
            return (a if (a.dtype == np.float64 and a.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(a, dtype=np.float64)).tobytes()  # noqa: E501

        def _u(t: torch.Tensor) -> bytes:
            return np.ascontiguousarray(t.detach().numpy(), dtype=np.uint32).tobytes()

        bu = bv = b""
        if topo.bonds.shape[0] > 0:
            for b_ref, bu_c, bv_c in _BOND_U32_CACHE:
                if b_ref is topo.bonds:
                    bu, bv = bu_c, bv_c; break  # noqa: E702
            else:
                bu, bv = _u(topo.bonds[:, 0]), _u(topo.bonds[:, 1])
                _BOND_U32_CACHE.append((topo.bonds, bu, bv)); del _BOND_U32_CACHE[:-16]  # noqa: E702
        pme_cb = pme_q = pme_out = None
        if pme is not None:
            pme_q, pme_out = bytearray(n * 8), bytearray(n * 8)
            q_t = torch.from_numpy(np.frombuffer(pme_q, dtype=np.float64))
            jq_t = torch.from_numpy(np.frombuffer(pme_out, dtype=np.float64))
            mx, my, mz = pme.dims
            mesh_buf = torch.empty(mx * my * mz, dtype=torch.float64)
            w_d, gk_d = pme.weights.detach(), pme.g_k.detach()
            ws_d = pme.w_scale.detach() if pme.w_scale is not None else None
            jbg = float(pme.j_bg.item()) if pme.j_bg is not None else 0.0
            def _pme_cb() -> None: pme.apply_j_into(q_t, mesh_buf, jq_t, w_d, gk_d, jbg, ws_d)  # noqa: E501,E701,E704
            pme_cb = _pme_cb
        x0_b = _f(x0) if (x0 is not None and x0.shape == rhs.shape) else None
        ons_b = _f(onsager_r_rel) if (onsager_r_rel is not None and onsager_k > 0.0) else b""
        sol_b, iters = rc.py_pcg_pol_matrix_free(
            n, bu, bv, _f(bond_w), _f(eta), _f(inv_alpha), _f(s_w), _u(src), _u(dst),
            _f(j_edge), _f(c_e), _f(c_t), _f(disp), ons_b, float(onsager_k if ons_b else 0.0),
            float(kappa_sqe), float(ke), 0.0, _f(rhs), max_iters, tol, pme_cb, pme_q, pme_out, x0_b,
        )
        return torch.from_numpy(np.frombuffer(sol_b, dtype=np.float64).copy()).to(device=dev, dtype=dtype), int(iters)  # noqa: E501
    return pcg_pol_torch(
        n, topo, bond_w, eta, inv_alpha, s_w, src, dst, j_edge, c_e, c_t, disp,
        pme, kappa_sqe, ke, rhs, max_iters, tol,
        x0=x0, onsager_r_rel=onsager_r_rel, onsager_k=onsager_k,
    )
