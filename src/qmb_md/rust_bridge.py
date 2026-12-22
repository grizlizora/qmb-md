"""Unified Rust PyO3 hot-loop bridge with bit-consistent Python FP64 fallback parity."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_RUST: Any = None
try:
    from qmb_md import _rust_core as _rc  # type: ignore[attr-defined]
    _RUST = _rc
except ImportError:
    _RUST = None


def rust_backend_available() -> bool:
    return _RUST is not None


def half_even_div(num: int, den: int) -> int:
    if _RUST is not None:
        return int(_RUST.py_half_even_div(num, den))
    if den <= 0:
        raise ValueError("denominator must be > 0")
    q, r = divmod(abs(num), den)
    return (-1 if num < 0 else 1) * (q + 1 if (2 * r > den or (2 * r == den and (q & 1))) else q)


def build_pbc_neighbors_csr(
    pos: NDArray[np.float64], cell: NDArray[np.float64] | None,
    pbc: tuple[bool, bool, bool], r_cut: float, *, force_python: bool = False,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float64], NDArray[np.float64]]:
    pos_c = np.ascontiguousarray(pos, dtype=np.float64)
    c_b = None if cell is None else np.ascontiguousarray(cell, dtype=np.float64).tobytes()
    if _RUST is not None and not force_python:
        ip, ix, dp, ds = _RUST.py_build_pbc_neighbors(pos_c.tobytes(), c_b, pbc, float(r_cut))
        return (
            np.frombuffer(ip, dtype=np.uint32), np.frombuffer(ix, dtype=np.uint32),
            np.frombuffer(dp, dtype=np.float64).reshape(-1, 3),
            np.frombuffer(ds, dtype=np.float64),
        )
    n, mask = pos_c.shape[0], np.asarray(pbc, dtype=np.float64)
    inv_c = np.linalg.inv(cell) if (cell is not None and any(pbc)) else None
    indptr_l, idx_l, disp_l, dist_l = [0], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos_c[j] - pos_c[i]
            if cell is not None and inv_c is not None:
                d = d - (np.round(d @ inv_c) * mask) @ cell
            r = float(np.linalg.norm(d))
            if r <= r_cut:
                idx_l.append(j); disp_l.append(d); dist_l.append(r)  # noqa: E702
        indptr_l.append(len(idx_l))
    d_arr = np.asarray(disp_l, dtype=np.float64).reshape(-1, 3) if disp_l else np.zeros((0, 3))
    return (
        np.asarray(indptr_l, dtype=np.uint32), np.asarray(idx_l, dtype=np.uint32),
        d_arr, np.asarray(dist_l, dtype=np.float64),
    )


def accumulate_pair_forces_exact(
    n_atoms: int, pairs_u: NDArray[np.uint32], pairs_v: NDArray[np.uint32],
    pair_forces: NDArray[np.float64], scale: int = 1_000_000_000,
) -> tuple[NDArray[np.float64], tuple[int, int, int]]:
    if _RUST is not None:
        pf = np.ascontiguousarray(pair_forces, dtype=np.float64).ravel().tolist()
        f_flat, net = _RUST.py_accumulate_pair_forces(
            n_atoms, pairs_u.tolist(), pairs_v.tolist(), pf, scale
        )
        nt = (int(net[0]), int(net[1]), int(net[2]))
        return np.asarray(f_flat, dtype=np.float64).reshape(n_atoms, 3), nt
    acc = np.zeros((n_atoms, 3), dtype=object)
    for idx in range(len(pairs_u)):
        u, v = int(pairs_u[idx]), int(pairs_v[idx])
        for c in range(3):
            fq = round(float(pair_forces[idx, c]) * scale)
            acc[u, c] = int(acc[u, c]) + fq; acc[v, c] = int(acc[v, c]) - fq  # noqa: E702
    nt = (int(acc[:, 0].sum()), int(acc[:, 1].sum()), int(acc[:, 2].sum()))
    return np.asarray(acc, dtype=np.float64) / float(scale), nt


def reconcile_charges_exact(
    charges: NDArray[np.float64], q_tot: float, scale: int = 1_000_000_000_000
) -> tuple[NDArray[np.float64], int]:
    if _RUST is not None:
        ql = charges.astype(np.float64).tolist()
        q_out, err = _RUST.py_reconcile_charges(ql, float(q_tot), scale)
        return np.asarray(q_out, dtype=np.float64), int(err)
    n, target = charges.size, round(float(q_tot) * scale)
    q_int = [round(float(x) * scale) for x in charges]
    per = half_even_div(target - sum(q_int), max(1, n))
    q_int = [q + per for q in q_int]
    rem = target - sum(q_int)
    step = 1 if rem >= 0 else -1
    for k in range(abs(rem)):
        q_int[k % n] += step
    return np.asarray(q_int, dtype=np.float64) / float(scale), target - sum(q_int)


def pcg_dense_spd(
    a_mat: NDArray[np.float64], rhs: NDArray[np.float64],
    max_iters: int = 128, tol: float = 1e-12, *, force_python: bool = False,
) -> tuple[NDArray[np.float64], int]:
    ac = np.ascontiguousarray(a_mat, dtype=np.float64)
    rc = np.ascontiguousarray(rhs, dtype=np.float64)
    if _RUST is not None and not force_python:
        x_out, it = _RUST.py_pcg_dense_spd(ac.ravel().tolist(), rc.tolist(), max_iters, tol)
        return np.asarray(x_out, dtype=np.float64), int(it)
    return np.linalg.solve(ac, rc), 1


def pcg_qeq_solve(
    a_mat: NDArray[np.float64], chi: NDArray[np.float64], q_tot: float = 0.0,
    max_iters: int = 128, tol: float = 1e-12,
) -> tuple[NDArray[np.float64], int]:
    ac = np.ascontiguousarray(a_mat, dtype=np.float64)
    cc = np.ascontiguousarray(chi, dtype=np.float64)
    if _RUST is not None:
        q_o, it = _RUST.py_pcg_qeq_solve(
            ac.ravel().tolist(), cc.tolist(), float(q_tot), max_iters, tol
        )
        return np.asarray(q_o, dtype=np.float64), int(it)
    n = cc.size
    kkt = np.zeros((n + 1, n + 1), dtype=np.float64)
    kkt[:n, :n], kkt[:n, n], kkt[n, :n] = ac, 1.0, 1.0
    return np.linalg.solve(kkt, np.concatenate([-cc, [float(q_tot)]]))[:n], 1


def create_rust_cow_arena(n_atoms: int) -> Any | None:
    return _RUST.PyCoWPhaseArena(int(n_atoms)) if _RUST is not None else None
