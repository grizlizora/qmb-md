"""Gate 0: FP64 F=-grad E, O(3), live M13 channels & C^2 buffer force continuity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qmb_md import fixtures as fx
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.contracts import AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential


def central_fd_forces(
    energy_fn: object, state: AtomState, eps: float = 1e-6, atom_indices: list[int] | None = None
) -> torch.Tensor:
    assert callable(energy_fn)
    pos0 = state.positions.detach().to(torch.float64).clone()
    idxs = list(range(state.n_atoms)) if atom_indices is None else atom_indices
    fd = torch.zeros((len(idxs), 3), dtype=torch.float64)
    with torch.no_grad():
        for row, i in enumerate(idxs):
            for c in range(3):
                pp, pm = pos0.clone(), pos0.clone()
                pp[i, c] += eps; pm[i, c] -= eps  # noqa: E702
                ep = float(energy_fn(state.with_positions(pp)).item())
                em = float(energy_fn(state.with_positions(pm)).item())
                fd[row, c] = -(ep - em) / (2.0 * eps)
    return fd


def random_o3(seed: int, improper: bool = False) -> torch.Tensor:
    seed_everything(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    det = float(torch.linalg.det(q).item())
    if (det < 0.0 and not improper) or (det > 0.0 and improper):
        q[:, 0] *= -1.0
    return q


def test_gate0_fd_forces_adaptive_cutoff_pbc_and_buffer() -> None:
    """Verify ||F - (-grad_FD E)||_inf < 1e-6 eV/A on adaptive cutoff, PBC 64-water & ML/MM."""
    pot = QMBMDPotential(use_adaptive_cutoff=True)
    lig_st, lig_idx = fx.make_methanol_water_cluster()
    for st in (fx.make_water_dimer(2.91), fx.make_water_trimer(2.85), lig_st):
        _, f_m = pot.energy_and_forces(st)
        err = float((f_m - central_fd_forces(pot.energy, st)).abs().max().item())
        assert err < 1e-6, f"FD mismatch {err:.3e}"
    box = fx.make_water_box_64()
    _, f_box = pot.energy_and_forces(box)
    samp = [0, 1, 95]
    fd_box = central_fd_forces(pot.energy, box, atom_indices=samp)
    assert float((f_box[samp] - fd_box).abs().max().item()) < 1e-6
    buf = AdaptiveMLMMBuffer(pot, r_in=3.5, r_out=6.0, switch_mode="c2")
    _, f_b = buf.energy_and_forces(lig_st, lig_idx)
    fd_b = central_fd_forces(lambda s: buf.energy(s, lig_idx), lig_st)
    assert float((f_b - fd_b).abs().max().item()) < 1e-6


def test_gate0_o3_equivariance_live_chirality_and_negative_o3() -> None:
    """Verify O(3) equivariance < 1e-10, nonzero dE/dw_chir & bivector, plus broken-O(3) U4 test."""
    pot = QMBMDPotential()
    cage = fx.make_water_hexamers()["Cage"]
    e0, f0 = pot.energy_and_forces(cage)
    sh = torch.tensor([3.7, -2.1, 5.4], dtype=torch.float64)
    for improper, sd in ((False, 101), (True, 202)):
        rot = random_o3(sd, improper=improper)
        e1, f1 = pot.energy_and_forces(cage.with_positions(cage.positions @ rot.T + sh))
        e_ok = abs(float((e1 - e0).item())) < 1e-10
        assert e_ok and float((f1 - f0 @ rot.T).abs().max().item()) < 1e-10
    rot = random_o3(77, improper=False)
    e_brk0 = float((e0 + 0.1 * cage.positions[:, 0].sum()).item())
    e_brk1 = float((e0 + 0.1 * (cage.positions @ rot.T)[:, 0].sum()).item())
    assert abs(e_brk1 - e_brk0) > 1e-3
    pot.zero_grad()
    bd = pot.evaluate(cage)
    bd.e_tot.backward()
    gc, gb = pot.short_range.w_chir.grad, pot.short_range.w_biv.grad
    assert gc is not None and abs(float(gc.item())) > 1e-7
    assert gb is not None and abs(float(gb.item())) > 1e-4
    assert float(bd.bivector_cross.abs().max().item()) > 1e-3
    bd_r = pot.evaluate(cage.with_positions(cage.positions @ random_o3(303, True).T))
    assert float((bd_r.chirality + bd.chirality).abs().max().item()) < 1e-11


def test_gate0_c2_force_continuity_both_boundaries_and_negative_ramp() -> None:
    """Sweep ML/MM forces across BOTH R_in and R_out; C^2 smooth passes, C^0 linear ramp fails."""
    pot = QMBMDPotential()
    buf_c2 = AdaptiveMLMMBuffer(pot, r_in=3.0, r_out=4.5, switch_mode="c2")
    buf_lin = AdaptiveMLMMBuffer(pot, r_in=3.0, r_out=4.5, switch_mode="linear")
    c0, s0 = fx.water_monomer((0.0, 0.0, 0.0))
    center_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    mols = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    for boundary in (3.0, 4.5):
        f_c2, f_lin = [], []
        for d in torch.linspace(boundary - 0.08, boundary + 0.08, 17, dtype=torch.float64):
            c1, s1 = fx.water_monomer((float(d), 0.0, 0.0))
            pos_d = torch.tensor(np.vstack([c0, c1]), dtype=torch.float64)
            st = AtomState(pos_d, torch.tensor(s0 + s1), mol_ids=mols)
            f_c2.append(float(buf_c2.energy_and_forces(st, center_idx)[1][3, 0].item()))
            f_lin.append(float(buf_lin.energy_and_forces(st, center_idx)[1][3, 0].item()))
        df_c2 = max(abs(f_c2[i + 1] - f_c2[i]) for i in range(len(f_c2) - 1))
        d2f_c2 = max(abs(f_c2[i + 2] - 2 * f_c2[i + 1] + f_c2[i]) for i in range(len(f_c2) - 2))
        df_lin = max(abs(f_lin[i + 1] - f_lin[i]) for i in range(len(f_lin) - 1))
        assert d2f_c2 < 2e-3 and df_lin > 10.0 * df_c2
    dim = fx.make_water_dimer(2.91)
    _, ft = pot.energy_and_forces(dim)
    z_hat = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).expand_as(dim.positions)
    f_bad = ft + 1e-3 * torch.linalg.cross(dim.positions, z_hat)
    assert float((f_bad - central_fd_forces(pot.energy, dim)).abs().max().item()) > 1e-4
    with pytest.raises(FloatingPointError):
        bad = dim.positions.clone(); bad[0, 0] = float("nan")  # noqa: E702
        dim.with_positions(bad)
