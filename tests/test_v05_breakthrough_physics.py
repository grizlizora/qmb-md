"""Offline tests: Cubic Thole, angular H-bonds, NSD Gaussian-GB, heavy Pauli & sigma-hole."""

from __future__ import annotations

import numpy as np
import torch

from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_dimer, water_monomer
from qmb_md.gb_sasa import GBSASASolvation
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.pair_helpers import pi_sqe_mask
from qmb_md.topology import infer_topology


def _central_fd_max_err(pot: QMBMDPotential, st: AtomState, eps: float = 1e-6) -> float:
    _, f_an = pot.energy_and_forces(st)
    max_err = 0.0
    for i in range(st.n_atoms):
        for c in range(3):
            dp = torch.zeros_like(st.positions); dp[i, c] = eps  # noqa: E702
            ep = pot.energy(st.with_positions(st.positions + dp))
            em = pot.energy(st.with_positions(st.positions - dp))
            max_err = max(max_err, abs(float(f_an[i, c].item()) + float((ep - em).item()) / (2.0 * eps)))  # noqa: E501
    return max_err


def _formic_acid_dimer() -> AtomState:
    pos = torch.tensor([
        [-1.89, 0.00, 0.0], [-1.25, 1.07, 0.0], [-1.37, -1.21, 0.0],
        [-2.98, 0.02, 0.0], [-0.39, -1.16, 0.0],
        [1.89, 0.00, 0.0], [1.25, -1.07, 0.0], [1.37, 1.21, 0.0],
        [2.98, -0.02, 0.0], [0.39, 1.16, 0.0],
    ], dtype=torch.float64)
    return AtomState(pos, torch.tensor([6, 8, 8, 1, 1, 6, 8, 8, 1, 1], dtype=torch.int64))


def test_cubic_thole_angular_hb_and_water_invariance() -> None:
    """Verify Formic Acid FD < 1e-7, Methanol(+1)+4H2O 0 charge leak & water dimer invariance."""
    pot = QMBMDPotential(use_polarization=True)
    fa = _formic_acid_dimer()
    assert _central_fd_max_err(pot, fa) < 1e-7

    # Protonated methanol (CH3OH2+) + 4 waters: net charge on each water must remain 0 (< 1e-12)
    meth_p = np.array([
        [0.0, 0.0, 0.0], [1.46, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89],
        [-0.36, -0.51, -0.89], [1.85, 0.88, 0.0], [1.85, -0.88, 0.0],
    ], dtype=np.float64)
    meth_s = [6, 8, 1, 1, 1, 1, 1]
    coords, specs = [meth_p], list(meth_s)
    for org in ((4.2, 0.0, 0.0), (0.0, 4.2, 0.0), (-4.2, 0.0, 0.0), (0.0, -4.2, 0.0)):
        cw, sw = water_monomer(org, np.eye(3))
        coords.append(cw); specs.extend(sw)  # noqa: E702
    st_mix = AtomState(
        torch.tensor(np.vstack(coords), dtype=torch.float64),
        torch.tensor(specs, dtype=torch.int64), total_charge=1.0,
    )
    q_raw = pot.evaluate(st_mix, _need_inv16=False).charges.detach()
    assert abs(float(q_raw[:7].sum().item()) - 1.0) < 1e-12
    assert all(abs(float(q_raw[7 + 3 * w : 10 + 3 * w].sum().item())) < 1e-12 for w in range(4))
    assert abs(float(pot.evaluate(st_mix).charges.sum().item()) - 1.0) < 1e-12

    w2 = make_water_dimer(2.91)
    with torch.no_grad():
        e2 = float(pot.energy(w2).item())
        e1 = float(pot.energy(AtomState(w2.positions[:3], w2.species[:3])).item())
        e1b = float(pot.energy(AtomState(w2.positions[3:], w2.species[3:])).item())
    de = (e2 - e1 - e1b) * KCAL_PER_EV
    assert abs(de - (-5.027)) < 0.002


def test_gaussian_gb_nsd_and_fd_forces() -> None:
    """Verify max_eig(J_Gauss) <= 1e-12 on piperidine ring & Formamide GB+SASA FD < 1e-7."""
    # Piperidine-like 6-membered chair ring (N + 5 C + 11 H)
    ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.stack([1.45 * np.cos(ang), 1.45 * np.sin(ang), 0.25 * ((-1.0) ** np.arange(6))], -1)
    h_pos = [ring[0] + np.array([0.85, 0.0, 0.55])]
    for i in range(1, 6):
        rad = ring[i] / np.linalg.norm(ring[i])
        h_pos.append(ring[i] + 0.95 * rad + np.array([0.0, 0.0, 0.5]))
        h_pos.append(ring[i] + 0.45 * rad + np.array([0.0, 0.0, -0.95]))
    pip = AtomState(
        torch.tensor(np.vstack([ring, np.vstack(h_pos)]), dtype=torch.float64),
        torch.tensor([7, 6, 6, 6, 6, 6] + [1] * 11, dtype=torch.int64),
    )
    j_g = GBSASASolvation().gb_kernel(pip)
    max_eig = float(torch.linalg.eigvalsh(j_g).max().item())
    assert max_eig <= 1e-12, f"Gaussian-GB not NSD: max_eig = {max_eig:.3e}"

    form = AtomState(
        torch.tensor([
            [0.000, 0.000, 0.000], [1.212, 0.000, 0.000], [-0.690, 1.155, 0.000],
            [-0.550, -0.960, 0.000], [-1.695, 1.135, 0.000], [-0.195, 2.035, 0.000],
        ], dtype=torch.float64),
        torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.int64),
    )
    pot_gb = QMBMDPotential(
        use_polarization=True, holographic_rf=HolographicReactionField(mode="gb_sasa")
    )
    _, f_gb = pot_gb.energy_and_forces(form)
    assert float(f_gb.sum(dim=0).abs().max().item()) < 1e-12
    assert _central_fd_max_err(pot_gb, form) < 1e-7


def test_universal_heavy_pauli_sigma_hole_and_sulfone_sqe() -> None:
    """Verify I-I repulsion at 3.0 A, 0.25 A clash guard, C-I>C-Br>C-Cl>C-F=0 & DMSO2 pi_t."""
    pot = QMBMDPotential(use_polarization=True)
    ii = AtomState(
        torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([53, 53], dtype=torch.int64),
        mol_ids=torch.tensor([0, 1], dtype=torch.int64),
        bonds=torch.zeros((0, 2), dtype=torch.int64),
    )
    assert float(pot.energy(ii).item()) > 0.0

    clash = AtomState(
        torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([17, 17], dtype=torch.int64),
        mol_ids=torch.tensor([0, 1], dtype=torch.int64),
        bonds=torch.zeros((0, 2), dtype=torch.int64),
    )
    e_cl = float(pot.energy(clash).item())
    assert np.isfinite(e_cl) and e_cl > 1e3

    q_norms: dict[int, float] = {}
    for z, r_cx in ((9, 1.38), (17, 1.77), (35, 1.94), (53, 2.14)):
        st_cx = AtomState(
            torch.tensor([
                [0.0, 0.0, 0.0], [r_cx, 0.0, 0.0],
                [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89],
            ], dtype=torch.float64),
            torch.tensor([6, z, 1, 1, 1], dtype=torch.int64),
        )
        sr = pot.short_range(st_cx)
        q_norms[z] = float(sr.quads_perm[1].norm().item())
    assert q_norms[53] > q_norms[35] > q_norms[17] > q_norms[9] and q_norms[53] > 20.0 * q_norms[9]

    dmso2 = AtomState(
        torch.tensor([
            [0.0, 0.0, 0.0], [0.0, 1.25, 0.78], [0.0, -1.25, 0.78],
            [1.48, 0.0, -1.00], [-1.48, 0.0, -1.00],
        ], dtype=torch.float64),
        torch.tensor([16, 8, 8, 6, 6], dtype=torch.int64),
    )
    tp = infer_topology(dmso2)
    pi_m = pi_sqe_mask(dmso2.species, tp.bonds[:, 0], tp.bonds[:, 1], dmso2.n_atoms)
    assert int(pi_m.sum().item()) == 2
