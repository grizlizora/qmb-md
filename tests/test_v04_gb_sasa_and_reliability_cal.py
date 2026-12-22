"""Offline tests: variational GB+SASA FD forces, water-orthogonal cal & 50/50 split."""

from __future__ import annotations

import numpy as np
import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.gb_calibrator import freesolv_inv_var_weight, split_freesolv_50_50
from qmb_md.gb_sasa import GBSASASolvation
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.organic_calibrator import (
    WATER_PAULI_MASK,
    WeightedDimer,
    calibrate_organic_reliability,
)
from qmb_md.s22_parser import S22Entry


def _formamide_state() -> AtomState:
    pos = torch.tensor([
        [0.000, 0.000, 0.000], [1.212, 0.000, 0.000], [-0.690, 1.155, 0.000],
        [-0.550, -0.960, 0.000], [-1.695, 1.135, 0.000], [-0.195, 2.035, 0.000],
    ], dtype=torch.float64)
    return AtomState(pos, torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.int64))


def _methane_state() -> AtomState:
    pos = torch.tensor([
        [0.0, 0.0, 0.0], [0.629, 0.629, 0.629], [-0.629, -0.629, 0.629],
        [-0.629, 0.629, -0.629], [0.629, -0.629, -0.629],
    ], dtype=torch.float64)
    return AtomState(pos, torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64))


def test_gb_sasa_fd_force_conservation() -> None:
    """Verify variational GB+SASA central-FD force error < 1e-6 eV/A & polar/nonpolar signs."""
    assert PUZZLE_REGISTRY.get("long_range_fields", "gb_sasa") is GBSASASolvation
    hrf = HolographicReactionField(mode="gb_sasa")
    pot_gb = QMBMDPotential(use_polarization=True, holographic_rf=hrf)
    pot_vac = QMBMDPotential(use_polarization=True)
    st = _formamide_state()
    e_gb, f_gb = pot_gb.energy_and_forces(st)
    e_vac = pot_vac.energy(st)
    assert float(e_gb.item()) < float(e_vac.item())  # polar hydration stabilization
    ch4 = _methane_state()
    assert float(pot_gb.energy(ch4).item()) > float(pot_vac.energy(ch4).item())  # cavitation
    eps = 1e-6
    max_err = 0.0
    for i in range(st.n_atoms):
        for c in range(3):
            dp = torch.zeros_like(st.positions)
            dp[i, c] = eps
            ep = pot_gb.energy(st.with_positions(st.positions + dp))
            em = pot_gb.energy(st.with_positions(st.positions - dp))
            fd = -float((ep - em).item()) / (2.0 * eps)
            max_err = max(max_err, abs(float(f_gb[i, c].item()) - fd))
    assert max_err < 1e-6, f"GB+SASA FD force error {max_err:.3e} >= 1e-6 eV/A"


def _make_offline_dimers() -> list[WeightedDimer]:
    ch4 = np.array([
        [0.0, 0.0, 0.0], [0.629, 0.629, 0.629], [-0.629, -0.629, 0.629],
        [-0.629, 0.629, -0.629], [0.629, -0.629, -0.629],
    ], dtype=np.float64)
    nh3 = np.array([
        [0.0, 0.0, 0.0], [0.94, 0.0, 0.38], [-0.47, 0.81, 0.38], [-0.47, -0.81, 0.38],
    ], dtype=np.float64)
    form = np.array([
        [0.0, 0.0, 0.0], [1.21, 0.0, 0.0], [-0.69, 1.15, 0.0],
        [-0.55, -0.96, 0.0], [-1.70, 1.14, 0.0], [-0.20, 2.04, 0.0],
    ], dtype=np.float64)
    d1 = S22Entry(
        1, "T-1", "ch4_ch4", "Dispersion",
        ["C", "H", "H", "H", "H", "C", "H", "H", "H", "H"],
        np.vstack([ch4, ch4 + np.array([3.8, 0.0, 0.0])]), 5, -0.53,
    )
    d2 = S22Entry(
        2, "T-2", "nh3_nh3", "H-bonded",
        ["N", "H", "H", "H", "N", "H", "H", "H"],
        np.vstack([nh3, nh3 + np.array([3.1, 0.0, 0.0])]), 4, -3.15,
    )
    d3 = S22Entry(
        3, "T-3", "form_nh3", "H-bonded",
        ["C", "O", "N", "H", "H", "H", "N", "H", "H", "H"],
        np.vstack([form, nh3 + np.array([3.6, 0.0, 0.0])]), 6, -6.20,
    )
    return [WeightedDimer(d1, 1.0, "A24"), WeightedDimer(d2, 0.9, "BBI"), WeightedDimer(d3, 0.5, "HSG")]  # noqa: E501


def test_organic_calibrator_water_orthogonality_and_reliability_weights() -> None:
    """Verify 3-step reliability calibration drops loss while water anchor drift < 1e-12."""
    pot = QMBMDPotential(use_polarization=True)
    p0 = pot.short_range.pairs.pauli_log_a.detach().clone()
    rep = calibrate_organic_reliability(pot, _make_offline_dimers(), steps=3, lr=0.05)
    assert rep.zero_posthoc_offset is True
    assert rep.final_loss < rep.init_loss
    assert rep.water_anchor_drift_kcal < 1e-12
    p1 = pot.short_range.pairs.pauli_log_a.detach()
    water_mask = (1.0 - WATER_PAULI_MASK).bool()
    assert float((p1[water_mask] - p0[water_mask]).abs().max().item()) == 0.0


def test_freesolv_50_50_split_zero_overlap_and_inv_var_weights() -> None:
    """Verify deterministic 50/50 split has zero overlap, monotone inv-var weights & GB grads."""
    entries = [(f"mobley_{1000 + i}", f"mol_{i}", -0.2 * i) for i in range(60)]
    tr1, te1 = split_freesolv_50_50(entries)
    tr2, te2 = split_freesolv_50_50(entries)
    assert tr1 == tr2 and te1 == te2
    assert len(tr1) + len(te1) == len(entries) and len(tr1) > 15 and len(te1) > 15
    assert len({e[0] for e in tr1} & {e[0] for e in te1}) == 0
    w_lo, w_mid, w_hi = freesolv_inv_var_weight(0.1), freesolv_inv_var_weight(0.6), freesolv_inv_var_weight(2.0)  # noqa: E501
    assert w_lo > w_mid > w_hi

    hrf = HolographicReactionField(mode="gb_sasa")
    pot_gb = QMBMDPotential(use_polarization=True, holographic_rf=hrf)
    meoh = AtomState(
        torch.tensor([[0.0, 0.0, 0.0], [1.43, 0.0, 0.0], [1.78, 0.90, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89]], dtype=torch.float64),  # noqa: E501
        torch.tensor([6, 8, 1, 1, 1, 1], dtype=torch.int64),
    )
    nh3 = AtomState(
        torch.tensor([[0.0, 0.0, 0.0], [0.94, 0.0, 0.38], [-0.47, 0.81, 0.38], [-0.47, -0.81, 0.38]], dtype=torch.float64),  # noqa: E501
        torch.tensor([7, 1, 1, 1], dtype=torch.int64),
    )
    e = pot_gb.energy(_formamide_state(), allow_holographic=True) + pot_gb.energy(meoh, allow_holographic=True) + pot_gb.energy(nh3, allow_holographic=True)  # noqa: E501
    assert hrf.gb_sasa is not None
    gb = hrf.gb_sasa
    params = [gb.gamma_cav, gb.c_disp, gb.c_pi, gb.c_don_oh, gb.c_don_nh, gb.c_acc_o, gb.c_acc_n, gb.c_gb]  # noqa: E501
    grads = torch.autograd.grad(e, params)
    for g in grads:
        assert torch.isfinite(g).all() and float(g.abs().item()) > 1e-10
