"""Stage 3 CI: Condensed-phase liquid calibrator (Gate 3) & 18c6+MeNH3+ binding cycle (Gate 4)."""

from __future__ import annotations

import copy
import math

import torch

from qmb_md import fixtures as fx
from qmb_md import observables as obs
from qmb_md.binding_cycle import (
    RestrainedLifted4DPotential,
    estimate_host_guest_dg_bind,
    flat_bottom_restraint_energy,
    standard_state_restraint_kcal,
)
from qmb_md.condensed_calibrator import (
    calibrate_condensed_phase,
    condensed_calibration_loss,
    make_relaxed_water_box,
)
from qmb_md.contracts import KB_EV_PER_K, KCAL_PER_EV
from qmb_md.energy_head import QMBMDPotential
from qmb_md.host_guest_fixtures import (
    build_18_crown_6,
    build_methylammonium,
    make_18c6_menh3_complex,
    make_menh3_water_cluster,
)
from qmb_md.lifting_4d import Lifted4DPotential

_BASE_POT = QMBMDPotential(use_polarization=True)


def test_condensed_calibration_improves_dh_vap_and_preserves_gate2() -> None:
    """Relaxed liquid box removes g_OO>10 spike; differentiable loss improves dH_vap & Gate 2."""
    box = make_relaxed_water_box(n_side=4, sd_steps=8, seed=2026)
    assert box.cell is not None
    pot = copy.deepcopy(_BASE_POT)
    e0, f0 = pot.energy_and_forces(box)
    assert torch.isfinite(e0) and torch.isfinite(f0).all()
    r_oo, g_oo = obs.compute_rdf([box.positions], box.species, [box.cell], box.pbc, 8, 8, r_max=6.0)
    assert float(g_oo.max().item()) < 10.0 and float(r_oo[int(torch.argmax(g_oo))].item()) > 2.2
    # Verify pressure term in condensed_calibration_loss is genuinely differentiable (P2-1)
    box_s = fx.make_water_box_n(2)
    pot.short_range.pairs.pauli_log_a.grad = None
    loss_t, _, p_bar, _, _, _ = condensed_calibration_loss(pot, box_s, eval_force_only=True)
    loss_t.backward()  # type: ignore[no-untyped-call]
    assert math.isfinite(p_bar) and pot.short_range.pairs.pauli_log_a.grad is not None
    rep = calibrate_condensed_phase(pot, box, steps=3, lr=3e-4, seed=2026)
    assert rep.final_loss <= rep.initial_loss
    assert abs(rep.final_dh_vap_kcal - 10.52) <= abs(rep.initial_dh_vap_kcal - 10.52)
    assert rep.hexamer_order_ok is True


def test_host_guest_18c6_menh3_restraint_and_binding_cycle() -> None:
    """Verify 18c6+MeNH3+ geometry, PBC restraint, NQE cancellation & exact binding-cycle sign."""
    p_h, s_h, b_h = build_18_crown_6()
    p_g, s_g, b_g = build_methylammonium()
    assert p_h.shape == (42, 3) and int((s_h == 8).sum()) == 6 and b_h.shape == (42, 2)
    assert p_g.shape == (8, 3) and int((s_g == 7).sum()) == 1 and b_g.shape == (7, 2)
    st_c, g_c, h_c = make_18c6_menh3_complex(n_waters=12, seed=2026)
    st_s, g_s = make_menh3_water_cluster(n_waters=12, seed=2026)
    assert st_c.total_charge == 1.0 and st_s.total_charge == 1.0
    assert st_c.mol_ids is not None and st_s.mol_ids is not None
    for st in (st_c, st_s):
        d = torch.cdist(st.positions, st.positions)
        inter = st.mol_ids[:, None] != st.mol_ids[None, :]
        assert float(d[inter].min().item()) >= 1.5
    pos_c = st_c.positions.detach().requires_grad_(True)
    bd_c = _BASE_POT.evaluate(st_c.with_positions(pos_c))
    fc = -torch.autograd.grad(bd_c.e_tot, pos_c)[0]
    assert torch.isfinite(bd_c.e_tot) and torch.isfinite(fc).all()
    assert abs(float(bd_c.charges[h_c].sum().item())) < 1e-10
    assert abs(float(bd_c.charges[g_c].sum().item()) - 1.0) < 1e-10
    # Exact analytical Gaussian (r0=0) AND r0=2.0 quadrature standard-state restraint (< 1e-10)
    k_r, kbt = 0.25, KB_EV_PER_K * 300.0
    ref_rest = -kbt * math.log(((2.0 * math.pi * kbt / k_r) ** 1.5) / 1660.539) * KCAL_PER_EV
    assert abs(standard_state_restraint_kcal(0.0, k_r, 300.0) - ref_rest) < 1e-10
    rg = torch.linspace(0.0, 10.0, 2001, dtype=torch.float64)
    v_q = float(torch.trapezoid(4.0 * math.pi * rg * rg * torch.exp(-0.5 * k_r * torch.relu(rg - 2.0).pow(2) / kbt), rg).item())  # noqa: E501
    ref_r2 = -kbt * math.log(v_q / 1660.539) * KCAL_PER_EV
    assert abs(standard_state_restraint_kcal(2.0, k_r, 300.0) - ref_r2) < 1e-10
    # PBC minimum-image restraint wraps periodic image back to r = 0 (P2-2)
    cell10 = torch.eye(3, dtype=torch.float64) * 10.0
    pos_pbc = torch.tensor([[0.2, 0.0, 0.0], [10.2, 0.0, 0.0]], dtype=torch.float64)
    u_pbc = flat_bottom_restraint_energy(
        pos_pbc, torch.tensor([1]), torch.tensor([0]), 0.5, 1.0, cell=cell10, pbc=(True, True, True)
    )
    assert float(u_pbc.item()) < 1e-12
    # Restraint cancels identically in E(0) - E(w_max) even when r > r0 (P1-1)
    l_r = RestrainedLifted4DPotential(_BASE_POT, g_c, h_c, r0_ang=0.5, k_ev_ang2=0.5, w_max=6.5)
    l_u = Lifted4DPotential(_BASE_POT, g_c, w_max=6.5)
    with torch.no_grad():
        du_r = float((l_r.energy(st_c, 0.0) - l_r.energy(st_c, l_r.w_max)).item())
        du_u = float((l_u.energy(st_c, 0.0) - l_u.energy(st_c, l_u.w_max)).item())
    assert abs(du_r - du_u) < 1e-12
    rep = estimate_host_guest_dg_bind(
        _BASE_POT, st_c, g_c, h_c, st_s, g_s, n_windows=5, steps_per_win=2,
        include_nqe=True, nqe_steps=4, seed=2026,
    )
    assert rep.min_overlap_complex > 0.1 and rep.min_overlap_solvent > 0.1
    # Exact coupling-convention thermodynamic cycle sign (P0-1)
    cycle_diff = abs(
        rep.dg_bind_kcal - (rep.dg_complex_bar_kcal - rep.dg_solvent_bar_kcal + rep.dg_rest_kcal)
    )
    assert cycle_diff < 1e-12
    # Sign-direction check: more negative dG_complex by dE < 0 lowers dG_bind by dE
    dg_more_fav = (rep.dg_complex_bar_kcal - 2.0) - rep.dg_solvent_bar_kcal + rep.dg_rest_kcal
    assert abs((dg_more_fav - rep.dg_bind_kcal) - (-2.0)) < 1e-12
    assert math.isfinite(rep.dg_bind_nqe_kcal) and rep.zero_posthoc_offset is True
