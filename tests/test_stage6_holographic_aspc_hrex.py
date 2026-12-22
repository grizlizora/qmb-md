"""Stage 6 tests: Holographic 2D RF (Born/FD/SAMPL), ASPC warm-start PCG & 4D-HREX/Crooks."""

from __future__ import annotations

import torch

from qmb_md import integrators as ig
from qmb_md.constants import KE_EV_ANG
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_methanol_water_cluster, make_water_box_64
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.host_guest_fixtures import make_menh3_water_cluster
from qmb_md.hrex_4d import estimate_dg_crooks_work, run_4d_hrex_bar
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.sampl_suite import evaluate_sampl_18c6_suite

_POT = QMBMDPotential(use_polarization=True)


def test_holographic_boundary_born_exactness_fd_forces_and_sampl_gain() -> None:
    """Verify exact analytical Born energy (<1e-12), smooth FD forces (<1e-6) & SAMPL RMSE drop."""
    rf_fix = HolographicReactionField(eps_ext=78.4, r_cav_ang=5.0)
    st1 = AtomState(
        torch.zeros((1, 3), dtype=torch.float64), torch.tensor([11], dtype=torch.int64),
        charges=torch.tensor([1.0], dtype=torch.float64), total_charge=1.0,
    )
    e_born = float(rf_fix(st1, torch.tensor([1.0], dtype=torch.float64), torch.zeros((1, 3), dtype=torch.float64)).item())  # noqa: E501
    e_exact = -0.5 * KE_EV_ANG * (1.0 - 1.0 / 78.4) / 5.0
    assert abs(e_born - e_exact) < 1e-12, f"Born mismatch: {abs(e_born - e_exact):.3e} eV"

    # Central FD forces on charged CH3NH3+ + 4 H2O droplet with smooth differentiable R_cav
    drop, _ = make_menh3_water_cluster(n_waters=4, seed=2026)
    pot_h = QMBMDPotential(
        use_polarization=True, holographic_rf=HolographicReactionField(eps_ext=78.4, r_pad=1.4)
    )
    _, f_auto = pot_h.energy_and_forces(drop)
    assert bool(torch.isfinite(f_auto).all())
    pot_h.polarization.set_aspc(True)
    eps = 1e-6
    f_fd = torch.zeros_like(drop.positions)
    with torch.no_grad():
        for i in range(drop.n_atoms):
            for d in range(3):
                pp = drop.positions.clone(); pp[i, d] += eps  # noqa: E702
                pm = drop.positions.clone(); pm[i, d] -= eps  # noqa: E702
                f_fd[i, d] = -(pot_h.energy(drop.with_positions(pp)) - pot_h.energy(drop.with_positions(pm))) / (2.0 * eps)  # noqa: E501
    err = float((f_auto - f_fd).abs().max().item())
    assert err < 1e-6, f"Holographic SCRF FD force error {err:.3e} eV/A >= 1e-6"

    # Holographic boundary strictly reduces SAMPL RMSE on 8-water droplet with zero post-hoc offset
    rep_vac = evaluate_sampl_18c6_suite(
        _POT, n_waters=8, n_windows=2, steps_per_win=1, use_holographic_rf=False, seed=2026
    )
    rep_hol = evaluate_sampl_18c6_suite(
        _POT, n_waters=8, n_windows=2, steps_per_win=1, use_holographic_rf=True, seed=2026
    )
    assert rep_hol.zero_posthoc_offset is True and rep_hol.cation_beats_neutral is True
    assert rep_hol.rmse_kcal < rep_vac.rmse_kcal - 1.0, (
        f"Expected holographic RMSE drop: {rep_hol.rmse_kcal:.3f} vs {rep_vac.rmse_kcal:.3f}"
    )


def test_aspc_warm_start_reduces_pcg_iters_and_preserves_nve() -> None:
    """Verify 12-step 64-water PBC NVE energy parity < 1e-9 eV & strictly fewer PCG iterations."""
    st0 = make_water_box_64(box_len=12.42)
    seed_everything(42)
    m = st0.resolved_masses()
    sig = torch.sqrt(KB_EV_PER_K * 250.0 / (m * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)
    v0 = torch.randn(st0.n_atoms, 3, dtype=torch.float64) * sig
    v0 = v0 - (m.unsqueeze(-1) * v0).sum(0, keepdim=True) / m.sum()

    def _run(use_aspc: bool) -> tuple[list[float], list[int]]:
        _POT.polarization.set_aspc(use_aspc)
        try:
            ep, f = _POT.energy_and_forces(st0)
            s, v, es, its = st0, v0.clone(), [float(ep.item())], []
            for _ in range(12):
                s, v, f, ep = ig.velocity_verlet_step(s, v, f, 0.25, _POT.energy_and_forces)
                es.append(float(ep.item()))
                its.append(_POT.polarization.last_pcg_iters)
            return es, its
        finally:
            _POT.polarization.set_aspc(False)

    e_cold, it_cold = _run(False)
    e_aspc, it_aspc = _run(True)
    max_de = max(abs(a - b) for a, b in zip(e_cold, e_aspc, strict=True))
    mean_cold, mean_aspc = sum(it_cold) / len(it_cold), sum(it_aspc) / len(it_aspc)
    assert max_de < 1e-9, f"ASPC NVE energy parity mismatch: {max_de:.3e} eV"
    assert mean_aspc < mean_cold, f"ASPC PCG iters {mean_aspc:.2f} >= cold {mean_cold:.2f}"


def test_4d_hrex_swaps_and_crooks_bidirectional_work() -> None:
    """Verify live 4D-HREX Metropolis swaps & Crooks bidirectional work sign/overlap parity."""
    st, sol_idx = make_methanol_water_cluster()
    lifted = Lifted4DPotential(_POT, sol_idx, w_max=6.5)
    hrex = run_4d_hrex_bar(
        lifted, st, n_windows=4, n_cycles=3, steps_per_cycle=2, temperature_k=300.0, seed=2026
    )
    assert hrex.zero_posthoc_offset is True
    assert hrex.n_swaps_attempted > 0 and hrex.swap_acceptance_rate > 0.0
    assert hrex.min_overlap > 0.1
    assert torch.isfinite(torch.tensor(hrex.dg_bar_kcal))

    with torch.no_grad(): lifted.energy(st.with_positions(st.positions * 1.05), 3.0)  # noqa: E701
    crooks = estimate_dg_crooks_work(
        lifted, st, n_paths=3, n_steps=5, temperature_k=300.0, seed=2026
    )
    crooks_fresh = estimate_dg_crooks_work(
        Lifted4DPotential(_POT, sol_idx, w_max=6.5), st, n_paths=3, n_steps=5, temperature_k=300.0, seed=2026  # noqa: E501
    )
    assert abs(crooks.dg_crooks_kcal - crooks_fresh.dg_crooks_kcal) < 1e-12
    assert abs(crooks.mean_w_fwd_kcal - crooks_fresh.mean_w_fwd_kcal) < 1e-12
    assert crooks.zero_posthoc_offset is True
    assert torch.isfinite(torch.tensor(crooks.dg_crooks_kcal))
    assert crooks.overlap > 0.05
    assert (crooks.dg_crooks_kcal < 0.0) == (hrex.dg_bar_kcal < 0.0), (
        f"Crooks sign mismatch vs HREX BAR: crooks={crooks.dg_crooks_kcal:.3f}, hrex={hrex.dg_bar_kcal:.3f}"  # noqa: E501
    )
