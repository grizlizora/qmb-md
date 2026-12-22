"""Regression suite: adQTB-r harmonic KE stability, Quorum deep-cloning & calibrator (W4)."""

from __future__ import annotations

import copy

import torch

from qmb_md import fixtures as fx
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.adqtb_r import AdQTBRThermostat, theta_quantum_ev
from qmb_md.calibrator import calibrate_potential
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.governors import QarziteRadiusGovernor
from qmb_md.integrators import kinetic_energy_ev
from qmb_md.md_driver import QMBMDDriver
from qmb_md.quorum_replicas import QuorumReplicaEnsemble, ReplicaSlot


def test_adqtb_r_frequency_selectivity_harmonic_ke_and_freeze() -> None:
    """Verify O-H PSD boost, 3D harmonic oscillator KE within +/-20% of exact, & freeze()."""
    tri = fx.make_water_trimer(2.85)
    pot_f = QMBMDPotential(use_longrange=False, use_polarization=False, use_dispersion=False)
    qtb = AdQTBRThermostat(
        tri.n_atoms, dt_fs=0.25, n_seg=32, temperature_k=300.0, gamma0_inv_fs=0.02, seed=11
    )
    _, psd = qtb.noise_power_spectrum(tri.resolved_masses())
    assert float(psd[1].item()) > 1.8 * float(psd[0].item())  # O-H stretch ZPE boost
    assert float(psd[-4:].mean().item()) < 0.05 * float(psd[1].item())  # UV cutoff above 1.2 fs^-1
    s, v, f = tri, torch.zeros_like(tri.positions), None
    for _ in range(36):
        s, v, f, _ = qtb.step(s, v, pot_f.energy_and_forces, f_in=f)
    qtb.freeze()
    g_frozen = qtb.gamma_r.clone()
    for _ in range(36):
        s, v, f, _ = qtb.step(s, v, pot_f.energy_and_forces, f_in=f)
    assert qtb.blocks_completed >= 2 and torch.equal(qtb.gamma_r, g_frozen)
    # P1-2 regression: 3D harmonic oscillator (omega0=0.5 fs^-1) adapted KE within +/-20% of exact
    n_osc, omega0 = 12, 0.5
    m_eff = 1.008 * AMU_TO_EV_FS2_ANG2
    k_sp = m_eff * (omega0 ** 2)

    def _harm_ef(st: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        p = st.positions
        return 0.5 * k_sp * (p * p).sum(), -k_sp * p

    st_h = AtomState(
        torch.zeros((n_osc, 3), dtype=torch.float64), torch.ones(n_osc, dtype=torch.int64)
    )
    qtb_h = AdQTBRThermostat(
        n_osc, dt_fs=0.25, n_seg=64, temperature_k=300.0, gamma0_inv_fs=0.02,
        adapt_rate=0.15, seed=42,
    )
    vh, fh, kes = torch.zeros((n_osc, 3), dtype=torch.float64), None, []
    for step in range(448):
        st_h, vh, fh, _ = qtb_h.step(st_h, vh, _harm_ef, f_in=fh)
        if step >= 192:
            kes.append(float(kinetic_energy_ev(vh, st_h.resolved_masses()).item()) / (3 * n_osc))
    exact_ke = 0.5 * float(theta_quantum_ev(torch.tensor([omega0], dtype=torch.float64), 300.0))
    ratio = (sum(kes) / len(kes)) / exact_ke
    assert 0.80 <= ratio <= 1.20, f"adQTB-r harmonic KE ratio={ratio:.3f} outside [0.80, 1.20]"


def test_quorum_replicas_deep_clone_weight_conservation_and_calibrator() -> None:
    """Verify sum(w)==1, unbiased mean, unique cloned driver objects & monotonic calibrator."""
    sp = torch.tensor([8], dtype=torch.int64)
    init_cvs = [0.0, 0.05, 0.10, 2.0, 4.0]
    true_mean = sum(init_cvs) / len(init_cvs)
    trial_means = []
    for sd in range(1, 25):
        slots = [
            ReplicaSlot(
                AtomState(torch.tensor([[x, 0.0, 0.0]], dtype=torch.float64), sp),
                torch.zeros((1, 3), dtype=torch.float64), 1.0 / len(init_cvs), x, replica_id=i,
            )
            for i, x in enumerate(init_cvs)
        ]
        ens = QuorumReplicaEnsemble(
            slots, cv_fn=lambda st: float(st.positions[0, 0].item()),
            step_fn=lambda rep: (rep.state, rep.velocities), seed=sd,
        )
        tel = ens.run_cycle(n_md_steps=1, resample=True)
        assert abs(tel.weight_sum - 1.0) < 1e-14 and tel.splits == 1 and tel.merges == 1
        trial_means.append(tel.weighted_cv_mean)
    assert abs(sum(trial_means) / len(trial_means) - true_mean) < 0.05
    # P1-3 regression: deep-cloned QMBMDDriver replicas MUST have distinct arena/governor/buffer
    pot = QMBMDPotential(use_longrange=False, use_polarization=False, use_dispersion=False)
    lig, lig_idx = fx.make_methanol_water_cluster()
    buf0 = AdaptiveMLMMBuffer(pot, r_in=3.5, r_out=5.0)
    cvs_init = [0.0, 0.05, 0.10, 3.0]
    d_slots = []
    for i, shift in enumerate(cvs_init):
        pos_i = lig.positions.clone()
        pos_i[:, 0] += shift
        buf_i = copy.copy(buf0)
        drv_i = QMBMDDriver(
            buf_i, lig_idx, QarziteRadiusGovernor(), dt_outer_fs=0.1, n_inner=1, seed=i
        )
        d_slots.append(
            ReplicaSlot(lig.with_positions(pos_i), torch.zeros_like(pos_i), 0.25, shift, drv_i, i)
        )
    d_ens = QuorumReplicaEnsemble(
        d_slots, cv_fn=lambda st: float(st.positions[0, 0].item()),
        step_fn=lambda rep: (rep.state, rep.velocities), seed=9,
    )
    for _ in range(3):
        d_ens.run_cycle(n_md_steps=1, resample=True)
    drvs = [r.driver for r in d_ens.replicas]
    assert all(d is not None for d in drvs)
    assert len({id(d.arena) for d in drvs if d is not None}) == 4
    assert len({id(d.governor) for d in drvs if d is not None}) == 4
    assert len({id(d.buffer) for d in drvs if d is not None}) == 4
    assert drvs[0] is not None and drvs[1] is not None
    drvs[0].buffer.set_radii(4.2, 6.2)
    assert abs(drvs[1].buffer.r_in - 4.2) > 0.1
    # P2 regression: calibrator apples-to-apples final_loss <= initial_loss
    cal_rep = calibrate_potential(QMBMDPotential(), steps=3)
    assert cal_rep.final_loss <= cal_rep.initial_loss
