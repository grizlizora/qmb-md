"""Gate 1: 64-water polarizable PBC NVE (100 steps), buffer reversibility, rRESPA & adQTB 300K."""

from __future__ import annotations

import torch

from qmb_md import integrators as ig
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_methanol_water_cluster, make_water_box_64, make_water_trimer
from qmb_md.immune_guard import ThymusImmuneGuard


def _sample_velocities(state: AtomState, temperature_k: float, seed: int) -> torch.Tensor:
    seed_everything(seed)
    masses = state.resolved_masses()
    sigma = torch.sqrt(KB_EV_PER_K * temperature_k / (masses * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)
    v = torch.randn(state.n_atoms, 3, dtype=torch.float64) * sigma
    return v - (masses.unsqueeze(-1) * v).sum(dim=0, keepdim=True) / masses.sum()


def test_gate1_polarizable_64_water_pbc_nve_100_steps() -> None:
    """100-step (25 fs) pure NVE on 64-water PBC box with use_polarization=True + reversibility."""
    pot = QMBMDPotential(use_polarization=True); pot.polarization.set_aspc(True)  # noqa: E702
    state = make_water_box_64(box_len=12.42)
    vel = _sample_velocities(state, temperature_k=250.0, seed=42)
    dt_fs = 0.25
    masses = state.resolved_masses()
    ep, f = pot.energy_and_forces(state)
    e0 = float((ep + ig.kinetic_energy_ev(vel, masses)).item())
    cur_s, cur_v, cur_f = state, vel, f
    totals = [e0]
    for _ in range(100):
        cur_s, cur_v, cur_f, ep = ig.velocity_verlet_step(
            cur_s, cur_v, cur_f, dt_fs, pot.energy_and_forces
        )
        totals.append(float((ep + ig.kinetic_energy_ev(cur_v, masses)).item()))
    max_osc = max(abs(x - e0) for x in totals) / (state.n_atoms * KB_EV_PER_K * 250.0)
    assert max_osc < 1e-2, f"64-water polarizable NVE oscillation {max_osc:.3e} kBT/atom"
    p_net = float((masses.unsqueeze(-1) * cur_v).sum(dim=0).abs().max().item())
    assert p_net < 1e-10, f"COM momentum drift {p_net:.3e}"
    pot.polarization.set_aspc(False)
    pos_err, vel_err = ig.cycle_residual(state, vel, 0.1, 5, pot.energy_and_forces)
    assert pos_err < 1e-10 and vel_err < 1e-10


def test_gate1_adaptive_buffer_cycle_residual_and_symplectic_scaling() -> None:
    """Exact time-reversibility (incl. U_immune) + O(dt^2) symplectic scaling & U4 check."""
    pot = QMBMDPotential()
    lig_st, lig_idx = make_methanol_water_cluster()
    imm = ThymusImmuneGuard(lambda_imm=0.05)
    imm.fit_from_states([lig_st], pot)
    imm.tau_self = 0.25
    pot_imm = QMBMDPotential(immune_guard=imm)
    buf = AdaptiveMLMMBuffer(pot_imm, r_in=3.5, r_out=5.5, switch_mode="c2")
    pos_err, vel_err = ig.cycle_residual(
        lig_st, _sample_velocities(lig_st, 150.0, 7), 0.05, 10,
        lambda s: buf.energy_and_forces(s, lig_idx),
    )
    assert pos_err < 1e-10 and vel_err < 1e-10 and float(pot_imm.evaluate(lig_st).e_immune) > 0.0
    # Full polarizable trimer O(dt^2) scaling + < 1e-4 kBT/atom NVE excursion
    tri = make_water_trimer(2.85)
    vt = _sample_velocities(tri, 150.0, 9)
    mt = tri.resolved_masses()

    def _excursion(dt: float, steps: int) -> float:
        ep, ff = pot.energy_and_forces(tri)
        e0, s, v, f, md = float((ep + ig.kinetic_energy_ev(vt, mt)).item()), tri, vt, ff, 0.0
        for _ in range(steps):
            s, v, f, ep = ig.velocity_verlet_step(s, v, f, dt, pot.energy_and_forces)
            md = max(md, abs(float((ep + ig.kinetic_energy_ev(v, mt)).item()) - e0))
        return md / (tri.n_atoms * KB_EV_PER_K * 150.0)

    d_coarse, d_fine = _excursion(0.05, 20), _excursion(0.025, 40)
    assert d_fine < 1e-4 and d_fine < 0.35 * d_coarse
    # U4 negative: non-conservative curl breaks NVE conservation
    def curl_f(st: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        ep, ff = pot.energy_and_forces(st)
        z_hat = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).expand_as(st.positions)
        return ep, ff + 0.05 * torch.linalg.cross(st.positions, z_hat)

    e0 = float((pot.energy(tri) + ig.kinetic_energy_ev(vt, mt)).item())
    s_b, v_b, f_b, bad_m = tri, vt, curl_f(tri)[1], 0.0
    for _ in range(15):
        s_b, v_b, f_b, ep_b = ig.velocity_verlet_step(s_b, v_b, f_b, 0.05, curl_f)
        bad_m = max(bad_m, abs(float((ep_b + ig.kinetic_energy_ev(v_b, mt)).item()) - e0))
    assert bad_m / (tri.n_atoms * KB_EV_PER_K * 150.0) > 1e-3


def test_gate1_rrespa_100_steps_and_adqtb_300k_equipartition() -> None:
    """Verify 100-step BAOAB-rRESPA (1 slow-eval/step) & adQTB 300K classical + proton ZPE boost."""
    pot_fast = QMBMDPotential(use_longrange=False, use_polarization=False, use_dispersion=False)
    pot_full = QMBMDPotential(); pot_full.polarization.set_aspc(True)  # noqa: E702
    tri = make_water_trimer(2.85)
    masses = tri.resolved_masses()
    slow_calls = [0]

    def slow_f(st: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        slow_calls[0] += 1
        pos = st.positions.detach().requires_grad_(True)
        bd = pot_full.evaluate(st.with_positions(pos), _need_inv16=False)
        e_sl = bd.e_lr + bd.e_pol + bd.e_disp
        return e_sl.detach(), (-torch.autograd.grad(e_sl, pos, create_graph=False)[0]).detach()
    f_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    def fast_f(st: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        if f_cache and torch.equal(f_cache[0][0], st.positions):
            return f_cache[0][1], f_cache[0][2]
        ef, ff = pot_fast.energy_and_forces(st)
        f_cache[:] = [(st.positions.detach().clone(), ef, ff)]
        return ef, ff
    v, s, f_slow, gen, r_temps = (
        _sample_velocities(tri, 300.0, 11), tri, None, torch.Generator().manual_seed(99), []
    )
    for _ in range(100):
        s, v, f_slow, _ = ig.baoab_rrespa_step(
            s, v, 0.20, 2, fast_f, slow_f,
            f_slow_in=f_slow, temperature_k=300.0, gamma_inv_fs=0.15, generator=gen,
        )
        r_temps.append(ig.instant_temperature_k(v, masses))
    assert slow_calls[0] == 101 and 255.0 <= sum(r_temps[40:]) / 60.0 <= 345.0
    no_h, v_test = torch.zeros(tri.n_atoms, dtype=torch.bool), _sample_velocities(tri, 300.0, 21)
    _, vm0, _, _, _ = ig.adqtb_step(
        tri, v_test, torch.zeros_like(v_test), 0.2, pot_fast.energy_and_forces, no_h,
        temperature_k=300.0, gamma_inv_fs=0.35, generator=torch.Generator().manual_seed(77),
    )
    _, vm1, _, _, _ = ig.adqtb_step(
        tri, v_test, torch.ones_like(v_test), 0.2, pot_fast.energy_and_forces, no_h,
        temperature_k=300.0, gamma_inv_fs=0.35, generator=torch.Generator().manual_seed(77),
    )
    assert float((vm1 - vm0).abs().max().item()) > 1e-4, "colored_mem must couple into v!"
    s_c, v_c, mem_c, f_c = tri, v_test, torch.zeros_like(v), None
    gen_c, c_temps = torch.Generator().manual_seed(21), []
    for _ in range(100):
        s_c, v_c, mem_c, f_c, _ = ig.adqtb_step(
            s_c, v_c, mem_c, 0.2, pot_fast.energy_and_forces, no_h,
            f_in=f_c, temperature_k=300.0, gamma_inv_fs=0.35, generator=gen_c,
        )
        c_temps.append(ig.instant_temperature_k(v_c, masses))
    avg_c = sum(c_temps[30:]) / 70.0
    assert 270.0 <= avg_c <= 330.0, f"adQTB classical temp out of 300K +/- 10%: {avg_c:.1f} K"
    s_q, v_q, mem_q, f_q = tri, _sample_velocities(tri, 300.0, 21), torch.zeros_like(v), None
    gen_q, q_temps = torch.Generator().manual_seed(21), []
    for _ in range(100):
        s_q, v_q, mem_q, f_q, _ = ig.adqtb_step(
            s_q, v_q, mem_q, 0.2, pot_fast.energy_and_forces, tri.species == 1,
            f_in=f_q, temperature_k=300.0, gamma_inv_fs=0.35, generator=gen_q,
        )
        q_temps.append(ig.instant_temperature_k(v_q, masses))
    assert (sum(q_temps[30:]) / 70.0) > 1.5 * avg_c
