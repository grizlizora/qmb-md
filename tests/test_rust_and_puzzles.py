"""Rust PyO3 guards, mixed-PBC, N>=1000 matrix-free scaling, ImmuneGuard & CoWFastLinear."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md import governors as gv
from qmb_md import rust_bridge as rb
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.contracts import AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_methanol_water_cluster, make_water_box_n, make_water_dimer
from qmb_md.immune_guard import ThymusImmuneGuard
from qmb_md.md_driver import QMBMDDriver
from qmb_md.nullspace_adapter import CoWFastLinear


def test_rust_hardened_guards_and_exact_accumulators() -> None:
    """Verify Rust PyO3 error guards (NaN, non-SPD, double commit, i128::MIN)."""
    assert rb.rust_backend_available()
    assert rb.half_even_div(-(1 << 127), 1) == -(1 << 127)
    with pytest.raises(ValueError):
        rb.half_even_div(5, 0)
    with pytest.raises(ValueError):
        u0, v1 = np.array([0], np.uint32), np.array([1], np.uint32)
        rb.accumulate_pair_forces_exact(2, u0, v1, np.array([[float("nan"), 0.0, 0.0]]))
    with pytest.raises(ValueError):
        rb.pcg_dense_spd(np.array([[-1.0]]), np.array([1.0]))
    arena = rb.create_rust_cow_arena(2)
    assert arena is not None
    with pytest.raises(ValueError):
        arena.commit_point_b(1, 0.0)
    arena.stage_point_b([0.0] * 6, [0.0] * 6)
    arena.commit_point_b(1, -1.0)
    with pytest.raises(ValueError):
        arena.commit_point_b(2, -1.0)
    q, err = rb.reconcile_charges_exact(np.array([-0.8341, 0.4172, 0.4173]), 0.0)
    assert err == 0 and abs(float(q.sum())) < 1e-15


def test_rust_triclinic_mixed_pbc_and_n1000_matrix_free_scale() -> None:
    """Verify skewed/mixed-PBC Rust parity + N=1029 matrix-free run without O(N^2)/O(N^3) OOM."""
    rng = np.random.default_rng(123)
    cell = np.array([[8.5, 0.0, 0.0], [3.2, 7.8, 0.0], [1.4, 2.1, 8.2]], dtype=np.float64)
    pos = (rng.random((24, 3)) @ cell).astype(np.float64)
    for r_cut in (3.2, 5.2):
        ip_r, ix_r, dp_r, ds_r = rb.build_pbc_neighbors_csr(pos, cell, (True, True, True), r_cut)
        ip_p, ix_p, dp_p, ds_p = rb.build_pbc_neighbors_csr(
            pos, cell, (True, True, True), r_cut, force_python=True
        )
        assert np.array_equal(ip_r, ip_p) and np.array_equal(ix_r, ix_p)
        assert float(np.abs(dp_r - dp_p).max()) < 1e-12 and float(np.abs(ds_r - ds_p).max()) < 1e-12
    cell_m = np.diag([8.0, 8.0, 0.5]).astype(np.float64)
    pos_m = rng.uniform(0.0, [8.0, 8.0, 4.0], size=(16, 3))
    ip_mr, ix_mr, dp_mr, ds_mr = rb.build_pbc_neighbors_csr(pos_m, cell_m, (True, True, False), 3.0)
    ip_mp, ix_mp, dp_mp, ds_mp = rb.build_pbc_neighbors_csr(
        pos_m, cell_m, (True, True, False), 3.0, force_python=True
    )
    assert np.array_equal(ip_mr, ip_mp) and np.array_equal(ix_mr, ix_mp)
    assert float(np.abs(dp_mr - dp_mp).max()) < 1e-12 and float(np.abs(ds_mr - ds_mp).max()) < 1e-12
    with pytest.raises(ValueError):
        rb.build_pbc_neighbors_csr(pos[:2], np.zeros((3, 3)), (True, True, True), 3.0)
    a_mat = np.array([[13.4, 3.1, 3.1], [3.1, 13.9, 2.2], [3.1, 2.2, 13.9]], dtype=np.float64)
    q_pcg, iters = rb.pcg_qeq_solve(a_mat, np.array([8.74, 4.53, 4.53]), 0.0, 64, 1e-13)
    assert iters > 0 and abs(float(q_pcg.sum())) < 1e-12
    # Matrix-free N >= 1,000 atoms scale oracle (343 waters = 1,029 atoms)
    box_big = make_water_box_n(7)
    assert box_big.n_atoms == 1029
    pos_b = box_big.positions.detach().requires_grad_(True)
    bd_big = QMBMDPotential().evaluate(box_big.with_positions(pos_b))
    f_big = -torch.autograd.grad(bd_big.e_tot, pos_b)[0]
    assert torch.isfinite(bd_big.e_tot) and torch.isfinite(f_big).all()
    assert float(bd_big.e_tot.item()) < 0.0 and abs(float(bd_big.e_pol.item())) > 0.0


def test_live_md_driver_immune_guard_and_canonical_rollback() -> None:
    """Verify ThymusImmuneGuard drives QARZITE governor live & rollback resamples canonical v."""
    gov = gv.QarziteRadiusGovernor(
        r_min=3.5, r_max=7.5, buffer_width=1.5, tau_enter=0.10, cooldown_steps=3
    )
    pot = QMBMDPotential()
    lig, lig_idx = make_methanol_water_cluster()
    imm = ThymusImmuneGuard()
    imm.fit_from_states([make_water_dimer(2.91), lig], pot)
    buf = AdaptiveMLMMBuffer(pot, r_in=3.5, r_out=5.0, switch_mode="c2")
    drv = QMBMDDriver(buf, lig_idx, gov, immune_guard=imm, dt_outer_fs=0.1, n_inner=1, seed=7)
    v0 = torch.zeros_like(lig.positions)
    st1, v1, rep1 = drv.step(lig, v0)
    assert not rep1.rolled_back and rep1.step_index == 1 and rep1.uncertainty >= 0.0
    # Distorted non-self geometry spikes live immune uncertainty & triggers canonical rollback
    bad_pos = st1.positions.clone()
    bad_pos[6] = bad_pos[0] + torch.tensor([0.75, 0.0, 0.0], dtype=torch.float64)
    drv._last_hyb = None
    drv.max_force_guard = 1e-6
    st_rb, v_rb, rep_rb = drv.step(st1.with_positions(bad_pos), v1)
    assert rep_rb.rolled_back and drv.arena.rollbacks == 1 and rep_rb.uncertainty > rep1.uncertainty
    assert rep_rb.r_in > rep1.r_in and gov.gate.active and abs(gov.r_in - rep_rb.r_in) < 1e-12
    assert float(v_rb.norm().item()) > 1e-4 and float((v_rb - 0.5 * v1).abs().max().item()) > 1e-4
    u_g = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    d_g = torch.where(u_g <= 0.6, 0.05 * u_g, 0.03 + 2.5 * (u_g - 0.6))
    u_opt, u_knee = gv.AdaptiveKneeGovernor(0.10).detect_u_opt(u_g, d_g)
    assert 0.50 <= u_knee <= 0.70 and u_opt < u_knee
    assert gv.update_conformal_tau(0.5, violated=False) < 0.5 < gv.update_conformal_tau(0.5, violated=True)  # noqa: E501
    with pytest.raises(ValueError):
        AtomState(lig.positions, lig.species, velocities=torch.zeros((2, 3), dtype=torch.float64))


def test_cow_fast_linear_sticky_gate_and_live_potential_adapter() -> None:
    """Verify sticky gate, nullspace adaptation, buffer/driver hook & live Apple Silicon MPS."""
    seed_everything(17)
    layer = CoWFastLinear(in_features=13, out_features=1, rank=12, tau_gate=0.10, seed=17)
    sha0 = layer.base_sha256()
    x_w = torch.randn(4, 13, dtype=torch.float64)
    with torch.no_grad():
        y_w = layer.base(x_w)
    layer.record_anchor(x_w, y_w, max_size=8)
    x_l = torch.randn(4, 13, dtype=torch.float64) + 2.0
    with torch.no_grad():
        y_l = layer.base(x_l) + 0.5
        l0 = float((layer(x_l, surprise=0.5) - y_l).pow(2).mean().item())
    for _ in range(12):
        layer.guarded_adapt_step(x_l, y_l, surprise=0.5, lr=0.35, max_anchor_drift=1.10)
    with torch.no_grad():
        l1 = float((layer(x_l, surprise=None) - y_l).pow(2).mean().item())
        w_err = float((layer(x_w, surprise=None) - y_w).pow(2).mean().item())
    assert layer.base_sha256() == sha0 and l1 < 0.25 * l0 and w_err < 1e-6
    pot0, pot = QMBMDPotential(), QMBMDPotential(fast_adapter=layer)
    lig, lig_idx = make_methanol_water_cluster()
    st_f32 = AtomState(lig.positions.float(), lig.species, mol_ids=lig.mol_ids)
    e_f64, f_f64 = pot.energy_and_forces(st_f32, surprise=0.5)
    assert e_f64.dtype == torch.float64 and f_f64.dtype == torch.float64
    buf0 = AdaptiveMLMMBuffer(pot0, r_in=3.5, r_out=5.0)
    buf_a = AdaptiveMLMMBuffer(pot, r_in=3.5, r_out=5.0)
    eb0, fb0 = buf0.energy_and_forces(lig, lig_idx, surprise=0.5)
    eba, fba = buf_a.energy_and_forces(lig, lig_idx, surprise=0.5)
    assert abs(float((eba - eb0).item())) > 1e-4 and float((fba - fb0).abs().max().item()) > 1e-4
    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        v_m = torch.zeros_like(lig.positions, dtype=torch.float32, device=mps)
        st_m = AtomState(lig.positions.float().to(mps), lig.species.to(mps), velocities=v_m)
        em, fm = pot0.energy_and_forces(st_m)
        assert em.dtype == torch.float64 and fm.dtype == torch.float64 and torch.isfinite(fm).all()
    assert isinstance(gv.CoWRollbackArena(3), gv.CoWRollbackArena)
    assert "m13_product" in PUZZLE_REGISTRY.list_category("multivector_couplings")
