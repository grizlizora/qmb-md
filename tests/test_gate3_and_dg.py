"""Gate 3/4 CI: Virial FD, exact NPT C-rescale forces, observables & 4D w-lifting TI/BAR."""

from __future__ import annotations

import math

import torch

from qmb_md import fixtures as fx
from qmb_md import observables as obs
from qmb_md.barostat import BussiCRescaleBarostat, virial_stress_and_forces
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.ti_bar import bennett_acceptance_ratio, estimate_dg_4d_ti_bar

_POT = QMBMDPotential(use_polarization=True)
_BOX64 = fx.make_water_box_64(box_len=12.42)


def test_gate3_virial_fd_and_npt_c_rescale_observables() -> None:
    """Virial FD < 1e-5, 20-step NPT C-rescale with exact forces (<1e-12) & liquid observables."""
    pot, box = _POT, _BOX64
    assert box.cell is not None
    _, f0, sig = virial_stress_and_forces(pot, box)
    vol = float(torch.abs(torch.linalg.det(box.cell)).item())
    eps_fd, eye = 1e-6, torch.eye(3, dtype=torch.float64)
    sig_fd = torch.zeros((3, 3), dtype=torch.float64)
    with torch.no_grad():
        for a in range(3):
            for b in range(a, 3):
                dm = torch.zeros((3, 3), dtype=torch.float64)
                dm[a, b] = dm[b, a] = eps_fd
                denom = (2.0 if a == b else 4.0) * eps_fd * vol
                sp_p = box.with_cell(box.positions @ (eye + dm), box.cell @ (eye + dm))
                sp_m = box.with_cell(box.positions @ (eye - dm), box.cell @ (eye - dm))
                de = float(pot.energy(sp_p)) - float(pot.energy(sp_m))
                sig_fd[a, b] = sig_fd[b, a] = de / denom
    assert float((sig - sig_fd).abs().max().item()) < 1e-5
    seed_everything(42)
    masses = box.resolved_masses()
    v = torch.randn_like(box.positions) * torch.sqrt(
        KB_EV_PER_K * 300.0 / (masses * AMU_TO_EV_FS2_ANG2)
    ).unsqueeze(-1)
    baro = BussiCRescaleBarostat(target_pressure_bar=1.0, temperature_k=300.0, tau_p_fs=100.0)
    gen = torch.Generator().manual_seed(42)
    cur_s, cur_v, cur_f = box, v, f0
    pos_f, cell_f, o_f, e_pots = [], [], [], []
    o_mask = box.species == 8
    for step in range(20):
        cur_s, cur_v, cur_f, tel = baro.step(
            pot, cur_s, cur_v, 0.25, forces_in=cur_f,
            stress_in=sig if step == 0 else None, generator=gen,
        )
        assert math.isfinite(tel.pressure_bar) and 0.5 < tel.density_g_cm3 < 1.5
        assert cur_s.cell is not None
        pos_f.append(cur_s.positions.detach()); cell_f.append(cur_s.cell.detach())  # noqa: E702
        o_f.append(cur_s.positions[o_mask].detach()); e_pots.append(tel.energy_pot_ev)  # noqa: E702
    # P1-1 regression: returned NPT forces after cell scaling MUST match fresh forces (<1e-12)
    _, f_exact = pot.energy_and_forces(cur_s)
    assert float((cur_f - f_exact).abs().max().item()) < 1e-12
    r_oo, g_oo = obs.compute_rdf(pos_f, box.species, cell_f, box.pbc, 8, 8, r_max=6.0)
    w_sh = r_oo * r_oo
    assert 0.8 < float(((g_oo * w_sh).sum() / w_sh.sum()).item()) < 1.2 and float(g_oo.max()) > 1.2
    g_rng = torch.Generator().manual_seed(7)
    u_pos = [torch.rand((128, 3), generator=g_rng, dtype=torch.float64) * 12.0 for _ in range(4)]
    u_cell = [torch.eye(3, dtype=torch.float64) * 12.0 for _ in range(4)]
    r_ig, g_ig = obs.compute_rdf(u_pos, torch.full((128,), 8), u_cell, (True, True, True), 8, 8)
    assert abs(float(g_ig[r_ig > 1.5].mean().item()) - 1.0) < 0.08
    rho = obs.running_density_g_cm3(masses, cell_f)
    l_avg = float(torch.abs(torch.linalg.det(cell_f[-1])).item()) ** (1.0 / 3.0)
    d_pbc, d_inf = obs.self_diffusion_yeh_hummer(o_f, 0.25, l_avg, 300.0)
    assert 0.5 < rho < 1.5 and d_inf > d_pbc
    c_m, s_m = fx.water_monomer()
    st_g = AtomState(
        torch.tensor(c_m, dtype=torch.float64), torch.tensor(s_m, dtype=torch.int64),
        mol_ids=torch.zeros(3, dtype=torch.int64),
    )
    dh = obs.enthalpy_of_vaporization_kcal(
        sum(e_pots) / len(e_pots), 64, float(pot.energy(st_g).item()), 300.0
    )
    assert math.isfinite(dh) and dh > 0.0


def test_4d_lifting_overlap_singularity_free_and_ti_bar_closure() -> None:
    """Zero singularity at 3D overlap (r_i=r_j, w=2A), charged solute & TI hysteresis < 0.3."""
    pot = _POT
    lig, lig_idx = fx.make_methanol_water_cluster()
    lifted = Lifted4DPotential(pot, lig_idx, w_max=6.5)
    pos_ov = lig.positions.clone()
    pos_ov[6] = pos_ov[0]
    st_ov = lig.with_positions(pos_ov)
    e_ov, f_ov, dw_ov = lifted.energy_forces_dedw(st_ov, 2.0)
    assert torch.isfinite(e_ov) and torch.isfinite(f_ov).all() and torch.isfinite(dw_ov)
    eps = 1e-6
    with torch.no_grad():
        for i in (0, 6):
            for c in range(3):
                pp, pm = pos_ov.clone(), pos_ov.clone()
                pp[i, c] += eps; pm[i, c] -= eps  # noqa: E702
                ep = float(lifted.energy(st_ov.with_positions(pp), 2.0).item())
                em = float(lifted.energy(st_ov.with_positions(pm), 2.0).item())
                assert abs(-(ep - em) / (2.0 * eps) - float(f_ov[i, c].item())) < 1e-6
        ew_p = float(lifted.energy(st_ov, 2.0 + eps).item())
        ew_m = float(lifted.energy(st_ov, 2.0 - eps).item())
        assert abs((ew_p - ew_m) / (2.0 * eps) - float(dw_ov.item())) < 1e-6
    # P2 regression: charged solute preserves total_charge cleanly at decoupled endpoint w_max
    lig_p, lig_p_idx = fx.make_methanol_water_cluster(total_charge=1.0)
    e_p_dec = Lifted4DPotential(pot, lig_p_idx, w_max=6.5).energy(lig_p, 6.5)
    e_n_dec = lifted.energy(lig, 6.5)
    assert torch.isfinite(e_p_dec) and abs(float((e_p_dec - e_n_dec).item())) > 1e-2
    # Non-tautological BAR on shifted Gaussians (dU_fwd ~ N(dG+0.5*b*s^2, s^2), exact dG=0.05 eV)
    g_bar = torch.Generator().manual_seed(123)
    beta = 1.0 / (KB_EV_PER_K * 300.0)
    sig_g, dg_true = 0.02, 0.05
    du_f = dg_true + 0.5 * beta * (sig_g ** 2) + sig_g * torch.randn(4000, generator=g_bar, dtype=torch.float64)  # noqa: E501
    du_b = -dg_true + 0.5 * beta * (sig_g ** 2) + sig_g * torch.randn(4000, generator=g_bar, dtype=torch.float64)  # noqa: E501
    dg_ex, ov_ex = bennett_acceptance_ratio(du_f, du_b, 300.0)
    assert abs(dg_ex - dg_true) < 1.5e-3 and 0.1 < ov_ex < 0.99
    rep = estimate_dg_4d_ti_bar(lifted, lig, n_windows=7, steps_per_win=3, seed=42)
    assert math.isfinite(rep.dg_bar_kcal) and rep.hysteresis_kcal < 0.3 and rep.min_overlap > 0.1
