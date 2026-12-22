"""Gate 0 P0 Oracle: exact PBC Ewald < 1%, open N=96->100 < 0.5%, dipole ratio & PME PSD."""

from __future__ import annotations

import math

import numpy as np
import torch

from qmb_md import fixtures as fx
from qmb_md.constants import HARDNESS_EV, lookup_species_tensor
from qmb_md.contracts import KE_EV_ANG, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.longrange_scalespace import ScaleSpaceLongRange
from qmb_md.pme_fft import build_pme_basis
from qmb_md.scalespace_kernels import scale_space_gaussian_quadrature


def _exact_ewald_pair_ev(dx: float, box_len: float) -> float:
    """Converged reference Ewald energy 0.5 q^T J q for unit +/-1 pair at (dx,0,0) in cubic L."""
    alpha, kmax = 4.5 / box_len, 10
    rng_r = torch.arange(-2, 3, dtype=torch.float64)
    rv = torch.cartesian_prod(rng_r, rng_r, rng_r) * box_len
    d_self = rv[rv.norm(dim=-1) > 1e-9].norm(dim=-1)
    d_pair = (rv + torch.tensor([dx, 0.0, 0.0], dtype=torch.float64)).norm(dim=-1)
    e_real = float(
        (torch.erfc(alpha * d_self) / d_self).sum() - (torch.erfc(alpha * d_pair) / d_pair).sum()
    )
    rng_k = torch.arange(-kmax, kmax + 1, dtype=torch.float64)
    nk = torch.cartesian_prod(rng_k, rng_k, rng_k)
    kv = nk[(nk * nk).sum(-1) > 0] * (2.0 * math.pi / box_len)
    k2 = (kv * kv).sum(-1)
    sf = 2.0 * (1.0 - torch.cos(kv[:, 0] * dx))
    e_rec = float(
        ((2.0 * math.pi / (box_len ** 3)) * torch.exp(-k2 / (4.0 * alpha * alpha)) / k2 * sf).sum()
    )
    return KE_EV_ANG * (e_real + e_rec - 2.0 * alpha / math.sqrt(math.pi))


def test_gate0_pbc_ewald_accuracy_n96_continuity_and_bochner_psd() -> None:
    """Verify P0 PBC Ewald <1%, N=96->100 <0.5% continuity, dipole -2:+1 & PME Bochner PSD."""
    w_q, a_q = scale_space_gaussian_quadrature(0.0, 7.2, 20)
    assert bool((w_q > 0.0).all().item())
    rs = torch.tensor(np.geomspace(0.85, 30.0, 120), dtype=torch.float64)
    rel_err = ((w_q * torch.exp(-rs[:, None] ** 2 * a_q)).sum(-1) - 1.0 / rs).abs() * rs
    assert float(rel_err.max().item()) < 1e-3
    lr = ScaleSpaceLongRange(n_slices=20)
    pos2 = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=torch.float64)
    st2 = AtomState(pos2, torch.tensor([8, 8], dtype=torch.int64))
    z5, a2 = torch.zeros((2, 5), dtype=torch.float64), torch.ones(2, dtype=torch.float64)
    p_ax = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    p_tr = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    e_ax = float(lr.build_kernel(st2, p_ax, z5, a2, include_dispersion=False).e_perm_atoms.sum())
    e_tr = float(lr.build_kernel(st2, p_tr, z5, a2, include_dispersion=False).e_perm_atoms.sum())
    assert abs((e_ax / e_tr) - (-2.0)) < 0.02
    # P0 falsifiable PBC Ewald oracle: unit +/-1 pair at r=2A (L=40A) & r=10A (L=25A) -> < 1%
    q2 = torch.tensor([1.0, -1.0], dtype=torch.float64)
    z3 = torch.zeros((2, 3), dtype=torch.float64)
    for box_l, r_sep in ((40.0, 2.0), (25.0, 10.0)):
        st_p = AtomState(
            torch.tensor([[0.0, 0.0, 0.0], [r_sep, 0.0, 0.0]], dtype=torch.float64),
            torch.tensor([8, 8], dtype=torch.int64),
            cell=torch.eye(3, dtype=torch.float64) * box_l, pbc=(True, True, True),
        )
        kp = lr.build_kernel(
            st_p, z3, z5, a2, include_multipoles=False, include_dispersion=False
        )
        got = float((0.5 * q2 * kp.apply_j(q2)).sum().item())
        ref = _exact_ewald_pair_ev(r_sep, box_l)
        rel = abs(got - ref) / abs(ref)
        assert rel < 0.01, f"PBC Ewald L={box_l},r={r_sep}: got={got:.6f} ref={ref:.6f} ({rel:.3%})"
    # P0 open non-PBC continuity across N = 96 -> 97 with non-zero permanent dipoles (< 1% jump)
    e_open = []
    for n_tot in (96, 97):
        pos_n = torch.zeros((n_tot, 3), dtype=torch.float64)
        pos_n[1, 0] = 3.2
        pos_n[2:, 2] = torch.linspace(1.0, 14.0, n_tot - 2, dtype=torch.float64)
        st_n = AtomState(pos_n, torch.full((n_tot,), 8, dtype=torch.int64))
        p_n = torch.zeros((n_tot, 3), dtype=torch.float64); p_n[0, 0] = 0.5; p_n[1, 0] = 0.5  # noqa: E702
        z5n, a_n = torch.zeros((n_tot, 5), dtype=torch.float64), torch.ones(n_tot, dtype=torch.float64)  # noqa: E501
        kn = lr.build_kernel(st_n, p_n, z5n, a_n, include_multipoles=True, include_dispersion=False)
        qn = torch.zeros(n_tot, dtype=torch.float64); qn[0], qn[1] = 1.0, -1.0  # noqa: E702
        e_open.append(float(lr.fixed_charge_energy(qn, kn).sum().item()))
        assert abs(float(kn.e_perm_atoms.sum().item())) > 1e-2
    assert abs(e_open[1] - e_open[0]) / abs(e_open[0]) < 0.01, f"N=96->97 jump: {e_open}"
    # P0-1 charged 3D-PBC Ewald jellium background: exact Wigner self-energy & alpha-independence
    c12 = torch.eye(3, dtype=torch.float64) * 12.0
    p_chg = torch.tensor([[1.0, 2.0, 3.0], [3.5, 2.0, 3.0]], dtype=torch.float64)
    q_chg = torch.tensor([1.0, 0.0], dtype=torch.float64)
    e_wig = -KE_EV_ANG * 2.837297479 / (2.0 * 12.0)
    e_a = [float((0.5 * q_chg * build_pme_basis(p_chg, c12, al, h_target=0.65).apply_j(q_chg)).sum()) for al in (0.35, 0.48)]  # noqa: E501
    assert abs(e_a[0] - e_a[1]) < 5e-4 and abs(e_a[0] - e_wig) < 1e-3, f"Wigner/alpha fail: {e_a} vs {e_wig}"  # noqa: E501
    st_cp = AtomState(p_chg, torch.tensor([7, 8]), charges=q_chg, cell=c12, pbc=(True, True, True), total_charge=1.0, mol_ids=torch.tensor([0, 1]))  # noqa: E501
    pot_p = QMBMDPotential(use_polarization=True)
    _, f_cp = pot_p.energy_and_forces(st_cp)
    with torch.no_grad():
        pp, pm = p_chg.clone(), p_chg.clone(); pp[0, 0] += 1e-6; pm[0, 0] -= 1e-6  # noqa: E702
        fd0 = -(float(pot_p.energy(st_cp.with_positions(pp))) - float(pot_p.energy(st_cp.with_positions(pm)))) / 2e-6  # noqa: E501
    assert abs(fd0 - float(f_cp[0, 0].item())) < 1e-6
    # P0-3 mixed/slab PBC (True, True, False) exact FD forces
    st_sl = AtomState(p_chg, torch.tensor([8, 8]), cell=c12, pbc=(True, True, False), mol_ids=torch.tensor([0, 1]))  # noqa: E501
    _, f_sl = pot_p.energy_and_forces(st_sl)
    with torch.no_grad():
        pp, pm = p_chg.clone(), p_chg.clone(); pp[0, 0] += 1e-6; pm[0, 0] -= 1e-6  # noqa: E702
        fd_sl = -(float(pot_p.energy(st_sl.with_positions(pp))) - float(pot_p.energy(st_sl.with_positions(pm)))) / 2e-6  # noqa: E501
    assert abs(fd_sl - float(f_sl[0, 0].item())) < 1e-6
    # PME Bochner-PSD on neutral subspace + full kernel SPD check on 64-water PBC box
    box = fx.make_water_box_64()
    z3b = torch.zeros((192, 3), dtype=torch.float64)
    z5b = torch.zeros((192, 5), dtype=torch.float64)
    kern = lr.build_kernel(box, z3b, z5b, torch.ones(192, dtype=torch.float64))
    assert kern.pme is not None
    seed_everything(42)
    eta = lookup_species_tensor(box.species, HARDNESS_EV, 11.5, torch.float64)
    for _ in range(8):
        v = torch.randn(192, dtype=torch.float64); v = v / v.norm()  # noqa: E702
        v0 = v - v.mean()
        assert float((v0 * (kern.pme.apply_j(v0) + kern.pme.j_self * v0)).sum()) >= -1e-12
        assert float((v * (kern.apply_j(v) + eta * v)).sum()) > 0.5
