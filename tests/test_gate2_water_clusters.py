"""Gate 2: CCSD(T)/CBS dimer (1.6-8A), trimer 3B, hexamers, methanol-water & charge neutrality."""

from __future__ import annotations

import math

import torch

from qmb_md.adaptive_buffer import ClassicalWaterMM
from qmb_md.calibrator import calibrate_potential, calibration_loss
from qmb_md.contracts import KCAL_PER_EV, AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import (
    make_methanol_water_cluster,
    make_water_dimer,
    make_water_hexamers,
    make_water_trimer,
    water_monomer,
)


def _monomer_energy(pot: QMBMDPotential) -> float:
    c, s = water_monomer()
    st = AtomState(
        torch.tensor(c, dtype=torch.float64), torch.tensor(s, dtype=torch.int64),
        mol_ids=torch.zeros(3, dtype=torch.int64),
    )
    return float(pot.energy(st).item())


def _slice_waters(state: AtomState, mol_indices: tuple[int, ...]) -> AtomState:
    atom_idx = [3 * m + k for m in mol_indices for k in range(3)]
    idx_t = torch.tensor(atom_idx, dtype=torch.int64)
    mols = torch.arange(len(mol_indices), dtype=torch.int64).repeat_interleave(3)
    return AtomState(state.positions[idx_t], state.species[idx_t], mol_ids=mols)


def test_gate2_water_dimer_curve_down_to_1_6_angstrom() -> None:
    """Strict repulsive wall down to 1.6 A & calibrated CCSD(T)/CBS binding well (-4.98 +/- 0.8)."""
    pot = QMBMDPotential()
    e_mono = _monomer_energy(pot)
    curve = {
        r: (float(pot.energy(make_water_dimer(r)).item()) - 2.0 * e_mono) * KCAL_PER_EV
        for r in (1.6, 1.8, 2.0, 2.2, 2.6, 2.91, 4.5, 8.0)
    }
    assert curve[1.6] > curve[1.8] > curve[2.0] > curve[2.2] > curve[2.91], f"Wall fail: {curve}"
    assert abs(curve[2.91] - (-4.98)) < 0.35, f"Dimer De={curve[2.91]:.3f} vs -4.98 kcal/mol"
    assert abs(float(pot.evaluate(make_water_dimer(2.91)).e_coop.item())) < 1e-12
    assert curve[2.91] < curve[4.5] < curve[8.0] and abs(curve[8.0]) < 0.2


def test_gate2_trimer_3b_calibrated_and_pairwise_negative_oracle() -> None:
    """Calibrated trimer 3B (-2.40 +/- 0.6 kcal/mol) + U4 negative: pairwise MM yields E_3B == 0."""
    pot = QMBMDPotential()
    tri = make_water_trimer(2.85)
    e123 = float(pot.energy(tri).item())
    pairs = ((0, 1), (1, 2), (0, 2))
    e_pairs = sum(float(pot.energy(_slice_waters(tri, p)).item()) for p in pairs)
    e_monos = sum(float(pot.energy(_slice_waters(tri, (m,))).item()) for m in (0, 1, 2))
    e_3b = (e123 - e_pairs + e_monos) * KCAL_PER_EV
    assert abs(e_3b - (-2.40)) < 0.35, f"Trimer E_3B={e_3b:.3f} vs -2.40 kcal/mol"
    # U4 falsifiable negative oracle: strictly pairwise ClassicalWaterMM MUST have E_3B == 0!
    mm = ClassicalWaterMM()
    m123 = float(mm.energy(tri).item())
    m_p = sum(float(mm.energy(_slice_waters(tri, p)).item()) for p in pairs)
    m_m = sum(float(mm.energy(_slice_waters(tri, (m,))).item()) for m in (0, 1, 2))
    assert abs((m123 - m_p + m_m) * KCAL_PER_EV) < 1e-10


def test_gate2_hexamer_isomers_methanol_and_charge_neutrality() -> None:
    """Verify Prism < Cage < Book < Ring, realistic methanol-water, zero charge leak & HOH bend."""
    pot = QMBMDPotential()
    e_mono = _monomer_energy(pot)
    hex_e = {
        k: (float(pot.energy(st).item()) - 6.0 * e_mono) * KCAL_PER_EV
        for k, st in make_water_hexamers().items()
    }
    assert hex_e["Prism"] < hex_e["Cage"] < hex_e["Book"] < hex_e["Ring"], f"Order fail: {hex_e}"
    assert -48.5 <= hex_e["Prism"] <= -43.5, f"Prism out of [-48.5, -43.5]: {hex_e['Prism']:.2f}"
    # Verify differentiable autograd calibrator + P1-1 multipole gradient flow
    pot_cal = QMBMDPotential()
    pot_cal.zero_grad()
    l_cal, _, _, _, mu_d = calibration_loss(pot_cal)
    l_cal.backward()
    gd = pot_cal.short_range.c_dip_cov.grad
    gq = pot_cal.short_range.c_quad_cov.grad
    assert 1.0 < mu_d < 3.0 and gd is not None and abs(float(gd.item())) > 1e-6
    assert gq is not None and abs(float(gq.item())) > 1e-6
    with torch.no_grad():
        pot_cal.short_range.w_quad.mul_(0.5)
    cal_rep = calibrate_potential(pot_cal, steps=3, lr=0.02)
    assert cal_rep.final_loss < cal_rep.initial_loss and cal_rep.monomer_dipole_debye > 1.0
    # Methanol-water equilibrium must have bounded realistic forces (not +20 eV explosion!)
    lig, _ = make_methanol_water_cluster(total_charge=0.0)
    e_lig, f_lig = pot.energy_and_forces(lig)
    assert float(e_lig.item()) < 0.0 and float(f_lig.norm(dim=-1).max().item()) < 2.0
    # Charged ligand (+1.0) MUST NOT leak charge onto neutral solvent waters
    lig_p, _ = make_methanol_water_cluster(total_charge=1.0)
    q = pot.evaluate(lig_p).charges
    assert abs(float(q[:6].sum().item()) - 1.0) < 1e-10
    for k in range(4):
        assert abs(float(q[6 + 3 * k : 9 + 3 * k].sum().item())) < 1e-10
    # ClassicalWaterMM must prefer 104.52 deg over linear 180 deg and compressed 90 deg
    mm = ClassicalWaterMM()
    def _water_at_angle(deg: float) -> float:
        a = math.radians(deg * 0.5)
        p = torch.tensor(
            [[0.0, 0.0, 0.0], [0.9572 * math.cos(a), 0.9572 * math.sin(a), 0.0],
             [0.9572 * math.cos(a), -0.9572 * math.sin(a), 0.0]], dtype=torch.float64,
        )
        z3 = torch.zeros(3, dtype=torch.int64)
        return float(mm.energy(AtomState(p, torch.tensor([8, 1, 1]), mol_ids=z3)).item())
    e_eq, e_lin, e_90 = _water_at_angle(104.52), _water_at_angle(180.0), _water_at_angle(90.0)
    assert e_eq < e_90 and e_eq < e_lin
    # P0-4 polar vs nonpolar H-bond selectivity: C-H...O gets 0.0 H-bond, O-H...O gets < 0
    pt = pot.short_range.pairs
    u0, v0 = torch.tensor([0]), torch.tensor([1])
    rh = torch.tensor([1.9], dtype=torch.float64)
    fh, rho0 = torch.tensor([1.0], dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    sp_ho = torch.tensor([1, 8], dtype=torch.int64)
    with torch.no_grad():
        e_np = float(pt.nonbonded_atoms_half(2, sp_ho, u0, v0, rh, fh, rho0, torch.tensor([False, False])).sum().item())  # noqa: E501
        e_po = float(pt.nonbonded_atoms_half(2, sp_ho, u0, v0, rh, fh, rho0, torch.tensor([True, False])).sum().item())  # noqa: E501
    assert e_po < e_np - 0.15 and e_np > 0.0
