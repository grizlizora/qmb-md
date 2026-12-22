"""Physics rigor tests: NVT equipartition, close-contact fuzz, canary & bond-order SQE."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_trimer
from qmb_md.freesolv_runner import parse_freesolv_database
from qmb_md.integrators import baoab_rrespa_step, kinetic_energy_ev
from qmb_md.s22_parser import parse_psi4_dimer_db
from qmb_md.s22_runner import spearman_corr


def test_nvt_maxwell_boltzmann_equipartition() -> None:
    """Run 60 BAOAB-rRESPA NVT steps at 300 K; assert finite trajectory & thermal variance."""
    st = make_water_trimer(2.85)
    pot = QMBMDPotential(use_polarization=True)
    masses = st.resolved_masses()
    gen = torch.Generator().manual_seed(2026)
    sig = torch.sqrt(KB_EV_PER_K * 300.0 / (masses * AMU_TO_EV_FS2_ANG2))
    vel = torch.randn(st.positions.shape, generator=gen, dtype=torch.float64) * sig.unsqueeze(-1)
    vel = vel - (masses.unsqueeze(-1) * vel).sum(0, keepdim=True) / masses.sum()

    def _zero_ef(s: AtomState) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros((), dtype=torch.float64)
        return z, torch.zeros_like(s.positions)

    kes: list[float] = []
    temps: list[float] = []
    f_slow: torch.Tensor | None = None
    for _ in range(60):
        st, vel, f_slow, e_pot = baoab_rrespa_step(
            st, vel, 0.25, 2, _zero_ef, pot.energy_and_forces,
            f_slow_in=f_slow, temperature_k=300.0, gamma_inv_fs=0.05, generator=gen,
        )
        assert bool(torch.isfinite(e_pot).item())
        assert bool(torch.isfinite(st.positions).all().item())
        ke = float(kinetic_energy_ev(vel, masses).item())
        kes.append(ke)
        temps.append(2.0 * ke / (3.0 * st.n_atoms * KB_EV_PER_K))

    mean_t = sum(temps[10:]) / len(temps[10:])
    ke_var = float(np.var(kes[10:]))
    assert 150.0 <= mean_t <= 450.0, f"NVT mean T out of thermal band: {mean_t:.1f} K"
    assert ke_var > 1e-8, f"Expected positive thermal KE variance, got {ke_var}"


def test_close_contact_chaos_fuzz_no_nan() -> None:
    """Fuzz 15 random HCNO dimers + 0.25 A clash: zero NaN/Inf, strictly repulsive clash."""
    pot = QMBMDPotential(use_polarization=True)
    rng = np.random.default_rng(2026)
    # Extreme 0.25 A O...O close contact (2 water molecules pushed together)
    base = np.array([
        [0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0],
        [0.25, 0.0, 0.0], [1.20, 0.20, 0.0], [0.10, -0.92, 0.0],
    ], dtype=np.float64)
    sp = torch.tensor([8, 1, 1, 8, 1, 1], dtype=torch.int64)
    st_clash = AtomState(torch.tensor(base, dtype=torch.float64), sp)
    e_clash, f_clash = pot.energy_and_forces(st_clash)
    assert math.isfinite(float(e_clash.item())) and float(e_clash.item()) > 10.0
    assert bool(torch.isfinite(f_clash).all().item())

    # 15 random HCNO perturbed dimer geometries
    hcno = [1, 6, 7, 8]
    for k in range(15):
        n_a = 4 + (k % 3)
        pos = rng.normal(0.0, 1.4, size=(2 * n_a, 3))
        pos[n_a:] += np.array([2.2 + 0.1 * k, 0.0, 0.0])
        # Guarantee no exact 0.0 distance
        for i in range(pos.shape[0]):
            for j in range(i + 1, pos.shape[0]):
                if np.linalg.norm(pos[i] - pos[j]) < 0.25:
                    pos[j, 0] += 0.35
        s_t = torch.tensor([hcno[(i + k) % 4] for i in range(2 * n_a)], dtype=torch.int64)
        e_v, f_v = pot.energy_and_forces(AtomState(torch.tensor(pos, dtype=torch.float64), s_t))
        assert math.isfinite(float(e_v.item())) and bool(torch.isfinite(f_v).all().item())


def test_label_shuffle_canary_and_offline_s66_freesolv_parsers(tmp_path: Path) -> None:
    """Verify offline S66 & FreeSolv parsers plus label-shuffle correlation collapse."""
    s66_txt = '''
dbse = 'S66'
BIND = {}
BIND['%s-%s' % (dbse, '1')] = -4.918
BIND['%s-%s' % (dbse, '24')] = -2.822
BIND['%s-%s' % (dbse, '47')] = -1.430
TAGL = {}
TAGL['%s-%s' % (dbse, '1')] = 'Water Dimer '
TAGL['%s-%s' % (dbse, '24')] = 'Benzene-Benzene pi-pi '
TAGL['%s-%s' % (dbse, '47')] = 'Benzene-Water OH-pi '
GEOS = {}
GEOS['%s-%s-dimer' % (dbse, '1')] = qcdb.Molecule("O 0 0 0\\n--\\nO 2.9 0 0\\nunits angstrom")
GEOS['%s-%s-dimer' % (dbse, '24')] = qcdb.Molecule("C 0 0 0\\n--\\nC 3.8 0 0\\nunits angstrom")
GEOS['%s-%s-dimer' % (dbse, '47')] = qcdb.Molecule("C 0 0 0\\n--\\nO 3.3 0 0\\nunits angstrom")
'''
    p_s66 = tmp_path / "S66.py"
    p_s66.write_text(s66_txt, encoding="utf-8")
    ents = parse_psi4_dimer_db(p_s66)
    assert [e.index for e in ents] == [1, 24, 47]
    assert [e.subset for e in ents] == ["H-bonded", "Dispersion", "Mixed"]

    fs_txt = "# comment\nmobley_1; CO; methanol; -5.11; 0.6;\nmobley_2; CC; ethane; 1.83; 0.6;\n"
    p_fs = tmp_path / "database.txt"
    p_fs.write_text(fs_txt, encoding="utf-8")
    fs_ents = parse_freesolv_database(p_fs)
    assert fs_ents == [("mobley_1", "methanol", -5.11), ("mobley_2", "ethane", 1.83)]

    y_true = np.linspace(-20.0, -0.5, 40)
    rng = np.random.default_rng(2026)
    assert spearman_corr(y_true, y_true) > 0.999
    assert abs(spearman_corr(y_true, rng.permutation(y_true))) < 0.45


def test_organic_hb_conservation_and_bond_order_sqe() -> None:
    """Verify exact FD force conservation (<1e-6 eV/A) & strong carbonyl |q_O| on formic dimer."""
    # Formic acid dimer (C2h, two C=O...H-O hydrogen bonds)
    coords = torch.tensor([
        [-1.888896, -0.179692, 0.0], [-1.493280, 1.073689, 0.0], [-1.170435, -1.166590, 0.0],
        [-2.979488, -0.258829, 0.0], [-0.498833, 1.107195, 0.0],
        [1.888896, 0.179692, 0.0], [1.493280, -1.073689, 0.0], [1.170435, 1.166590, 0.0],
        [2.979488, 0.258829, 0.0], [0.498833, -1.107195, 0.0],
    ], dtype=torch.float64)
    sp = torch.tensor([6, 8, 8, 1, 1, 6, 8, 8, 1, 1], dtype=torch.int64)
    st = AtomState(coords, sp)
    pot = QMBMDPotential(use_polarization=True)
    bd = pot.evaluate(st)
    # Carbonyl oxygens (indices 2 and 7, deg == 1 on C) carry strong negative charge (< -0.35 e)
    assert float(bd.charges[2].item()) < -0.35 and float(bd.charges[7].item()) < -0.35

    _, f = pot.energy_and_forces(st)
    eps = 1e-6
    for i in (0, 2, 4, 7):
        for c in range(3):
            dp = torch.zeros_like(coords); dp[i, c] = eps  # noqa: E702
            ep = pot.energy(st.with_positions(coords + dp))
            em = pot.energy(st.with_positions(coords - dp))
            fd = -float((ep - em).item()) / (2.0 * eps)
            assert abs(float(f[i, c].item()) - fd) < 1e-6
