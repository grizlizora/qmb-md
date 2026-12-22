"""Regression tests for 4D-PBC lifting, AdQTBR stability, and 9/9 formal proofs."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from qmb_md import __version__
from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.adqtb_r import AdQTBRThermostat
from qmb_md.checkpoint_io import load_potential_checkpoint, save_potential_checkpoint
from qmb_md.contracts import KB_EV_PER_K, AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_methanol_water_cluster, make_water_box_n
from qmb_md.formal_verify import run_formal_verification
from qmb_md.gb_calibrator import calibrate_gb_sasa_freesolv
from qmb_md.gb_sasa import GBSASASolvation
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.integrations import handle_rpc_request
from qmb_md.integrators import kinetic_energy_ev
from qmb_md.io_formats import load_sdf_mol, load_structure, write_pdb
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.nullspace_adapter import CoWFastLinear
from qmb_md.pbc_solvation import _mic_dists, solvate_in_pbc_box


def test_4d_pbc_continuity_and_adqtb_free_proton() -> None:
    """Verify 3D-PBC 4D-lifting |E(1e-6)-E(0.0)| < 1e-3 eV & AdQTB free proton 300 K +/- 20%."""
    box = make_water_box_n(2)
    pot = QMBMDPotential(use_polarization=True)
    lifted = Lifted4DPotential(pot, torch.tensor([0, 1, 2], dtype=torch.int64), w_max=6.5)
    e0, e1 = float(lifted.energy(box, 0.0).item()), float(lifted.energy(box, 1e-6).item())
    assert abs(e1 - e0) < 1e-3, f"4D-PBC discontinuity {abs(e1 - e0):.4e} eV"

    n_p = 24
    st = AtomState(torch.zeros((n_p, 3), dtype=torch.float64), torch.ones(n_p, dtype=torch.int64))
    qtb = AdQTBRThermostat(n_p, dt_fs=0.25, n_seg=64, temperature_k=300.0, gamma0_inv_fs=0.005, seed=42)  # noqa: E501
    v = torch.zeros((n_p, 3), dtype=torch.float64)
    ze, zf = torch.zeros((), dtype=torch.float64), torch.zeros((n_p, 3), dtype=torch.float64)
    ts: list[float] = []
    for step in range(3000):
        st, v, _, _ = qtb.step(st, v, lambda _s: (ze, zf), f_in=zf)
        if step >= 768:
            ts.append(2.0 * float(kinetic_energy_ev(v, st.resolved_masses()).item()) / (3.0 * n_p * KB_EV_PER_K))  # noqa: E501
    t_1536, t_3000 = sum(ts[:768]) / 768.0, sum(ts) / len(ts)
    assert 260.0 <= t_1536 <= 340.0, f"AdQTB steps=1536 T_eff={t_1536:.1f} K outside [260, 340]"
    assert 260.0 <= t_3000 <= 340.0, f"AdQTB steps=3000 T_eff={t_3000:.1f} K outside [260, 340]"


def test_adaptive_buffer_inv16_and_gb_sasa_ions_coincident_and_c_gb(tmp_path: Path) -> None:
    """Verify CoWFastLinear(16,1) in buffer, GB ions + r=0 guard & calibrated c_gb > 0.05."""
    lig, lig_idx = make_methanol_water_cluster()
    pot_fa = QMBMDPotential(use_polarization=True, fast_adapter=CoWFastLinear(16, 1, rank=4))
    buf = AdaptiveMLMMBuffer(pot_fa, r_in=3.5, r_out=5.5)
    e_b, f_b = buf.energy_and_forces(lig, lig_idx)
    assert torch.isfinite(e_b) and torch.isfinite(f_b).all()

    gb = GBSASASolvation()
    for sp_l, pos_l, q_tot in (
        ([11], [[0.0, 0.0, 0.0]], 1.0),
        ([17], [[0.0, 0.0, 0.0]], -1.0),
        ([7, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [-0.6, 0.6, -0.6], [0.6, -0.6, -0.6]], 1.0),  # noqa: E501
    ):
        st_ion = AtomState(torch.tensor(pos_l, dtype=torch.float64), torch.tensor(sp_l, dtype=torch.int64), total_charge=q_tot)  # noqa: E501
        e_ion = gb.forward(st_ion, torch.zeros(st_ion.n_atoms, dtype=torch.float64), torch.zeros((st_ion.n_atoms, 3), dtype=torch.float64))  # noqa: E501
        assert torch.isfinite(e_ion) and float(e_ion.item()) < -1.0
    st_zero = AtomState(torch.zeros((2, 3), dtype=torch.float64), torch.tensor([6, 8], dtype=torch.int64))  # noqa: E501
    e_z = gb.forward(st_zero, torch.zeros(2, dtype=torch.float64), torch.zeros((2, 3), dtype=torch.float64))  # noqa: E501
    assert torch.isfinite(e_z)

    # Offline tiny calibration fixture verifying column-standardized IRLS yields c_gb > 0.05
    sdf_dir = tmp_path / "sdfs"; sdf_dir.mkdir()  # noqa: E702
    def _w_sdf(cid: str, atoms: list[tuple[str, float, float, float]], bonds: list[tuple[int, int]]) -> None:  # noqa: E501
        ls = [cid, "test", "", f"{len(atoms):3d}{len(bonds):3d}  0  0  0  0            999 V2000"]
        for s, x, y, z in atoms: ls.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {s:<3s} 0  0")  # noqa: E701
        for u, v in bonds: ls.append(f"{u:3d}{v:3d}  1  0")  # noqa: E701
        ls.extend(["M  END", "$$$$"]); (sdf_dir / f"{cid}.sdf").write_text("\n".join(ls) + "\n", encoding="utf-8")  # noqa: E501,E702

    _w_sdf("m1", [("C", 0, 0, 0), ("H", 0.63, 0.63, 0.63), ("H", -0.63, -0.63, 0.63), ("H", -0.63, 0.63, -0.63), ("H", 0.63, -0.63, -0.63)], [(1, 2), (1, 3), (1, 4), (1, 5)])  # noqa: E501
    _w_sdf("m2", [("C", 0, 0, 0), ("O", 1.21, 0, 0), ("N", -0.69, 1.15, 0), ("H", -0.55, -0.96, 0), ("H", -1.70, 1.14, 0), ("H", -0.20, 2.04, 0)], [(1, 2), (1, 3), (1, 4), (3, 5), (3, 6)])  # noqa: E501
    _w_sdf("m3", [("S", 0, 0, 0), ("O", 0, 1.25, 0.78), ("O", 0, -1.25, 0.78), ("C", 1.48, 0, -1.0), ("C", -1.48, 0, -1.0)], [(1, 2), (1, 3), (1, 4), (1, 5)])  # noqa: E501
    _w_sdf("m4", [("C", 0, 0, 0), ("C", 1.54, 0, 0), ("O", 2.05, 1.32, 0), ("H", 2.98, 1.28, 0)], [(1, 2), (2, 3), (3, 4)])  # noqa: E501
    _w_sdf("m5", [("C", 0, 0, 0), ("Cl", 1.78, 0, 0), ("H", -0.36, 1.03, 0), ("H", -0.36, -0.51, 0.89), ("H", -0.36, -0.51, -0.89)], [(1, 2), (1, 3), (1, 4), (1, 5)])  # noqa: E501
    _w_sdf("m6", [("C", 0, 0, 0), ("F", 1.38, 0, 0), ("F", -0.46, 1.30, 0), ("F", -0.46, -0.65, 1.13), ("H", -0.36, -0.51, -0.89)], [(1, 2), (1, 3), (1, 4), (1, 5)])  # noqa: E501
    _w_sdf("m7", [("C", 0, 0, 0), ("C", 1.46, 0, 0), ("N", 2.61, 0, 0), ("H", -0.36, 1.03, 0), ("H", -0.36, -0.51, 0.89), ("H", -0.36, -0.51, -0.89)], [(1, 2), (2, 3), (1, 4), (1, 5), (1, 6)])  # noqa: E501
    _w_sdf("m8", [("C", 0, 0, 0), ("O", 1.22, 0, 0), ("C", -0.75, 1.30, 0), ("C", -0.75, -1.30, 0)], [(1, 2), (1, 3), (1, 4)])  # noqa: E501
    entries = [
        ("m1", "ch4", 2.0), ("m2", "form", -9.5), ("m3", "dmso2", -10.1), ("m4", "etoh", -5.0),
        ("m5", "ch3cl", -0.56), ("m6", "chf3", 0.80), ("m7", "mecn", -3.89), ("m8", "ace", -3.85),
    ]
    pot_gb = QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField(mode="gb_sasa"))  # noqa: E501
    cal = calibrate_gb_sasa_freesolv(entries, sdf_dir, {}, QMBMDPotential(use_polarization=True), pot_gb)  # noqa: E501
    assert cal.zero_posthoc_offset is True and cal.final_loss < cal.init_loss and cal.c_gb > 0.05


def test_checkpoint_gb_compat_rpc_io_pbc_solvation_and_formal_9(tmp_path: Path) -> None:
    """Verify ckpt->gb_sasa load, RPC md+charges, PDB charge, truncated SDF, PBC clash & 9/9."""
    assert __version__ == "0.1.0"
    ckpt = tmp_path / "vac.pt"
    save_potential_checkpoint(QMBMDPotential(use_polarization=True), ckpt)
    pot_gb = QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField(mode="gb_sasa"))  # noqa: E501
    load_potential_checkpoint(pot_gb, ckpt)

    nh4 = AtomState(
        torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [-0.6, 0.6, -0.6], [0.6, -0.6, -0.6]], dtype=torch.float64),  # noqa: E501
        torch.tensor([7, 1, 1, 1, 1], dtype=torch.int64),
        charges=torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64), total_charge=1.0,
    )
    pdb_p = tmp_path / "nh4.pdb"
    write_pdb(pdb_p, nh4)
    assert abs(load_structure(pdb_p).total_charge - 1.0) < 1e-12

    bad_sdf = tmp_path / "trunc.sdf"
    bad_sdf.write_text("bad\ntest\n\n  5  4  0  0  0  0            999 V2000\n  0.0 0.0 0.0 C\n", encoding="utf-8")  # noqa: E501
    with pytest.raises(ValueError, match="Truncated SDF"):
        load_sdf_mol(bad_sdf)

    rpc_md = handle_rpc_request({
        "jsonrpc": "2.0", "id": 7, "method": "md",
        "params": {
            "positions": nh4.positions.tolist(), "species": nh4.species.tolist(),
            "charges": [1.0, 0.0, 0.0, 0.0, 0.0], "steps": 2, "solvation_mode": "gb_sasa",
        },
    })
    assert "result" in rpc_md and isinstance(rpc_md["result"], dict)

    solv = solvate_in_pbc_box(nh4, box_len=11.0, sd_steps=0, seed=2026)
    pos_w = solv.positions[nh4.n_atoms :].numpy()
    m_w = solv.mol_ids[nh4.n_atoms :].numpy() if solv.mol_ids is not None else np.repeat(np.arange(pos_w.shape[0] // 3), 3)  # noqa: E501
    dmat = _mic_dists(pos_w, pos_w, 11.0)
    inter = m_w[:, None] != m_w[None, :]
    assert float(dmat[inter].min()) >= 1.6

    vf = run_formal_verification()
    assert vf.sympy_proofs_passed == 9 and vf.sympy_total == 9 and vf.all_theorems_proved is True
    if shutil.which("z3") is not None:
        assert vf.z3_proofs_passed == 9 and vf.z3_total == 9
