"""Stage 7 tests: Multi-format I/O, ASE/OpenMM adapters, Python SDK, CLI, TUI & JSON-RPC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import qmb_md
from qmb_md import cli
from qmb_md.api import ProgressSnapshot, predict_binding_dg, predict_energy, run_md
from qmb_md.barostat import virial_stress_and_forces
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_dimer
from qmb_md.integrations import (
    EV_TO_KJ_MOL,
    NM_TO_ANG,
    OpenMMForceAdapter,
    QMBMDCalculator,
    handle_rpc_request,
)
from qmb_md.io_formats import load_structure, write_extxyz_frame, write_pdb
from qmb_md.tui_console import render_progress, run_interactive_tui

_POT = QMBMDPotential(use_polarization=True)


class _DuckAtoms:
    """Minimal duck-typed ASE Atoms object (works with or without ase installed)."""

    def __init__(self, st: AtomState) -> None:
        self._pos = st.positions.detach().cpu().numpy().astype(np.float64)
        self._z = st.species.detach().cpu().numpy().astype(np.int64)
        self._cell = st.cell.detach().cpu().numpy().astype(np.float64) if st.cell is not None else np.zeros((3, 3))  # noqa: E501
        self._pbc = np.array(st.pbc, dtype=bool)

    def get_positions(self) -> np.ndarray: return self._pos  # noqa: E701
    def get_atomic_numbers(self) -> np.ndarray: return self._z  # noqa: E701
    def get_cell(self) -> np.ndarray: return self._cell  # noqa: E701
    def get_pbc(self) -> np.ndarray: return self._pbc  # noqa: E701


def test_multi_format_io_and_ase_openmm_adapters(tmp_path: Path) -> None:
    """Verify SDF(+1 M CHG), EXTXYZ, PDB I/O + exact ASE Calculator & OpenMM parity (<1e-12)."""
    sdf_p = tmp_path / "nh4.sdf"
    sdf_p.write_text(
        "\n".join([
            "NH4+", "  QMB-MD", "",
            "  5  4  0  0  0  0  0  0  0  0999 V2000",
            "    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0",
            "    0.5947    0.5947    0.5947 H   0  0  0  0  0  0  0  0  0  0  0  0",
            "    0.5947   -0.5947   -0.5947 H   0  0  0  0  0  0  0  0  0  0  0  0",
            "   -0.5947    0.5947   -0.5947 H   0  0  0  0  0  0  0  0  0  0  0  0",
            "   -0.5947   -0.5947    0.5947 H   0  0  0  0  0  0  0  0  0  0  0  0",
            "  1  2  1  0", "  1  3  1  0", "  1  4  1  0", "  1  5  1  0",
            "M  CHG  1   1   1", "M  END", "$$$$",
        ]) + "\n",
        encoding="utf-8",
    )
    nh4 = load_structure(sdf_p)
    assert nh4.n_atoms == 5 and nh4.species.tolist() == [7, 1, 1, 1, 1]
    assert nh4.bonds is not None and nh4.bonds.shape == (4, 2)
    assert nh4.charges is not None and abs(float(nh4.charges[0].item()) - 1.0) < 1e-12
    assert abs(nh4.total_charge - 1.0) < 1e-12

    dimer = make_water_dimer()
    cell = torch.eye(3, dtype=torch.float64) * 10.0
    st_pbc = AtomState(dimer.positions + 2.5, dimer.species, cell=cell, pbc=(True, True, True))
    e_ref, f_ref, s_ref = virial_stress_and_forces(_POT, st_pbc)

    ex_p = tmp_path / "dimer.extxyz"
    write_extxyz_frame(ex_p, st_pbc, energy_ev=float(e_ref.item()), forces=f_ref)
    st_ex = load_structure(ex_p)
    assert st_ex.pbc == (True, True, True) and st_ex.cell is not None
    assert float((st_ex.positions - st_pbc.positions).abs().max().item()) < 1e-9
    assert float((st_ex.cell - cell).abs().max().item()) < 1e-9
    assert "forces:R:3" in ex_p.read_text(encoding="utf-8")

    pdb_p = tmp_path / "dimer.pdb"
    write_pdb(pdb_p, st_pbc)
    st_pdb = load_structure(pdb_p)
    assert st_pdb.species.tolist() == st_pbc.species.tolist()
    assert st_pdb.pbc == (True, True, True) and st_pdb.cell is not None
    assert float((st_pdb.positions - st_pbc.positions).abs().max().item()) < 2e-3

    # ASE-compatible QMBMDCalculator exact match (< 1e-12)
    atoms = _DuckAtoms(st_pbc)
    calc = QMBMDCalculator(_POT)
    e_ase = calc.get_potential_energy(atoms)
    f_ase = calc.get_forces(atoms)
    s_ase = calc.get_stress(atoms)
    s_np = s_ref.detach().cpu().numpy()
    voigt_ref = np.array([s_np[0, 0], s_np[1, 1], s_np[2, 2], 0.5 * (s_np[1, 2] + s_np[2, 1]), 0.5 * (s_np[0, 2] + s_np[2, 0]), 0.5 * (s_np[0, 1] + s_np[1, 0])])  # noqa: E501
    assert abs(e_ase - float(e_ref.item())) < 1e-12
    assert float(np.max(np.abs(f_ase - f_ref.detach().cpu().numpy()))) < 1e-12
    assert float(np.max(np.abs(s_ase - voigt_ref))) < 1e-12

    # OpenMMForceAdapter exact unit parity (< 1e-12)
    omm = OpenMMForceAdapter(_POT, st_pbc.species, pbc=(True, True, True))
    e_kj, f_kj_nm = omm(st_pbc.positions / NM_TO_ANG, cell / NM_TO_ANG)
    assert abs(float(e_kj.item()) - float(e_ref.item()) * EV_TO_KJ_MOL) < 1e-12
    assert float((f_kj_nm - f_ref * (EV_TO_KJ_MOL * NM_TO_ANG)).abs().max().item()) < 1e-12


def test_sdk_cli_tui_progress_and_json_rpc_bridge(tmp_path: Path) -> None:
    """Verify SDK energy/MD + progress, JSON-RPC 2.0, CLI --json & bilingual TUI recovery."""
    assert hasattr(qmb_md, "load_structure") and hasattr(qmb_md, "QMBMDCalculator")
    assert hasattr(qmb_md, "OpenMMForceAdapter") and hasattr(qmb_md, "predict_binding_dg")
    xyz_p = tmp_path / "dimer.xyz"
    dimer = make_water_dimer()
    write_extxyz_frame(xyz_p, dimer)

    er = predict_energy(xyz_p)
    assert er.zero_posthoc_offset is True and er.n_atoms == 6 and er.dipole_debye > 0.0
    assert torch.isfinite(torch.tensor([er.energy_ev, er.max_force_ev_ang])).all()

    snaps: list[ProgressSnapshot] = []
    traj_p = tmp_path / "t.extxyz"
    mr = run_md(xyz_p, ensemble="nve", steps=4, out_traj=traj_p, progress_cb=snaps.append, seed=2026)  # noqa: E501
    assert mr.steps == 4 and mr.zero_posthoc_offset is True and snaps[0].percent == 0.0
    assert snaps[-1].percent == 100.0
    assert all(snaps[i].percent <= snaps[i + 1].percent for i in range(len(snaps) - 1))
    assert len(traj_p.read_text(encoding="utf-8").splitlines()) == 4 * (2 + dimer.n_atoms)
    import io
    buf = io.StringIO(); render_progress(snaps[-1], buf)  # noqa: E702
    assert "100.0%" in buf.getvalue()

    r_cap = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "capabilities"}, _POT)
    assert isinstance(r_cap["result"], dict) and r_cap["result"]["fp64"] is True
    r_en = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "energy", "params": {"path": str(xyz_p)}}, _POT)  # noqa: E501
    assert isinstance(r_en["result"], dict) and abs(float(r_en["result"]["energy_ev"]) - er.energy_ev) < 1e-12  # noqa: E501
    r_f = handle_rpc_request({"jsonrpc": "2.0", "id": 3, "method": "forces", "params": {"positions": dimer.positions.tolist(), "species": dimer.species.tolist()}}, _POT)  # noqa: E501
    assert isinstance(r_f["result"], dict) and len(r_f["result"]["forces_ev_ang"]) == 6
    r_err = handle_rpc_request({"jsonrpc": "2.0", "id": 4, "method": "no_such_method"}, _POT)
    assert isinstance(r_err["error"], dict) and r_err["error"]["code"] == -32601

    assert cli.main(["energy", str(xyz_p), "--json"]) == 0
    inputs = iter(["1", str(tmp_path / "missing.xyz"), str(xyz_p), "0"]); out_lines: list[str] = []  # noqa: E501,E702
    rc = run_interactive_tui(lang="uk", input_fn=lambda _p: next(inputs), output_fn=out_lines.append)  # noqa: E501
    joined = "\n".join(out_lines)
    assert rc == 0 and "Помилка:" in joined and f"{er.energy_ev:.6f}" in joined
    host = AtomState(dimer.positions[:3], dimer.species[:3])
    g_no_q = AtomState(torch.tensor([[3.0, 0.0, 0.0]], dtype=torch.float64), torch.tensor([11], dtype=torch.int64), total_charge=1.0)  # noqa: E501
    g_ex_q = AtomState(g_no_q.positions, g_no_q.species, charges=torch.tensor([1.0], dtype=torch.float64), total_charge=1.0)  # noqa: E501
    b1 = predict_binding_dg(host, g_no_q, mode="holographic", method="bar", n_waters=2, n_windows=2, steps_per_win=1, seed=2026)  # noqa: E501
    b2 = predict_binding_dg(host, g_ex_q, mode="holographic", method="bar", n_waters=2, n_windows=2, steps_per_win=1, seed=2026)  # noqa: E501
    assert b1["zero_posthoc_offset"] is True and abs(float(b1["dg_bind_kcal"]) - float(b2["dg_bind_kcal"])) < 1e-10  # noqa: E501
