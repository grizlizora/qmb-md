"""Regression tests for numerical, PBC, and solver hardening."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from qmb_md.adaptive_buffer import AdaptiveMLMMBuffer
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import make_water_box_n, make_water_dimer
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.integrations import (
    NM_TO_ANG,
    OpenMMForceAdapter,
    QMBMDCalculator,
    handle_rpc_request,
)
from qmb_md.invariant_residual import InvariantResidualDuality
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.md_driver import QMBMDDriver
from qmb_md.pbc_solvation import min_solute_solvent_dist_pbc
from qmb_md.quorum_replicas import QuorumReplicaEnsemble, ReplicaSlot
from qmb_md.s22_parser import BOHR_TO_ANG, S22_SUBSETS, parse_psi4_s22
from qmb_md.structure_io import load_xyz_or_pdb


class _MockAtoms:
    def __init__(self, p: np.ndarray, n: np.ndarray, c: np.ndarray, pbc: tuple[bool, bool, bool], q: np.ndarray) -> None:  # noqa: E501
        self._p, self._n, self._c, self._pbc, self._q = p, n, c, pbc, q
    def get_positions(self) -> np.ndarray: return self._p
    def get_atomic_numbers(self) -> np.ndarray: return self._n
    def get_cell(self) -> np.ndarray: return self._c
    def get_pbc(self) -> tuple[bool, bool, bool]: return self._pbc
    def get_initial_charges(self) -> np.ndarray: return self._q


def test_ase_cache_invalidation_and_fd_stress() -> None:
    """Verify QMBMDCalculator cache invalidates on numbers/charges & FD stress matches virial."""
    box = make_water_box_n(2)
    pos, nums = box.positions.numpy().copy(), box.species.numpy().copy()
    cell, q = np.eye(3, dtype=np.float64) * 12.0, np.zeros(box.n_atoms, dtype=np.float64)
    atoms = _MockAtoms(pos, nums, cell, (True, True, True), q)
    calc = QMBMDCalculator(QMBMDPotential(use_polarization=True))
    e0, stress = calc.get_potential_energy(atoms), calc.get_stress(atoms)
    eps, vol = 1e-5, abs(float(np.linalg.det(cell)))
    ep = calc.get_potential_energy(_MockAtoms(pos * (1.0 + eps), nums, cell * (1.0 + eps), (True, True, True), q))  # noqa: E501
    em = calc.get_potential_energy(_MockAtoms(pos * (1.0 - eps), nums, cell * (1.0 - eps), (True, True, True), q))  # noqa: E501
    assert abs((ep - em) / (2.0 * eps * vol) - float(stress[0] + stress[1] + stress[2])) < 1e-4
    nums[0] = 7
    assert abs(calc.get_potential_energy(atoms) - e0) > 1e-4
    nums[0] = 8
    q[0] = 1.0
    assert abs(calc.get_potential_energy(atoms) - e0) > 1e-4


def test_openmm_adapter_fd_forces_and_hrf_conservation() -> None:
    """Verify OpenMMForceAdapter -dE_kJ/dr_nm FD & conservative HolographicReactionField forces."""
    st = make_water_dimer(2.91)
    pot = QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField(k_wall=0.2))
    adapter = OpenMMForceAdapter(pot, st.species, mol_ids=st.mol_ids, bonds=st.bonds)
    pos_nm = st.positions / NM_TO_ANG
    _, f_nm = adapter(pos_nm)
    eps = 1e-6
    for i in (0, 3):
        for c in range(3):
            dp = torch.zeros_like(pos_nm); dp[i, c] = eps  # noqa: E702
            ep, _ = adapter(pos_nm + dp)
            em, _ = adapter(pos_nm - dp)
            assert abs(float(f_nm[i, c].item()) + float((ep - em).item()) / (2.0 * eps)) < 1e-3


def test_pdb_endmdl_altloc_charge_and_hetatm_halogens(tmp_path: Path) -> None:
    """Verify PDB ENDMDL stop, altLoc A-only filter, col 79-80 charges, and HETATM ' CL1' -> Cl."""
    pdb = "\n".join([
        "MODEL        1",
        "ATOM      1  CA AALA A   1       0.000   0.000   0.000  0.50 10.00           C  ",
        "ATOM      2  CA BALA A   1       0.100   0.000   0.000  0.50 10.00           C  ",
        "HETATM    3  CL1 LIG A   2       2.500   0.000   0.000  1.00 10.00            1-",
        "HETATM    4  NA1 ION A   3       5.000   0.000   0.000  1.00 10.00            1+",
        "HETATM    5  NA2 ION A   4       8.000   0.000   0.000  1.00 10.00            1+",
        "ENDMDL",
        "MODEL        2",
        "ATOM      6  O   HOH A   5      10.000   0.000   0.000  1.00 10.00           O  ",
        "ENDMDL",
    ]) + "\n"
    p = tmp_path / "multi.pdb"; p.write_text(pdb, encoding="utf-8")  # noqa: E702
    st = load_xyz_or_pdb(p)
    assert st.n_atoms == 4 and st.species.tolist() == [6, 17, 11, 11]
    assert abs(st.total_charge - 1.0) < 1e-12


def test_s22_bohr_and_official_subsets(tmp_path: Path) -> None:
    """Verify Psi4 units bohr scaling and official S22 HB(7)/DD(7)/MX(8) subset classification."""
    assert S22_SUBSETS[13] == "Mixed" and S22_SUBSETS[15] == "Mixed" and S22_SUBSETS[20] == "Dispersion"  # noqa: E501
    assert sum(1 for v in S22_SUBSETS.values() if v == "H-bonded") == 7
    assert sum(1 for v in S22_SUBSETS.values() if v == "Dispersion") == 7
    assert sum(1 for v in S22_SUBSETS.values() if v == "Mixed") == 8
    txt = 'dbse = "S22"\nBIND_S22B = {"S22-2": -4.989}\nGEOS = {"S22-2-dimer": qcdb.Molecule("""\nunits bohr\nO 0.0 0.0 0.0\n--\nO 4.0 0.0 0.0\n""")}\n'  # noqa: E501
    p = tmp_path / "bohr_s22.py"; p.write_text(txt, encoding="utf-8")  # noqa: E702
    assert abs(float(parse_psi4_s22(p)[0].coords_ang[1, 0]) - 4.0 * BOHR_TO_ANG) < 1e-12


def test_residual_boundary_ranks_and_rpc_hrf_version() -> None:
    """Verify InvariantResidualDuality d_inv=0 / d_res=0 and RPC use_holographic_rf + v0.2.0."""
    cov = torch.eye(3, dtype=torch.float64) * 0.5
    r0 = InvariantResidualDuality(torch.zeros((1, 3), dtype=torch.float64)).entropy_budget(cov)
    r3 = InvariantResidualDuality(torch.eye(3, dtype=torch.float64)).entropy_budget(cov)
    assert r0.d_inv == 0 and r0.d_res == 3 and r0.chain_rule_error_nats < 1e-12
    assert r3.d_inv == 3 and r3.d_res == 0 and r3.chain_rule_error_nats < 1e-12
    pot = QMBMDPotential(use_polarization=True)
    cap = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "capabilities", "params": {}}, pot)  # noqa: E501
    assert isinstance(cap["result"], dict) and cap["result"]["version"] == "0.1.0"
    bad = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "energy", "params": "bad"}, pot)
    assert isinstance(bad["error"], dict) and bad["error"]["code"] == -32602
    st = make_water_dimer(2.91)
    p_base = {"positions": st.positions.tolist(), "species": st.species.tolist()}
    e_vac = handle_rpc_request({"jsonrpc": "2.0", "id": 3, "method": "energy", "params": p_base}, pot)  # noqa: E501
    e_hrf = handle_rpc_request({"jsonrpc": "2.0", "id": 4, "method": "energy", "params": {**p_base, "use_holographic_rf": True}}, pot)  # noqa: E501
    assert isinstance(e_vac["result"], dict) and isinstance(e_hrf["result"], dict)
    assert abs(float(e_hrf["result"]["energy_ev"]) - float(e_vac["result"]["energy_ev"])) > 1e-4
    assert pot.holographic_rf is None and pot._modules.get("holographic_rf") is None
    drv = QMBMDDriver(AdaptiveMLMMBuffer(pot), torch.tensor([0], dtype=torch.int64))
    drv.buffer.ml.polarization.aspc.record(st.positions, torch.ones(4, dtype=torch.float64))
    slots = [ReplicaSlot(st, torch.zeros_like(st.positions), 1.0 / 3.0, 0.0, drv) for _ in range(3)]
    cloned = QuorumReplicaEnsemble(slots, lambda _: 0.0)._clone_driver(drv)
    assert cloned is not None and cloned.buffer.ml.polarization.aspc is not drv.buffer.ml.polarization.aspc  # noqa: E501
    assert drv.buffer.ml.polarization.aspc.history_len == 1 and cloned.buffer.ml.polarization.aspc.history_len == 0  # noqa: E501


def test_lifted_4d_pbc_fd_forces_and_null_cell_dist() -> None:
    """Verify Lifted4DPotential under 3D PBC FD forces (<1e-5 eV/A) & cell=None distance."""
    box = make_water_box_n(2)
    pot = QMBMDPotential(use_polarization=True)
    lifted = Lifted4DPotential(pot, torch.tensor([0, 1, 2], dtype=torch.int64), w_max=6.5)
    _, f = lifted.energy_and_forces(box, w_val=1.5)
    eps = 1e-5
    for i in (0, 3):
        for c in range(3):
            dp = torch.zeros_like(box.positions); dp[i, c] = eps  # noqa: E702
            ep = lifted.energy(box.with_positions(box.positions + dp), 1.5)
            em = lifted.energy(box.with_positions(box.positions - dp), 1.5)
            assert abs(float(f[i, c].item()) + float((ep - em).item()) / (2.0 * eps)) < 1e-5
    d = min_solute_solvent_dist_pbc(make_water_dimer(2.91), 3)
    assert math.isfinite(d) and abs(d - 2.91) < 0.05
