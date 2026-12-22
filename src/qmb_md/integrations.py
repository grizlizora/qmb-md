"""Industry-standard adapters: ASE Calculator, OpenMM nn.Module & JSON-RPC 2.0 (W7-2)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from qmb_md.barostat import virial_stress_and_forces
from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.io_formats import load_structure
from qmb_md.rust_bridge import rust_backend_available

EV_TO_KJ_MOL: float = 96.48533212331002
NM_TO_ANG: float = 10.0

try:
    from ase.calculators.calculator import Calculator as _ASEBase
    _HAS_ASE = True
except ImportError:
    _HAS_ASE = False
    class _ASEBase:  # type: ignore[no-redef]
        implemented_properties: list[str] = []
        def __init__(self, **_kwargs: Any) -> None: self.results: dict[str, Any] = {}; self.atoms: Any = None  # noqa: E501,E701,E702


def _atoms_to_state(atoms: Any) -> tuple[AtomState, tuple[bytes, bytes, bytes, tuple[bool, bool, bool], bytes]]:  # noqa: E501
    pos = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
    sp = np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int64)
    pr = atoms.get_pbc(); pbc = (bool(pr[0]), bool(pr[1]), bool(pr[2]))  # noqa: E702
    cn = np.ascontiguousarray(atoms.get_cell(), dtype=np.float64)
    cell = torch.tensor(cn, dtype=torch.float64) if (any(pbc) and abs(float(np.linalg.det(cn))) > 1e-12) else None  # noqa: E501
    q_t: torch.Tensor | None = None; q_tot = 0.0; q_bytes = b""  # noqa: E702
    if hasattr(atoms, "get_initial_charges"):
        qa = np.ascontiguousarray(atoms.get_initial_charges(), dtype=np.float64); q_bytes = qa.tobytes()  # noqa: E501,E702
        if qa.shape == (pos.shape[0],) and float(np.abs(qa).max()) > 1e-12: q_t = torch.tensor(qa, dtype=torch.float64); q_tot = float(qa.sum())  # noqa: E501,E701,E702
    st = AtomState(torch.tensor(pos, dtype=torch.float64), torch.tensor(sp, dtype=torch.int64), charges=q_t, cell=cell, pbc=pbc, total_charge=q_tot)  # noqa: E501
    return st, (pos.tobytes(), sp.tobytes(), cn.tobytes(), pbc, q_bytes)


class QMBMDCalculator(_ASEBase):  # type: ignore[misc]
    """ASE-compatible Calculator (works with ase.Atoms or duck-typed Atoms objects)."""
    implemented_properties: list[str] = ["energy", "forces", "stress"]
    def __init__(self, pot: QMBMDPotential | None = None, *, use_holographic_rf: bool = False, **kwargs: Any) -> None:  # noqa: E501
        super().__init__(**kwargs)
        self.pot = pot if pot is not None else QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField() if use_holographic_rf else None)  # noqa: E501
        self.results: dict[str, Any] = {}; self._cache_key: tuple[bytes, bytes, bytes, tuple[bool, bool, bool], bytes] | None = None  # noqa: E501,E702
    def calculate(self, atoms: Any = None, properties: list[str] | None = None, system_changes: list[str] | None = None) -> None:  # noqa: E501
        if atoms is not None: self.atoms = atoms  # noqa: E701
        if self.atoms is None: raise ValueError("No Atoms object supplied to QMBMDCalculator")  # noqa: E501,E701
        props = list(properties) if properties is not None else ["energy", "forces"]
        st, key = _atoms_to_state(self.atoms)
        if self._cache_key == key and all(p in self.results for p in props): return  # noqa: E701
        if "stress" in props:
            if st.cell is None or not any(st.pbc): raise ValueError("Stress requires a periodic Atoms cell")  # noqa: E501,E701
            e, f, s = virial_stress_and_forces(self.pot, st); sn = s.detach().cpu().numpy().astype(np.float64)  # noqa: E501,E702
            voigt = np.array([sn[0, 0], sn[1, 1], sn[2, 2], 0.5 * (sn[1, 2] + sn[2, 1]), 0.5 * (sn[0, 2] + sn[2, 0]), 0.5 * (sn[0, 1] + sn[1, 0])], dtype=np.float64)  # noqa: E501
            self.results = {"energy": float(e.item()), "forces": f.detach().cpu().numpy().astype(np.float64), "stress": voigt}  # noqa: E501
        else:
            e, f = self.pot.energy_and_forces(st)
            self.results = {"energy": float(e.item()), "forces": f.detach().cpu().numpy().astype(np.float64)}  # noqa: E501
        self._cache_key = key
    def get_potential_energy(self, atoms: Any = None, force_consistent: bool = False) -> float:
        _ = force_consistent; self.calculate(atoms, ["energy", "forces"]); return float(self.results["energy"])  # noqa: E501,E702
    def get_forces(self, atoms: Any = None) -> NDArray[np.float64]:
        self.calculate(atoms, ["energy", "forces"]); return np.asarray(self.results["forces"], dtype=np.float64)  # noqa: E501,E702
    def get_stress(self, atoms: Any = None) -> NDArray[np.float64]:
        self.calculate(atoms, ["energy", "forces", "stress"]); return np.asarray(self.results["stress"], dtype=np.float64)  # noqa: E501,E702


class OpenMMForceAdapter(nn.Module):
    """OpenMM / openmm-ml compatible FP64 force adapter (nm -> kJ/mol & kJ/(mol*nm))."""

    def __init__(self, pot: QMBMDPotential, species: torch.Tensor, *, charges: torch.Tensor | None = None, total_charge: float = 0.0, pbc: tuple[bool, bool, bool] = (False, False, False), mol_ids: torch.Tensor | None = None, bonds: torch.Tensor | None = None) -> None:  # noqa: E501
        super().__init__()
        self.pot, self.species, self.charges = pot, species.detach().to(torch.int64), charges
        self.total_charge, self.pbc, self.mol_ids, self.bonds = float(total_charge), pbc, mol_ids, bonds  # noqa: E501

    def forward(self, positions_nm: torch.Tensor, box_vectors_nm: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: E501
        pos_ang = positions_nm.to(dtype=torch.float64) * NM_TO_ANG; dev = pos_ang.device  # noqa: E702
        cell_ang = box_vectors_nm.to(device=dev, dtype=torch.float64) * NM_TO_ANG if box_vectors_nm is not None else None  # noqa: E501
        pbc = (True, True, True) if (cell_ang is not None and not any(self.pbc)) else (self.pbc if cell_ang is not None else (False, False, False))  # noqa: E501
        q_d = self.charges.to(device=dev, dtype=torch.float64) if self.charges is not None else None; m_d = self.mol_ids.to(dev) if self.mol_ids is not None else None; b_d = self.bonds.to(dev) if self.bonds is not None else None  # noqa: E501,E702
        st = AtomState(pos_ang, self.species.to(dev), charges=q_d, cell=cell_ang, pbc=pbc, total_charge=self.total_charge, mol_ids=m_d, bonds=b_d)  # noqa: E501
        e_ev, f_ev_ang = self.pot.energy_and_forces(st)
        return e_ev * EV_TO_KJ_MOL, f_ev_ang * (EV_TO_KJ_MOL * NM_TO_ANG)


def _rpc_state(params: dict[str, Any]) -> AtomState:
    if "path" in params: return load_structure(str(params["path"]))  # noqa: E701
    pos, sp = torch.tensor(params["positions"], dtype=torch.float64), torch.tensor(params["species"], dtype=torch.int64)  # noqa: E501
    cell = torch.tensor(params["cell"], dtype=torch.float64) if params.get("cell") is not None else None  # noqa: E501
    pbc_p = params.get("pbc", [False, False, False] if cell is None else [True, True, True])
    q_t = torch.tensor(params["charges"], dtype=torch.float64) if params.get("charges") is not None else None  # noqa: E501
    m_t = torch.tensor(params["mol_ids"], dtype=torch.int64) if params.get("mol_ids") is not None else None  # noqa: E501
    b_t = torch.tensor(params["bonds"], dtype=torch.int64).reshape(-1, 2) if params.get("bonds") is not None else None  # noqa: E501
    q_tot = float(params["total_charge"]) if "total_charge" in params else (float(q_t.sum().item()) if q_t is not None else 0.0)  # noqa: E501
    return AtomState(pos, sp, charges=q_t, cell=cell, pbc=(bool(pbc_p[0]), bool(pbc_p[1]), bool(pbc_p[2])), total_charge=q_tot, mol_ids=m_t, bonds=b_t)  # noqa: E501


def _rpc_pot(pot: QMBMDPotential | None, params: dict[str, Any]) -> QMBMDPotential:
    has_sm = "solvation_mode" in params or "use_holographic_rf" in params
    sm = str(params.get("solvation_mode", "single_sphere" if params.get("use_holographic_rf") else "none")).lower()  # noqa: E501
    hrf = HolographicReactionField(mode=sm) if sm != "none" else None
    if pot is None: return QMBMDPotential(use_polarization=True, holographic_rf=hrf)  # noqa: E701
    if (not has_sm) or (hrf is None and pot.holographic_rf is None) or (hrf is not None and pot.holographic_rf is not None and pot.holographic_rf.mode == sm): return pot  # noqa: E501,E701
    p_u = copy.copy(pot); p_u._modules = pot._modules.copy(); p_u.holographic_rf = hrf; return p_u  # noqa: E501,E702
def handle_rpc_request(req: dict[str, object], pot: QMBMDPotential | None = None) -> dict[str, object]:  # noqa: E501
    """Pure JSON-RPC 2.0 dispatcher for cross-language integration (TS/Rust/C++/Go/Web)."""
    req_id, method, raw_p = req.get("id"), str(req.get("method", "")), req.get("params")
    if raw_p is not None and not isinstance(raw_p, dict): return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}  # noqa: E501,E701
    params: dict[str, Any] = dict(raw_p) if isinstance(raw_p, dict) else {}
    try:
        if method == "capabilities":
            res: dict[str, object] = {"version": "0.1.0", "methods": ["capabilities", "energy", "forces", "md"], "formats": ["pdb", "xyz", "extxyz", "sdf", "mol"], "fp64": True, "rust_core_active": rust_backend_available(), "zero_posthoc_offset": True}  # noqa: E501
        elif method in ("energy", "forces"):
            p_u = _rpc_pot(pot, params); st = _rpc_state(params); e_ev, f_ev = p_u.energy_and_forces(st)  # noqa: E501,E702
            res = {"n_atoms": st.n_atoms, "energy_ev": float(e_ev.item()), "energy_kcal": float(e_ev.item()) * KCAL_PER_EV, "zero_posthoc_offset": True}  # noqa: E501
            if method == "forces":
                res["forces_ev_ang"] = f_ev.detach().cpu().tolist(); res["max_force_ev_ang"] = float(f_ev.abs().max().item())  # noqa: E501,E702
        elif method == "md":
            from qmb_md.api import run_md
            rep = run_md(_rpc_state(params), ensemble=str(params.get("ensemble", "nve")), steps=int(params.get("steps", 10)), dt_fs=float(params.get("dt_fs", 0.25)), temperature_k=float(params.get("temperature_k", 300.0)), seed=int(params.get("seed", 2026)), pot=_rpc_pot(pot, params))  # noqa: E501
            res = {"ensemble": rep.ensemble, "steps": rep.steps, "mean_temp_k": rep.mean_temp_k, "mean_pressure_bar": rep.mean_pressure_bar, "final_energy_ev": rep.final_energy_ev, "zero_posthoc_offset": True}  # noqa: E501
        else: return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}  # noqa: E501,E701
        return {"jsonrpc": "2.0", "id": req_id, "result": res}
    except Exception as exc: return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}  # noqa: E501,E701
