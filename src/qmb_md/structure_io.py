"""XYZ/PDB parser (Z=1..118) & BindingDB/CASP multi-element & peptide builders (W5-4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from qmb_md.contracts import AtomState
from qmb_md.periodic_table import SYMBOL_TO_Z
from qmb_md.topology import infer_topology


def _sym_to_z(tok: str) -> int:
    s = "".join(ch for ch in tok.strip() if ch.isalpha()).upper()
    if s in SYMBOL_TO_Z: return SYMBOL_TO_Z[s]  # noqa: E701
    if len(s) >= 2 and s[:2] in SYMBOL_TO_Z: return SYMBOL_TO_Z[s[:2]]  # noqa: E701
    if s and s[0] in SYMBOL_TO_Z: return SYMBOL_TO_Z[s[0]]  # noqa: E701
    raise ValueError(f"Unrecognized chemical element symbol '{tok}'")


_TWO_MH = frozenset({"ZN", "FE", "MG", "CA", "CL", "BR", "NA", "MN", "CU", "CO", "NI", "SE", "PT", "AU", "AG", "AL", "SI", "LI"})  # noqa: E501
_ONE_ORG = frozenset("CNOSHPFIBK")


def _pdb_elem_z(rec: str, name4: str, el2: str, res3: str = "") -> int:
    if el2: return _sym_to_z(el2)  # noqa: E701
    s = name4.strip().upper(); letters = "".join(ch for ch in name4 if ch.isalpha()).upper()  # noqa: E702
    if s in _TWO_MH and (rec == "HETATM" or (name4 and name4[0] != " ")): return SYMBOL_TO_Z[s]  # noqa: E501,E701
    if len(s) >= 3 and s[-1].isdigit() and letters[:2] in ("CA", "CO", "NA") and res3.strip().upper() not in ("ION", "NA", "CA", "CO"): return SYMBOL_TO_Z[letters[0]]  # noqa: E501,E701
    if len(letters) >= 2 and letters[:2] in _TWO_MH and (rec == "HETATM" or (name4 and name4[0] != " ")): return SYMBOL_TO_Z[letters[:2]]  # noqa: E501,E701
    if letters and letters[0] in _ONE_ORG: return SYMBOL_TO_Z[letters[0]]  # noqa: E701
    return _sym_to_z(name4)


def _pdb_charge(tok: str) -> float:
    t = tok.strip()
    if len(t) == 2 and t[0].isdigit() and t[1] in "+-": return float(t[0]) * (1.0 if t[1] == "+" else -1.0)  # noqa: E501,E701
    if len(t) == 2 and t[1].isdigit() and t[0] in "+-": return float(t[1]) * (1.0 if t[0] == "+" else -1.0)  # noqa: E501,E701
    return 0.0


def load_xyz_or_pdb(path: str | Path) -> AtomState:
    """Parse standard .xyz or .pdb into an FP64 AtomState with inferred topology (Z=1..118)."""
    p = Path(path); lines = p.read_text(encoding="utf-8").splitlines()  # noqa: E702
    coords: list[list[float]] = []; specs: list[int] = []; q_tot = 0.0  # noqa: E702
    cell: torch.Tensor | None = None; pbc = (False, False, False)  # noqa: E702
    if p.suffix.lower() == ".xyz":
        n_exp = int(lines[0].strip())
        for ln in lines[2 : 2 + n_exp]:
            parts = ln.split()
            if len(parts) < 4: continue  # noqa: E701
            specs.append(_sym_to_z(parts[0]))
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    else:
        for ln in lines:
            rec = ln[:6].strip()
            if rec == "ENDMDL" and coords: break  # noqa: E701
            if rec == "CRYST1" and len(ln) >= 33:
                a, b, c = float(ln[6:15]), float(ln[15:24]), float(ln[24:33])
                al, be, ga = (math.radians(float(ln[33:40])), math.radians(float(ln[40:47])), math.radians(float(ln[47:54]))) if len(ln) >= 54 else (math.pi / 2.0,) * 3  # noqa: E501
                ca, cb, cg, sg = math.cos(al), math.cos(be), math.cos(ga), max(1e-12, math.sin(ga))
                cx, cy = c * cb, c * (ca - cb * cg) / sg; cz = math.sqrt(max(1e-12, c * c - cx * cx - cy * cy))  # noqa: E501,E702
                cell = torch.tensor([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [cx, cy, cz]], dtype=torch.float64); pbc = (True, True, True)  # noqa: E501,E702
            elif rec in ("ATOM", "HETATM") and len(ln) >= 54:
                if len(ln) > 16 and ln[16] not in (" ", "A"): continue  # noqa: E701
                el = ln[76:78].strip() if len(ln) >= 78 else ""
                specs.append(_pdb_elem_z(rec, ln[12:16], el, ln[17:20] if len(ln) >= 20 else ""))
                coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                if len(ln) > 78: q_tot += _pdb_charge(ln[78:80])  # noqa: E701
    if not coords: raise ValueError(f"No atoms parsed from '{p}'")  # noqa: E701
    st = AtomState(torch.tensor(coords, dtype=torch.float64), torch.tensor(specs, dtype=torch.int64), cell=cell, pbc=pbc, total_charge=q_tot)  # noqa: E501
    tp = infer_topology(st)
    return AtomState(st.positions, st.species, cell=cell, pbc=pbc, total_charge=q_tot, mol_ids=tp.mol_ids, bonds=tp.bonds)  # noqa: E501


def _nerf(a: np.ndarray, b: np.ndarray, c: np.ndarray, length: float, ang_deg: float, dih_deg: float) -> np.ndarray:  # noqa: E501
    bc = (c - b) / max(1e-12, float(np.linalg.norm(c - b)))
    nrm = np.cross(b - a, bc); n_len = float(np.linalg.norm(nrm))  # noqa: E702
    if n_len < 1e-10:
        alt = np.array([0.0, 0.0, 1.0]) if abs(bc[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        nrm = np.cross(alt, bc); n_len = float(np.linalg.norm(nrm))  # noqa: E702
    nrm = nrm / n_len; m_v = np.cross(nrm, bc)  # noqa: E702
    th, ph = math.radians(180.0 - ang_deg), math.radians(dih_deg)
    out: np.ndarray = c + length * (math.cos(th) * bc + math.sin(th) * (math.cos(ph) * m_v + math.sin(ph) * nrm))  # noqa: E501
    return out


def build_peptide_conformation(
    phi: float, psi: float, omega: float = 180.0, n_res: int = 5, *, oop_deg: float = 0.0
) -> AtomState:
    """Build Ac-(Gly)_n-NHMe peptide with exact internal coordinates, sp2 amides & i->i+4 HBs."""
    pts: list[np.ndarray] = [
        np.array([0.0, 0.0, 0.0]), np.array([1.52, 0.0, 0.0]),
        np.array([1.52 + 1.23 * math.cos(math.radians(60.0)), 1.23 * math.sin(math.radians(60.0)), 0.0]),  # noqa: E501
    ]
    sp: list[int] = [6, 6, 8]
    bnds: list[tuple[int, int]] = [(0, 1), (1, 2)]
    i_prev_ca, i_prev_c, i_prev_o = 0, 1, 2
    for _r in range(n_res):
        i_n = len(pts); p_n = _nerf(pts[i_prev_o], pts[i_prev_ca], pts[i_prev_c], 1.33, 116.5, 180.0); pts.append(p_n); sp.append(7); bnds.append((i_prev_c, i_n))  # noqa: E501,E702
        i_hn = len(pts); pts.append(_nerf(pts[i_prev_ca], pts[i_prev_c], p_n, 1.01, 120.0, omega - 180.0 + oop_deg)); sp.append(1); bnds.append((i_n, i_hn))  # noqa: E501,E702
        i_ca = len(pts); p_ca = _nerf(pts[i_prev_ca], pts[i_prev_c], p_n, 1.46, 121.5, omega); pts.append(p_ca); sp.append(6); bnds.append((i_n, i_ca))  # noqa: E501,E702
        i_c = len(pts); p_c = _nerf(pts[i_prev_c], p_n, p_ca, 1.52, 111.0, phi); pts.append(p_c); sp.append(6); bnds.append((i_ca, i_c))  # noqa: E501,E702
        for h_dih in (phi + 120.0, phi - 120.0):
            pts.append(_nerf(pts[i_prev_c], p_n, p_ca, 1.09, 109.5, h_dih)); sp.append(1); bnds.append((i_ca, len(pts) - 1))  # noqa: E501,E702
        pts.append(_nerf(p_n, p_ca, p_c, 1.23, 120.5, psi + 180.0 + oop_deg)); sp.append(8); bnds.append((i_c, len(pts) - 1))  # noqa: E501,E702
        i_prev_ca, i_prev_c, i_prev_o = i_ca, i_c, len(pts) - 1
    # Terminal NH-CH3 cap (provides acceptor-free final N-H donor for i->i+4 H-bond)
    i_nt = len(pts); p_nt = _nerf(pts[i_prev_o], pts[i_prev_ca], pts[i_prev_c], 1.33, 116.5, 180.0); pts.append(p_nt); sp.append(7); bnds.append((i_prev_c, i_nt))  # noqa: E501,E702
    pts.append(_nerf(pts[i_prev_ca], pts[i_prev_c], p_nt, 1.01, 120.0, omega - 180.0 + oop_deg)); sp.append(1); bnds.append((i_nt, len(pts) - 1))  # noqa: E501,E702
    pts.append(_nerf(pts[i_prev_ca], pts[i_prev_c], p_nt, 1.46, 121.5, omega)); sp.append(6); bnds.append((i_nt, len(pts) - 1))  # noqa: E501,E702
    return AtomState(
        torch.tensor(np.vstack(pts), dtype=torch.float64), torch.tensor(sp, dtype=torch.int64),
        mol_ids=torch.zeros(len(pts), dtype=torch.int64), bonds=torch.tensor(bnds, dtype=torch.int64),  # noqa: E501
    )


def build_casp_helix_and_decoys() -> tuple[AtomState, dict[str, AtomState]]:
    """Return canonical alpha-helix native peptide + 3 misfolded/stretched/clashed decoys."""
    native = build_peptide_conformation(-57.0, -47.0, 180.0, n_res=5)
    decoys = {
        "extended_strand": build_peptide_conformation(-135.0, 135.0, 180.0, n_res=5),
        "twisted_misfold": build_peptide_conformation(60.0, -120.0, 115.0, n_res=5, oop_deg=35.0),
        "clashed_collapse": build_peptide_conformation(-32.0, -24.0, 180.0, n_res=5),
    }
    return native, decoys
