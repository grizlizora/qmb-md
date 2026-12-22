"""Universal cross-platform molecular I/O: SDF/MOL, Extended XYZ & PDB (Stage 7, W7-1)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import torch

from qmb_md.contracts import AtomState
from qmb_md.periodic_table import SYMBOLS
from qmb_md.structure_io import _sym_to_z, load_xyz_or_pdb
from qmb_md.topology import infer_topology

_V2K_CHG: dict[int, float] = {1: 3.0, 2: 2.0, 3: 1.0, 5: -1.0, 6: -2.0, 7: -3.0}
_KV_RE = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')


def _int_pair(ln: str) -> tuple[int, int]:
    try: return int(ln[:3]), int(ln[3:6])  # noqa: E701
    except ValueError: toks = ln.split(); return int(toks[0]), int(toks[1])  # noqa: E701,E702
def load_sdf_mol(path: str | Path) -> AtomState:
    """Parse V2000 .sdf/.mol with explicit covalent bonds & M  CHG formal charges."""
    p = Path(path); lines = p.read_text(encoding="utf-8").splitlines()  # noqa: E702
    if len(lines) < 5: raise ValueError(f"Truncated SDF/MOL file: '{p}'")  # noqa: E701
    n_at, n_bd = _int_pair(lines[3])
    if len(lines) < 4 + n_at + n_bd: raise ValueError(f"Truncated SDF/MOL file: '{p}'")  # noqa: E501,E701
    coords: list[list[float]] = []; specs: list[int] = []; atom_q: list[float] = []  # noqa: E702
    for ln in lines[4 : 4 + n_at]:
        if len(ln) >= 34:
            x, y, z, sym = float(ln[0:10]), float(ln[10:20]), float(ln[20:30]), ln[31:34].strip()
            qc = int(ln[36:39].strip()) if len(ln) >= 39 and ln[36:39].strip().isdigit() else 0
        else:
            ps = ln.split(); x, y, z, sym = float(ps[0]), float(ps[1]), float(ps[2]), ps[3]  # noqa: E702
            qc = int(ps[5]) if len(ps) > 5 and ps[5].isdigit() else 0
        coords.append([x, y, z]); specs.append(_sym_to_z(sym)); atom_q.append(_V2K_CHG.get(qc, 0.0))  # noqa: E501,E702
    bonds: list[tuple[int, int]] = []
    for ln in lines[4 + n_at : 4 + n_at + n_bd]:
        u1, v1 = _int_pair(ln); u, v = u1 - 1, v1 - 1  # noqa: E702
        if 0 <= u < n_at and 0 <= v < n_at and u != v: bonds.append((min(u, v), max(u, v)))  # noqa: E501,E701
    m_chg: dict[int, float] = {}
    for ln in lines[4 + n_at + n_bd :]:
        if ln.startswith(("M  END", "$$$$")): break  # noqa: E701
        if ln.startswith("M  CHG"):
            toks = ln.split(); k = int(toks[2]) if len(toks) > 2 else 0  # noqa: E702
            for ik in range(k):
                ai, qi = int(toks[3 + 2 * ik]) - 1, float(toks[4 + 2 * ik])
                if 0 <= ai < n_at: m_chg[ai] = qi  # noqa: E701
    qv = [m_chg.get(i, 0.0) for i in range(n_at)] if m_chg else atom_q
    q_t = torch.tensor(qv, dtype=torch.float64) if (bool(m_chg) or any(abs(q) > 1e-12 for q in qv)) else None  # noqa: E501
    b_t = torch.tensor(bonds, dtype=torch.int64) if bonds else torch.zeros((0, 2), dtype=torch.int64)  # noqa: E501
    st0 = AtomState(torch.tensor(coords, dtype=torch.float64), torch.tensor(specs, dtype=torch.int64), charges=q_t, total_charge=float(sum(qv)), bonds=b_t)  # noqa: E501
    tp = infer_topology(st0)
    return AtomState(st0.positions, st0.species, charges=q_t, total_charge=float(sum(qv)), mol_ids=tp.mol_ids, bonds=tp.bonds)  # noqa: E501


def load_extxyz(path: str | Path) -> AtomState:
    """Parse Extended XYZ (or plain XYZ) with Lattice, pbc, Properties & optional charge."""
    p = Path(path); lines = p.read_text(encoding="utf-8").splitlines()  # noqa: E702
    if len(lines) < 3: raise ValueError(f"Truncated XYZ/EXTXYZ file: '{p}'")  # noqa: E701
    n_at = int(lines[0].strip())
    kv = {m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3)) for m in _KV_RE.finditer(lines[1])}  # noqa: E501
    cell: torch.Tensor | None = None; pbc: tuple[bool, bool, bool] = (False, False, False)  # noqa: E702
    if "lattice" in kv:
        vals = [float(x) for x in kv["lattice"].split()]
        if len(vals) != 9: raise ValueError("EXTXYZ Lattice must contain 9 floats")  # noqa: E701
        cell = torch.tensor(vals, dtype=torch.float64).reshape(3, 3); pbc = (True, True, True)  # noqa: E702
    if "pbc" in kv:
        rp = kv["pbc"].strip(); pt = list(rp) if (len(rp) == 3 and all(c in "TFtf01" for c in rp)) else rp.split()  # noqa: E501,E702
        if len(pt) == 3: pbc = (pt[0].upper() in ("T", "1", "TRUE"), pt[1].upper() in ("T", "1", "TRUE"), pt[2].upper() in ("T", "1", "TRUE"))  # noqa: E501,E701
    sp_col, pos_col = 0, 1
    if "properties" in kv:
        toks = kv["properties"].split(":"); col = 0  # noqa: E702
        for i in range(0, len(toks) - 2, 3):
            nm, cnt = toks[i].lower(), int(toks[i + 2])
            if nm == "species": sp_col = col  # noqa: E701
            elif nm == "pos": pos_col = col  # noqa: E701
            col += cnt
    coords: list[list[float]] = []; specs: list[int] = []  # noqa: E702
    for ln in lines[2 : 2 + n_at]:
        ps = ln.split()
        if len(ps) <= max(sp_col, pos_col + 2): continue  # noqa: E701
        specs.append(_sym_to_z(ps[sp_col])); coords.append([float(ps[pos_col]), float(ps[pos_col + 1]), float(ps[pos_col + 2])])  # noqa: E501,E702
    if not coords: raise ValueError(f"No atoms parsed from '{p}'")  # noqa: E701
    try: q_tot = float(kv.get("total_charge", kv.get("charge", "0.0")))  # noqa: E701
    except ValueError: q_tot = 0.0  # noqa: E701
    st0 = AtomState(torch.tensor(coords, dtype=torch.float64), torch.tensor(specs, dtype=torch.int64), cell=cell, pbc=pbc, total_charge=q_tot)  # noqa: E501
    tp = infer_topology(st0)
    return AtomState(st0.positions, st0.species, cell=cell, pbc=pbc, total_charge=q_tot, mol_ids=tp.mol_ids, bonds=tp.bonds)  # noqa: E501


def write_extxyz_frame(path: str | Path, state: AtomState, *, energy_ev: float | None = None, forces: torch.Tensor | None = None, append: bool = False) -> None:  # noqa: E501
    """Write an ASE/MACE/Ovito/PyMOL-compatible Extended XYZ frame."""
    st = state.to_fp64_safe(); p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)  # noqa: E702
    hdr: list[str] = []
    if st.cell is not None: hdr.append(f'Lattice="{" ".join(f"{float(v):.10f}" for v in st.cell.detach().cpu().reshape(-1).tolist())}"')  # noqa: E501,E701
    hdr.append("Properties=species:S:1:pos:R:3:forces:R:3" if forces is not None else "Properties=species:S:1:pos:R:3")  # noqa: E501
    hdr.append(f'pbc="{" ".join("T" if b else "F" for b in st.pbc)}"')
    if energy_ev is not None: hdr.append(f"energy={float(energy_ev):.12f}")  # noqa: E701
    if abs(st.total_charge) > 1e-12: hdr.append(f"total_charge={st.total_charge:.6f}")  # noqa: E701
    f_l = forces.detach().cpu().to(torch.float64).tolist() if forces is not None else None; out = [str(st.n_atoms), " ".join(hdr)]  # noqa: E501,E702
    for i, (xyz, z) in enumerate(zip(st.positions.detach().cpu().tolist(), st.species.detach().cpu().tolist(), strict=True)):  # noqa: E501
        row = f"{SYMBOLS[max(1, min(118, int(z))) - 1]:2s} {xyz[0]:16.10f} {xyz[1]:16.10f} {xyz[2]:16.10f}"  # noqa: E501
        if f_l is not None: row += f" {f_l[i][0]:16.10f} {f_l[i][1]:16.10f} {f_l[i][2]:16.10f}"  # noqa: E501,E701
        out.append(row)
    with p.open("a" if append else "w", encoding="utf-8") as fh: fh.write("\n".join(out) + "\n")  # noqa: E701


def write_pdb(path: str | Path, state: AtomState) -> None:
    """Write standard PDB with CRYST1 (when periodic) and cols 77-78 element symbols."""
    st = state.to_fp64_safe(); p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); lines: list[str] = []  # noqa: E501,E702
    if st.cell is not None and any(st.pbc):
        v = st.cell.detach().cpu(); a, b, c = (float(torch.linalg.norm(v[k]).item()) for k in range(3))  # noqa: E501,E702
        def _ang(u: torch.Tensor, w: torch.Tensor) -> float:
            return math.degrees(math.acos(max(-1.0, min(1.0, float((u * w).sum().item()) / max(1e-12, float(torch.linalg.norm(u).item() * torch.linalg.norm(w).item()))))))  # noqa: E501
        lines.append(f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{_ang(v[1], v[2]):7.2f}{_ang(v[0], v[2]):7.2f}{_ang(v[0], v[1]):7.2f} P 1           1")  # noqa: E501
    q_raw = st.charges.detach().cpu().tolist() if st.charges is not None else None
    q_l = q_raw if (q_raw is not None and all(abs(q - round(q)) < 1e-3 for q in q_raw)) else None
    q_rem = int(round(st.total_charge)) if (q_l is None and abs(st.total_charge) >= 0.5) else 0
    for idx, (xyz, z) in enumerate(zip(st.positions.detach().cpu().tolist(), st.species.detach().cpu().tolist(), strict=True), start=1):  # noqa: E501
        sym = SYMBOLS[max(1, min(118, int(z))) - 1]; nm = f" {sym:<3s}" if len(sym) == 1 else f"{sym:<4s}"  # noqa: E501,E702
        iq = int(round(q_l[idx - 1])) if q_l is not None else (q_rem if idx == 1 else 0)
        q_s = f"{min(9, abs(iq))}{'+' if iq > 0 else '-'}" if iq != 0 else "  "
        lines.append(f"ATOM  {idx:5d} {nm:4s} MOL A{1:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {sym:>2s}{q_s}")  # noqa: E501
    lines.append("END"); p.write_text("\n".join(lines) + "\n", encoding="utf-8")  # noqa: E702


def load_structure(path: str | Path) -> AtomState:
    """Auto-dispatch .pdb, .xyz, .extxyz, .sdf, .mol into a verified FP64 AtomState."""
    p = Path(path); suf = p.suffix.lower()  # noqa: E702
    if suf == ".pdb": return load_xyz_or_pdb(p)  # noqa: E701
    if suf in (".xyz", ".extxyz"): return load_extxyz(p)  # noqa: E701
    if suf in (".sdf", ".mol"): return load_sdf_mol(p)  # noqa: E701
    raise ValueError(f"Unsupported structure format '{suf}' for '{p}'")
