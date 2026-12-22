"""Safe AST-only parser for official Psi4 S22/S66 database files (zero exec())."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qmb_md.periodic_table import SYMBOL_TO_Z

PSI4_S22_RAW_URL = "https://raw.githubusercontent.com/psi4/psi4/master/psi4/share/psi4/databases/S22.py"
PSI4_S66_RAW_URL = "https://raw.githubusercontent.com/psi4/psi4/master/psi4/share/psi4/databases/S66.py"
BOHR_TO_ANG = 0.529177210903
S22_SUBSETS: dict[int, str] = {
    **{i: "H-bonded" for i in (1, 2, 3, 4, 5, 6, 7)},
    **{i: "Dispersion" for i in (8, 9, 10, 11, 12, 14, 20)},
    **{i: "Mixed" for i in (13, 15, 16, 17, 18, 19, 21, 22)},
}
_KEY_RE = re.compile(r"^(?:[A-Za-z0-9_]+-)?(\d+)(?:-([A-Za-z0-9_]+))?$")


@dataclass(frozen=True)
class S22Entry:
    index: int; key: str; name: str; subset: str  # noqa: E702
    symbols: list[str]; coords_ang: np.ndarray; split_idx: int; ref_kcal: float  # noqa: E702
    charge_a: int = 0; charge_b: int = 0  # noqa: E702


def _ast_val(node: ast.AST, env: dict[str, str]) -> str | int | float | None:
    if isinstance(node, ast.Call) and node.args: node = node.args[0]  # noqa: E701
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float)): return node.value  # noqa: E501,E701
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ast_val(node.operand, env)
        return (-v if isinstance(node.op, ast.USub) else v) if isinstance(v, (int, float)) else None
    if isinstance(node, ast.Name): return env.get(node.id)  # noqa: E701
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        fmt = _ast_val(node.left, env)
        elts = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
        vals = [_ast_val(e, env) for e in elts]
        if isinstance(fmt, str) and all(v is not None for v in vals): return fmt % tuple(vals)  # noqa: E501,E701
    return None


def _parse_geo(text: str) -> tuple[list[str], np.ndarray, int, int, int]:
    syms: list[str] = []; coords: list[list[float]] = []; split_idx, scale = -1, 1.0  # noqa: E702
    chg_a = chg_b = 0
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line: continue  # noqa: E701
        low = line.lower()
        if low.startswith("units"):
            toks = set(low.split())
            if "bohr" in toks or "au" in toks: scale = BOHR_TO_ANG  # noqa: E701
            elif "angstrom" in toks or "ang" in toks: scale = 1.0  # noqa: E701
            continue
        if line == "--": split_idx = len(syms); continue  # noqa: E701,E702
        p = line.split()
        if len(p) == 2 and p[0].lstrip("+-").isdigit() and p[1].isdigit():
            if split_idx < 0: chg_a = int(p[0])  # noqa: E701
            else: chg_b = int(p[0])  # noqa: E701
            continue
        if len(p) >= 4 and p[0].upper() in SYMBOL_TO_Z:
            syms.append(p[0].capitalize()); coords.append([float(p[1]), float(p[2]), float(p[3])])  # noqa: E702
    if split_idx <= 0 or split_idx >= len(syms): raise ValueError(f"Bad split {split_idx}/{len(syms)}")  # noqa: E501,E701
    return syms, np.asarray(coords, dtype=np.float64) * scale, split_idx, chg_a, chg_b


def _infer_subset(idx: int, dbse: str, raw_tag: str, n_total: int) -> str:
    up = raw_tag.strip().upper()
    if up.startswith("HB-") or up.startswith("HB "): return "H-bonded"  # noqa: E701
    if up.startswith("DD-") or up.startswith("DD "): return "Dispersion"  # noqa: E701
    if up.startswith("MX-") or up.startswith("MX "): return "Mixed"  # noqa: E701
    if dbse.upper() == "S66" or n_total > 22:
        return "H-bonded" if idx <= 23 else ("Dispersion" if idx <= 46 else "Mixed")
    return S22_SUBSETS.get(idx, "Other")


def parse_psi4_dimer_db(path: Path) -> list[S22Entry]:
    """Safely parse Psi4 S22/S66/A24/BBI/HSG files via ast.parse without ever calling exec()."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    env: dict[str, str] = {"dbse": "S22"}; bind_alias = "BIND"  # noqa: E702
    d: dict[str, dict[str, str | float]] = {"BIND": {}, "TAGL": {}, "GEOS": {}}
    for st in tree.body:
        if not isinstance(st, ast.Assign) or len(st.targets) != 1: continue  # noqa: E701
        tgt, val = st.targets[0], st.value
        if isinstance(tgt, ast.Name):
            if tgt.id == "dbse" and isinstance(val, ast.Constant) and isinstance(val.value, str): env["dbse"] = val.value  # noqa: E501,E701
            elif tgt.id == "BIND" and isinstance(val, ast.Name) and val.id.startswith("BIND"): bind_alias = val.id  # noqa: E501,E701
            elif (tgt.id in d or tgt.id.startswith("BIND")) and isinstance(val, ast.Dict):
                tgt_d = d.setdefault(tgt.id, {})
                for kn, vn in zip(val.keys, val.values, strict=True):
                    kv, vv = (_ast_val(kn, env) if kn is not None else None), _ast_val(vn, env)
                    if isinstance(kv, str) and isinstance(vv, (str, int, float)):
                        tgt_d[kv] = float(vv) if tgt.id.startswith("BIND") else str(vv)
        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and (tgt.value.id in d or tgt.value.id.startswith("BIND")):  # noqa: E501
            kv, vv = _ast_val(tgt.slice, env), _ast_val(val, env)
            if isinstance(kv, str) and isinstance(vv, (str, int, float)):
                d.setdefault(tgt.value.id, {})[kv] = float(vv) if tgt.value.id.startswith("BIND") else str(vv)  # noqa: E501
    refs = d.get(bind_alias) or d.get("BIND_S22B") or d.get("BIND_S66") or next((v for k, v in d.items() if k.startswith("BIND") and v), {})  # noqa: E501
    raw_items: list[tuple[int, str, str]] = []; ord_i = 0  # noqa: E702
    for g_key, g_val in d["GEOS"].items():
        if not isinstance(g_val, str): continue  # noqa: E701
        base = g_key[:-6] if g_key.endswith("-dimer") else g_key
        if base not in refs: continue  # noqa: E701
        ord_i += 1
        m = _KEY_RE.match(g_key)
        idx = int(m.group(1)) if (m and m.group(2) in (None, "dimer")) else ord_i
        raw_items.append((idx, base, g_val))
    n_tot = len(raw_items); entries: list[S22Entry] = []  # noqa: E702
    for idx, base, g_val in raw_items:
        syms, coords, split, ca, cb = _parse_geo(g_val)
        tag_b = str(d["TAGL"].get(base, "")).strip()
        tag_d = str(d["TAGL"].get(f"{base}-dimer", "")).strip()
        name = (tag_d if (tag_d and not tag_d.startswith("Dimer from ")) else (tag_b or base))
        sub = _infer_subset(idx, env["dbse"], tag_b or tag_d, n_tot)
        entries.append(S22Entry(idx, base, name, sub, syms, coords, split, float(refs[base]), ca, cb))  # noqa: E501
    entries.sort(key=lambda e: e.index)
    if not entries: raise ValueError(f"No Psi4 dimer entries parsed from {path}")  # noqa: E701
    return entries


def parse_psi4_s22(path: Path) -> list[S22Entry]:
    """Backwards-compatible alias parsing Psi4 S22.py safely without exec()."""
    return parse_psi4_dimer_db(path)
