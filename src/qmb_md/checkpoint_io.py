"""FP64 SHA-256 checkpoint I/O & Bernal-Fowler tetrahedral liquid-water box (Stage 4, W4-1)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from qmb_md.contracts import AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import rot_axes, water_bonds_and_mols, water_monomer

_TETRA_CACHE: dict[tuple[int, int, int], AtomState] = {}
_DIAMOND_A = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
_DIAMOND_B = ((0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25))
_DONOR_A = (np.array([1.0, 1.0, 1.0]), np.array([1.0, -1.0, -1.0]))
_DONOR_B = (np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0, -1.0]))


def _state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over sorted parameter names, shapes, dtypes & raw CPU bytes."""
    h = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        t = state_dict[name].detach().cpu().contiguous()
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def save_potential_checkpoint(
    pot: QMBMDPotential, path: str | Path, *, metadata: dict[str, object] | None = None
) -> str:
    """Serialize FP64 QMBMDPotential state_dict + metadata with SHA-256 tamper-detection digest."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for k, v in pot.state_dict().items():
        t = v.detach().cpu()
        sd[k] = t.to(torch.float64) if t.is_floating_point() else t.clone()
    meta: dict[str, object] = {"schema_version": 1, "zero_posthoc_offset": True}
    if metadata:
        meta.update(metadata)
    if meta.get("zero_posthoc_offset") is not True:
        raise ValueError("Checkpoint metadata must enforce zero_posthoc_offset=True (K15)")
    digest = _state_dict_sha256(sd)
    torch.save({"state_dict": sd, "metadata": meta, "sha256": digest}, out_path)
    return digest


def load_potential_checkpoint(pot: QMBMDPotential, path: str | Path) -> dict[str, object]:
    """Verify SHA-256, FP64 dtypes & zero_posthoc_offset before loading into QMBMDPotential."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"state_dict", "metadata", "sha256"}.issubset(payload): raise ValueError("Invalid checkpoint structure")  # noqa: E501,E701
    sd_raw, meta_raw, saved_sha = payload["state_dict"], payload["metadata"], str(payload["sha256"])
    if not isinstance(sd_raw, dict) or not isinstance(meta_raw, dict): raise ValueError("Invalid checkpoint state_dict or metadata")  # noqa: E501,E701
    sd: dict[str, torch.Tensor] = {str(k): v for k, v in sd_raw.items()}
    if _state_dict_sha256(sd) != saved_sha: raise ValueError("Checkpoint SHA-256 mismatch")  # noqa: E501,E701
    if meta_raw.get("zero_posthoc_offset") is not True: raise ValueError("Checkpoint rejected: zero_posthoc_offset must be True (K15)")  # noqa: E501,E701
    for k, t in sd.items():
        if t.is_floating_point() and t.dtype != torch.float64: raise ValueError(f"Checkpoint tensor '{k}' must be torch.float64, got {t.dtype}")  # noqa: E501,E701
    mk = set(pot.state_dict().keys())
    res = pot.load_state_dict({k: v for k, v in sd.items() if not (k.startswith("holographic_rf.") and k not in mk)}, strict=False)  # noqa: E501
    bad_m, bad_u = [k for k in res.missing_keys if not k.startswith("holographic_rf.")], [k for k in res.unexpected_keys if not k.startswith("holographic_rf.")]  # noqa: E501
    if bad_m or bad_u: raise RuntimeError(f"Checkpoint core key mismatch: missing={bad_m}, unexpected={bad_u}")  # noqa: E501,E701
    return dict(meta_raw)


def _small_rot(rng: np.random.Generator, max_rad: float) -> np.ndarray:
    ax = rng.normal(size=3)
    ax /= max(1e-12, float(np.linalg.norm(ax)))
    ang = float(rng.uniform(-max_rad, max_rad))
    c, s = math.cos(ang), math.sin(ang)
    k = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    res: np.ndarray = np.eye(3) + s * k + (1.0 - c) * (k @ k)
    return res


def make_tetrahedral_water_box(
    n_side: int = 4, sd_steps: int = 12, seed: int = 2026
) -> AtomState:
    """Build Bernal-Fowler tetrahedral H-bonded PBC water box (rho~0.997, r_OO~2.7-2.9 A)."""
    key = (int(n_side), int(sd_steps), int(seed))
    if key in _TETRA_CACHE:
        c_st = _TETRA_CACHE[key]
        return c_st.with_cell(c_st.positions.clone(), c_st.cell.clone() if c_st.cell is not None else None)  # noqa: E501
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    n_w = int(n_side) ** 3
    box_len = (float(n_w) * 18.01528 * 1.66053906660 / 0.997) ** (1.0 / 3.0)
    coords, specs = [], []
    if n_side % 2 == 0:
        m_c, a_c = n_side // 2, box_len / float(n_side // 2)
        for ix in range(m_c):
            for iy in range(m_c):
                for iz in range(m_c):
                    base = np.array([ix, iy, iz], dtype=np.float64)
                    for sub, dons in ((_DIAMOND_A, _DONOR_A), (_DIAMOND_B, _DONOR_B)):
                        rot0 = rot_axes(dons[0] + dons[1], dons[0] - dons[1])
                        for fx_p in sub:
                            org = (base + np.array(fx_p)) * a_c + rng.uniform(-0.18, 0.18, size=3)
                            c_w, s_w = water_monomer(tuple(org.tolist()), _small_rot(rng, 0.22) @ rot0)  # noqa: E501
                            coords.append(c_w); specs.extend(s_w)  # noqa: E702
    else:
        step = box_len / float(n_side)
        rot0 = rot_axes(_DONOR_A[0] + _DONOR_A[1], _DONOR_A[0] - _DONOR_A[1])
        for ix in range(n_side):
            for iy in range(n_side):
                for iz in range(n_side):
                    sh = 0.25 if ((ix + iy + iz) & 1) else -0.25
                    org = (np.array([ix + 0.5, iy + 0.5, iz + 0.5]) + sh * 0.25) * step
                    org = org + rng.uniform(-0.18, 0.18, size=3)
                    c_w, s_w = water_monomer(tuple(org.tolist()), _small_rot(rng, 0.25) @ rot0)
                    coords.append(c_w); specs.extend(s_w)  # noqa: E702
    mols, bonds = water_bonds_and_mols(n_w)
    cur = AtomState(
        torch.tensor(np.vstack(coords), dtype=torch.float64), torch.tensor(specs, dtype=torch.int64),  # noqa: E501
        cell=torch.eye(3, dtype=torch.float64) * box_len, pbc=(True, True, True),
        mol_ids=mols, bonds=bonds,
    )
    if sd_steps > 0:
        pot = QMBMDPotential(use_polarization=True)
        for _ in range(int(sd_steps)):
            _, f = pot.energy_and_forces(cur)
            st = 0.04 * f
            st = st * (0.02 / st.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
            cur = cur.with_positions(cur.positions + st)
    _TETRA_CACHE[key] = cur
    return cur.with_cell(cur.positions.clone(), cur.cell.clone() if cur.cell is not None else None)
