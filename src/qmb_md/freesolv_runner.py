"""Official MobleyLab FreeSolv blind hydration free-energy runner."""

from __future__ import annotations

import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.io_formats import load_structure
from qmb_md.s22_runner import pearson_corr, spearman_corr

FREESOLV_DB_URL = "https://raw.githubusercontent.com/MobleyLab/FreeSolv/master/database.txt"
FREESOLV_SDF_TAR_URL = "https://raw.githubusercontent.com/MobleyLab/FreeSolv/master/sdffiles.tar.gz"


@dataclass(frozen=True)
class FreeSolvResult:
    cid: str; name: str; n_atoms: int  # noqa: E702
    qmb_md_kcal: float; expt_kcal: float; err_kcal: float  # noqa: E702


@dataclass(frozen=True)
class FreeSolvReport:
    n_mols: int; mae_kcal: float; rmse_kcal: float; bias_kcal: float  # noqa: E702
    pearson_r: float; spearman_rho: float; shuffled_spearman_rho: float  # noqa: E702
    wall_s: float; zero_posthoc_offset: bool; zero_shot_no_freesolv_training: bool  # noqa: E702
    results: list[FreeSolvResult]


def _download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=45) as resp:  # noqa: S310
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def fetch_freesolv(dest_dir: Path) -> tuple[Path, Path]:
    """Download MobleyLab FreeSolv database.txt and safely extract .sdf files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    db_path = _download_if_missing(FREESOLV_DB_URL, dest_dir / "database.txt")
    tar_path = _download_if_missing(FREESOLV_SDF_TAR_URL, dest_dir / "sdffiles.tar.gz")
    sdf_dir = dest_dir / "sdf"
    if not sdf_dir.exists() or not any(sdf_dir.glob("*.sdf")):
        sdf_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            for mem in tf.getmembers():
                if not mem.isfile() or not mem.name.lower().endswith(".sdf"):
                    continue
                mp = Path(mem.name)
                if mp.is_absolute() or ".." in mp.parts:
                    raise ValueError(f"Unsafe tar member path: {mem.name!r}")
                src = tf.extractfile(mem)
                if src is not None:
                    (sdf_dir / mp.name).write_bytes(src.read())
    return db_path, sdf_dir


def parse_freesolv_database(db_path: Path) -> list[tuple[str, str, float]]:
    """Parse semicolon-delimited MobleyLab FreeSolv database.txt (cid, iupac_name, expt_kcal)."""
    out: list[tuple[str, str, float]] = []
    for raw in db_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"): continue  # noqa: E701
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 4: continue  # noqa: E701
        try: out.append((parts[0], parts[2], float(parts[3])))  # noqa: E701
        except ValueError: continue  # noqa: E701
    return out


def parse_freesolv_uncertainties(db_path: Path) -> dict[str, float]:
    """Parse experimental uncertainties d_expt (kcal/mol) from column 4 (fallback 0.6)."""
    out: dict[str, float] = {}
    for raw in db_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"): continue  # noqa: E701
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 4: continue  # noqa: E701
        try: d_expt = float(parts[4]) if len(parts) >= 5 else 0.6  # noqa: E701
        except ValueError: d_expt = 0.6  # noqa: E701
        out[parts[0]] = max(0.01, d_expt)
    return out


def evaluate_freesolv(
    entries: list[tuple[str, str, float]],
    sdf_dir: Path,
    pot_vac: QMBMDPotential,
    pot_holo: QMBMDPotential,
    *,
    max_mols: int = 50,
    seed: int = 2026,
) -> FreeSolvReport:
    """Evaluate zero-shot holographic Born-Onsager dG_hyd = (E_holo - E_vac) on FreeSolv."""
    t0 = time.perf_counter()
    avail = [e for e in entries if (sdf_dir / f"{e[0]}.sdf").is_file()]
    if not avail:
        raise ValueError(f"No matching .sdf files found in {sdf_dir}")
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(len(avail))[: max(1, min(int(max_mols), len(avail)))]
    selected = [avail[int(i)] for i in sorted(idx.tolist())]
    results: list[FreeSolvResult] = []
    with torch.no_grad():
        for cid, name, expt in selected:
            raw_st = load_structure(sdf_dir / f"{cid}.sdf").to_fp64_safe()
            # Neutral organics: strip OEChem nitro M CHG artifacts so SQE solves charges cleanly
            st = AtomState(raw_st.positions, raw_st.species, mol_ids=raw_st.mol_ids, bonds=raw_st.bonds)  # noqa: E501
            e_v = float(pot_vac.energy(st, allow_holographic=False).item())
            e_h = float(pot_holo.energy(st, allow_holographic=True).item())
            dg = (e_h - e_v) * KCAL_PER_EV
            results.append(FreeSolvResult(cid, name, st.n_atoms, dg, expt, dg - expt))
    pred = np.array([r.qmb_md_kcal for r in results], dtype=np.float64)
    expt_a = np.array([r.expt_kcal for r in results], dtype=np.float64)
    err = pred - expt_a
    shuf_rho = spearman_corr(pred, rng.permutation(expt_a))
    return FreeSolvReport(
        len(results), float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err * err))),
        float(np.mean(err)), pearson_corr(pred, expt_a), spearman_corr(pred, expt_a),
        shuf_rho, round(time.perf_counter() - t0, 3), True, True, results,
    )
