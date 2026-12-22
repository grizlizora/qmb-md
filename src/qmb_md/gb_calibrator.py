"""Deterministic 50/50 FreeSolv split & column-standardized IRLS 8-param GB calibrator."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.gb_sasa import GBSASASolvation
from qmb_md.io_formats import load_structure


@dataclass(frozen=True)
class GBCalibrationReport:
    steps: int; n_train: int; init_loss: float; final_loss: float  # noqa: E702
    gamma_cav: float; c_disp: float; c_pi: float  # noqa: E702
    c_don_oh: float; c_don_nh: float; c_acc_o: float; c_acc_n: float  # noqa: E702
    c_gb: float; zero_posthoc_offset: bool  # noqa: E702


def freesolv_inv_var_weight(d_expt: float) -> float:
    """Tier-2 inverse-variance reliability weight w_m = 0.80 / (d_expt^2 + 0.36)."""
    d = max(0.0, float(d_expt))
    return 0.80 / (d * d + 0.36)


def split_freesolv_50_50(
    entries: list[tuple[str, str, float]],
) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
    """Deterministic SHA-256 hash 50% train / 50% blind test split by compound_id (0% overlap)."""
    train: list[tuple[str, str, float]] = []
    test: list[tuple[str, str, float]] = []
    for e in entries:
        h = int(hashlib.sha256(e[0].encode("utf-8")).hexdigest()[:8], 16)
        (train if (h & 1) == 0 else test).append(e)
    return train, test


def _neutral_state(sdf_path: Path) -> AtomState:
    raw = load_structure(sdf_path).to_fp64_safe()
    return AtomState(raw.positions, raw.species, mol_ids=raw.mol_ids, bonds=raw.bonds)


def calibrate_gb_sasa_freesolv(
    train_entries: list[tuple[str, str, float]],
    sdf_dir: Path,
    unc_map: dict[str, float],
    pot_vac: QMBMDPotential,
    pot_gb: QMBMDPotential,
    *,
    steps: int = 80,
    lr: float = 0.04,
    huber_delta: float = 1.5,
    l2_reg: float = 0.60,
) -> GBCalibrationReport:
    """Fit ONLY the 8 GBSASASolvation params via column-standardized IRLS box-constrained Huber."""
    _, _ = pot_vac, lr
    hrf = pot_gb.holographic_rf
    if hrf is None or not isinstance(hrf.gb_sasa, GBSASASolvation):
        raise ValueError("pot_gb must use HolographicReactionField(mode='gb_sasa')")
    gb: GBSASASolvation = hrf.gb_sasa
    params = [
        gb.gamma_cav, gb.c_disp, gb.c_pi, gb.c_don_oh, gb.c_don_nh,
        gb.c_acc_o, gb.c_acc_n, gb.c_gb,
    ]
    feats_list: list[list[float]] = []
    refs_list: list[float] = []
    w_list: list[float] = []
    with torch.no_grad():
        for cid, _, expt in train_entries:
            p = sdf_dir / f"{cid}.sdf"
            if not p.is_file():
                continue
            a_t, d_f, pi_f, doh, dnh, ao, an, e_gb = gb.basis_features(_neutral_state(p))
            feats_list.append([
                float(a_t.item()), -float(d_f.item()), -float(pi_f.item()),
                -float(doh.item()), -float(dnh.item()), -float(ao.item()),
                -float(an.item()), float(e_gb.item()) * KCAL_PER_EV,
            ])
            refs_list.append(float(expt))
            w_list.append(freesolv_inv_var_weight(unc_map.get(cid, 0.6)))
    if not feats_list:
        raise ValueError("No valid training SDFs found for GB+SASA calibration")
    x_mat = torch.tensor(feats_list, dtype=torch.float64)
    y_vec = torch.tensor(refs_list, dtype=torch.float64)
    w_vec = torch.tensor(w_list, dtype=torch.float64)
    w_sum = float(w_vec.sum().item())
    col_s = (x_mat * x_mat).mean(dim=0).sqrt().clamp_min(1e-6)
    xn = x_mat / col_s
    hi = torch.tensor([0.25, 0.25, 0.25, 80.0, 80.0, 80.0, 80.0, 10.0], dtype=torch.float64) * col_s
    u = torch.tensor([float(prm.item()) for prm in params], dtype=torch.float64) * col_s
    init_loss = float((w_vec * F.huber_loss(xn @ u, y_vec, reduction="none", delta=huber_delta)).sum().item()) / w_sum  # noqa: E501
    eye8 = torch.eye(8, dtype=torch.float64)
    n_it = max(10, min(80, int(steps)))
    for _ in range(n_it):
        r = xn @ u - y_vec
        ar = r.abs().clamp_min(1e-12)
        v = w_vec * torch.where(ar <= huber_delta, torch.ones_like(ar), huber_delta / ar)
        g_mat = (xn * v.unsqueeze(-1)).T @ xn + float(l2_reg) * eye8
        b_vec = xn.T @ (v * y_vec)
        for _ in range(40):
            for j in range(8):
                res_j = b_vec[j] - (g_mat[j] @ u) + g_mat[j, j] * u[j]
                u[j] = (res_j / g_mat[j, j]).clamp(0.0, float(hi[j].item()))
    final_loss = float((w_vec * F.huber_loss(xn @ u, y_vec, reduction="none", delta=huber_delta)).sum().item()) / w_sum  # noqa: E501
    theta = u / col_s
    with torch.no_grad():
        for prm, val in zip(params, theta, strict=True):
            prm.copy_(val)
    return GBCalibrationReport(
        n_it, len(feats_list), init_loss, final_loss,
        float(gb.gamma_cav.item()), float(gb.c_disp.item()), float(gb.c_pi.item()),
        float(gb.c_don_oh.item()), float(gb.c_don_nh.item()), float(gb.c_acc_o.item()),
        float(gb.c_acc_n.item()), float(gb.c_gb.item()), True,
    )
