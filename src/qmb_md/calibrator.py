"""Deterministic torch.autograd energy, force & multipole calibrator for QMB-MD (W2, K7)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from qmb_md import fixtures as fx
from qmb_md.contracts import KCAL_PER_EV, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential

DEBYE_PER_E_ANG: float = 4.803204712570263
_RefSet = tuple[AtomState, AtomState, AtomState, list[AtomState], dict[str, AtomState]]
_REF_CACHE: _RefSet | None = None


@dataclass(frozen=True)
class CalibrationReport:
    initial_loss: float; final_loss: float; dimer_de_kcal: float  # noqa: E702
    trimer_e3b_kcal: float; prism_de_kcal: float; monomer_dipole_debye: float; steps: int  # noqa: E702


def _ref_clusters() -> _RefSet:
    global _REF_CACHE
    if _REF_CACHE is None:
        c, s = fx.water_monomer()
        p_m, (m1, b1) = torch.tensor(c, dtype=torch.float64), fx.water_bonds_and_mols(1)
        st_m = AtomState(p_m, torch.tensor(s), mol_ids=m1, bonds=b1)
        dim, tri = fx.make_water_dimer(2.91), fx.make_water_trimer(2.85)
        m2, b2 = fx.water_bonds_and_mols(2)
        pairs = []
        for a, b in ((0, 1), (1, 2), (0, 2)):
            ix = torch.tensor([3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2])
            pairs.append(AtomState(tri.positions[ix], tri.species[ix], mol_ids=m2, bonds=b2))
        _REF_CACHE = (st_m, dim, tri, pairs, fx.make_water_hexamers())
    return _REF_CACHE


def calibration_loss(
    pot: QMBMDPotential, *, ref_dimer_kcal: float = -4.98, ref_trimer_3b_kcal: float = -2.40,
    ref_prism_kcal: float = -45.90, ref_cage_kcal: float = -45.60,
    ref_book_kcal: float = -45.20, ref_ring_kcal: float = -44.30,
    ref_mono_dipole_d: float = 1.855, eval_force_only: bool = False,
    _em_out: list[torch.Tensor] | None = None, _hex_out: list[bool] | None = None,
) -> tuple[torch.Tensor, float, float, float, float]:
    """Differentiable CCSD(T)/CBS energy + isomer-order + multipole-dipole + force loss."""
    st_m, dim, tri, pairs, hex_st = _ref_clusters()
    bd_m = pot.evaluate(st_m)
    e_m = bd_m.e_tot
    if _em_out is not None: _em_out.append(e_m)  # noqa: E701
    e_dim = (pot.energy(dim) - 2.0 * e_m) * KCAL_PER_EV
    e_p = sum((pot.energy(p) for p in pairs), torch.zeros((), dtype=torch.float64))
    e_3b = (pot.energy(tri) - e_p + 3.0 * e_m) * KCAL_PER_EV
    hexes = {k: (pot.energy(st) - 6.0 * e_m) * KCAL_PER_EV for k, st in hex_st.items()}
    loss_e = (
        8.0 * (e_dim - ref_dimer_kcal).pow(2) + 8.0 * (e_3b - ref_trimer_3b_kcal).pow(2)
        + 0.45 * (hexes["Prism"] - ref_prism_kcal).pow(2)
        + 0.20 * (hexes["Cage"] - ref_cage_kcal).pow(2)
        + 0.15 * ((hexes["Book"] - ref_book_kcal).pow(2) + (hexes["Ring"] - ref_ring_kcal).pow(2))
    )
    ord_pen = (
        torch.relu(hexes["Prism"] - hexes["Cage"] + 0.3).pow(2)
        + torch.relu(hexes["Cage"] - hexes["Book"] + 0.3).pow(2)
        + torch.relu(hexes["Book"] - hexes["Ring"] + 0.3).pow(2)
    )
    mu_v = (bd_m.charges.unsqueeze(-1) * st_m.positions).sum(0) + bd_m.dipoles_total.sum(0)
    mu_m = torch.sqrt((mu_v * mu_v).sum() + 1e-18) * DEBYE_PER_E_ANG
    sr_d = pot.short_range(dim)
    loss_dip = 0.5 * (mu_m - ref_mono_dipole_d).pow(2) + 0.05 * (
        sr_d.dipoles_perm.pow(2).mean() + sr_d.quads_perm.pow(2).mean()
    )
    loss_f = torch.zeros((), dtype=torch.float64)
    if torch.is_grad_enabled() or eval_force_only:
        with torch.enable_grad():
            pm = st_m.positions.detach().requires_grad_(True)
            gm = torch.autograd.grad(
                pot.energy(st_m.with_positions(pm)), pm, create_graph=not eval_force_only
            )[0]
            loss_f = 0.05 * (gm * gm).sum()
            loss_f = loss_f.detach() if eval_force_only else loss_f
    tot = loss_e + 5.0 * ord_pen + loss_dip + loss_f
    if _hex_out is not None: _hex_out.append(bool(float(hexes["Prism"].detach()) < float(hexes["Cage"].detach()) < float(hexes["Book"].detach()) < float(hexes["Ring"].detach())))  # noqa: E501,E701
    return (tot, float(e_dim.detach()), float(e_3b.detach()), float(hexes["Prism"].detach()), float(mu_m.detach()))  # noqa: E501


def _adam_step(
    params: list[torch.nn.Parameter], mb: list[torch.Tensor], vb: list[torch.Tensor],
    step: int, lr: float,
) -> None:
    b1c, b2c = 1.0 - 0.9 ** (step + 1), 1.0 - 0.999 ** (step + 1)
    with torch.no_grad():
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            gn = float(p.grad.norm().item())
            g = p.grad * (0.5 / gn) if gn > 0.5 else p.grad
            mb[i].mul_(0.9).add_(g, alpha=0.1); vb[i].mul_(0.999).addcmul_(g, g, value=0.001)  # noqa: E702
            p.addcdiv_(mb[i] / b1c, (vb[i] / b2c).sqrt().add_(1e-8), value=-lr)


def calibrate_potential(
    pot: QMBMDPotential, *, steps: int = 12, lr: float = 3e-4, seed: int = 2026
) -> CalibrationReport:
    """Run guarded FP64 Adam autograd calibration over energy & multipole nn.Parameters."""
    seed_everything(seed)
    sr = pot.short_range
    params = [
        sr.w_coop3, sr.w_quad, sr.w_biv, sr.w_chir, sr.rho0_raw, sr.c_atm_raw, sr.c_dip_cov,
        sr.c_dip_ind, sr.c_quad_cov, sr.c_quad_ind, sr.pairs.hb_depth_raw, sr.pairs.hb_width_raw,
        sr.pairs.pauli_log_a,
    ]
    cur_lr, init_l, best_l = float(lr), float("inf"), float("inf")
    best_p = [p.detach().clone() for p in params]
    mb, vb = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
    for step in range(max(1, int(steps))):
        for p in params: p.grad = None  # noqa: E701
        loss, _, _, _, _ = calibration_loss(pot)
        cur_l = float(loss.item())
        if step == 0:
            init_l = best_l = cur_l
        elif cur_l > best_l:
            with torch.no_grad():
                for p, bp, m, v in zip(params, best_p, mb, vb, strict=True): p.copy_(bp); m.zero_(); v.zero_()  # noqa: E501,E701,E702
            cur_lr *= 0.25; loss, _, _, _, _ = calibration_loss(pot)  # noqa: E702
        else:
            best_l, best_p = cur_l, [p.detach().clone() for p in params]
        loss.backward()  # type: ignore[no-untyped-call]
        _adam_step(params, mb, vb, step, cur_lr)
    with torch.no_grad():
        fin_t, d_v, t_v, p_v, m_v = calibration_loss(pot, eval_force_only=True)
        if float(fin_t.item()) > best_l:
            for p, bp in zip(params, best_p, strict=True): p.copy_(bp)  # noqa: E701
            fin_t, d_v, t_v, p_v, m_v = calibration_loss(pot, eval_force_only=True)
    return CalibrationReport(init_l, float(fin_t.item()), d_v, t_v, p_v, m_v, int(steps))
