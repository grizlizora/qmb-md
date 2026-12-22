"""High-level Python SDK for QMB-MD: energy, MD, binding dG & progress telemetry (W7-3)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qmb_md import integrators as ig
from qmb_md.barostat import BussiCRescaleBarostat
from qmb_md.binding_cycle import RestrainedLifted4DPotential, standard_state_restraint_kcal
from qmb_md.bindingdb_fixtures import combine_states
from qmb_md.checkpoint_io import load_potential_checkpoint
from qmb_md.constants import KCAL_PER_EV
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, KB_EV_PER_K, AtomState, seed_everything
from qmb_md.energy_head import QMBMDPotential
from qmb_md.fixtures import rot_axes, water_monomer
from qmb_md.holographic_boundary import HolographicReactionField
from qmb_md.hrex_4d import run_4d_hrex_bar
from qmb_md.io_formats import load_structure, write_extxyz_frame
from qmb_md.lifting_4d import Lifted4DPotential
from qmb_md.pbc_solvation import solvate_in_pbc_box
from qmb_md.pol_helpers import fragment_base_charges
from qmb_md.ti_bar import estimate_dg_4d_ti_bar
from qmb_md.topology import infer_topology

DEBYE_PER_E_ANG: float = 4.803204712570263
@dataclass(frozen=True)
class ProgressSnapshot:
    stage: str; percent: float; elapsed_s: float; eta_s: float | None; detail: str  # noqa: E702
@dataclass(frozen=True)
class EnergyReport:
    n_atoms: int; energy_ev: float; energy_kcal: float; max_force_ev_ang: float  # noqa: E702
    net_charge: float; dipole_debye: float; zero_posthoc_offset: bool = True  # noqa: E702
@dataclass(frozen=True)
class MDRunReport:
    ensemble: str; steps: int; mean_temp_k: float; mean_pressure_bar: float | None  # noqa: E702
    final_energy_ev: float; out_traj: str | None; zero_posthoc_offset: bool = True  # noqa: E702

def _resolve(target: str | Path | AtomState) -> AtomState: return target.to_fp64_safe() if isinstance(target, AtomState) else load_structure(target).to_fp64_safe()  # noqa: E501,E701
def _emit(cb: Callable[[ProgressSnapshot], None] | None, stage: str, pct: float, t0: float, detail: str) -> None:  # noqa: E501
    if cb is None: return  # noqa: E701
    el = max(0.0, time.perf_counter() - t0); cb(ProgressSnapshot(stage, min(100.0, max(0.0, pct)), el, None if pct <= 0.0 else (0.0 if pct >= 100.0 else el * (100.0 - pct) / pct), detail))  # noqa: E501,E702

def _make_pot(pot: QMBMDPotential | None, checkpoint: str | Path | None, use_hrf: bool = False, solvation_mode: str = "none") -> QMBMDPotential:  # noqa: E501
    sm = solvation_mode.strip().lower()
    if sm not in ("none", "single_sphere", "gb_sasa"): raise ValueError(f"Unsupported solvation_mode={solvation_mode!r}")  # noqa: E501,E701
    if sm == "none" and use_hrf: sm = "single_sphere"  # noqa: E701
    p = pot if pot is not None else QMBMDPotential(use_polarization=True, holographic_rf=HolographicReactionField(mode=sm) if sm != "none" else None)  # noqa: E501
    if checkpoint is not None: load_potential_checkpoint(p, checkpoint)  # noqa: E701
    return p
def _solvate_droplet(st: AtomState, n_waters: int, seed: int) -> AtomState:
    if n_waters <= 0: return st  # noqa: E701
    tp = infer_topology(st); ps = st.positions.detach().cpu().numpy(); n0 = st.n_atoms  # noqa: E702
    ctr = ps.mean(axis=0); r0 = max(3.2, float(np.linalg.norm(ps - ctr, axis=-1).max()) + 2.75)  # noqa: E702
    ga = math.pi * (3.0 - math.sqrt(5.0)); wc: list[np.ndarray] = []; ws: list[int] = []; wb: list[tuple[int, int]] = []; oxy: list[np.ndarray] = []  # noqa: E501,E702
    for k in range(n_waters):
        sh, idx = k // 12, k % 12; m_sh = min(12, n_waters - sh * 12); r_sh = r0 + 2.85 * sh  # noqa: E702
        y = 1.0 - 2.0 * (idx + 0.5) / float(m_sh); rad = math.sqrt(max(0.0, 1.0 - y * y))  # noqa: E702
        th = ga * idx + 0.1 * seed + 1.3 * sh; u = np.array([math.cos(th) * rad, y, math.sin(th) * rad])  # noqa: E501,E702
        o_p = ctr + r_sh * u
        while oxy and min(float(np.linalg.norm(o_p - o2)) for o2 in oxy) < 2.4: r_sh += 0.5; o_p = ctr + r_sh * u  # noqa: E501,E701,E702
        oxy.append(o_p); cw, sw = water_monomer(tuple(o_p.tolist()), rot_axes(-u, np.array([0.0, 0.0, 1.0])))  # noqa: E501,E702
        off = n0 + 3 * k; wc.append(cw); ws.extend(sw); wb.extend([(off, off + 1), (off, off + 2)])  # noqa: E501,E702
    qs = st.charges.detach().cpu() if st.charges is not None else fragment_base_charges(st, tp).detach().cpu()  # noqa: E501
    qa = torch.zeros(n0 + 3 * n_waters, dtype=torch.float64); qa[:n0] = qs  # noqa: E702
    m0 = int(tp.mol_ids.max().item()) + 1 if n0 > 0 else 0
    ma = tp.mol_ids.detach().cpu().tolist() + [m for m in range(m0, m0 + n_waters) for _ in range(3)]  # noqa: E501
    return AtomState(torch.tensor(np.vstack([ps] + wc), dtype=torch.float64), torch.cat([st.species.detach().cpu(), torch.tensor(ws, dtype=torch.int64)]), charges=qa, total_charge=float(st.total_charge), mol_ids=torch.tensor(ma, dtype=torch.int64), bonds=torch.tensor(tp.bonds.detach().cpu().tolist() + wb, dtype=torch.int64))  # noqa: E501

def predict_energy(target: str | Path | AtomState, *, checkpoint: str | Path | None = None, use_holographic_rf: bool = False, solvation_mode: str = "none") -> EnergyReport:  # noqa: E501
    """Evaluate single-point FP64 energy, forces, charge & dipole (zero post-hoc offset)."""
    st = _resolve(target); pot = _make_pot(None, checkpoint, use_holographic_rf, solvation_mode)  # noqa: E702
    pos = st.positions.detach().requires_grad_(True); bd = pot.evaluate(st.with_positions(pos))  # noqa: E702
    f = (-torch.autograd.grad(bd.e_tot, pos, create_graph=False)[0]).detach()
    e_ev = float(bd.e_tot.detach().item()); ctr = st.positions.mean(dim=0, keepdim=True)  # noqa: E702
    mu = ((st.positions - ctr) * bd.charges.detach().unsqueeze(-1)).sum(0) + bd.dipoles_total.detach().sum(0)  # noqa: E501
    return EnergyReport(st.n_atoms, e_ev, e_ev * KCAL_PER_EV, float(f.abs().max().item()), float(bd.charges.detach().sum().item()), float(torch.linalg.norm(mu).item()) * DEBYE_PER_E_ANG, True)  # noqa: E501

def run_md(
    target: str | Path | AtomState, *, ensemble: str = "nve", steps: int = 20, dt_fs: float = 0.25,
    temperature_k: float = 300.0, out_traj: str | Path | None = None, use_aspc: bool = True,
    progress_cb: Callable[[ProgressSnapshot], None] | None = None, seed: int = 2026,
    checkpoint: str | Path | None = None, pot: QMBMDPotential | None = None,
    use_holographic_rf: bool = False, solvation_mode: str = "none",
) -> MDRunReport:
    """Run FP64 NVE or NPT MD with ASPC, progress telemetry & optional .extxyz output."""
    t0 = time.perf_counter(); ens = ensemble.strip().lower(); n_st = int(steps); temp_k = float(temperature_k)  # noqa: E501,E702
    if ens not in ("nve", "npt") or n_st < 1 or not math.isfinite(temp_k) or temp_k < 0.0: raise ValueError(f"Invalid MD params: ensemble={ensemble}, steps={steps}, temp={temperature_k}")  # noqa: E501,E701
    st = _resolve(target); seed_everything(int(seed)); m = st.resolved_masses()  # noqa: E702
    gen = torch.Generator().manual_seed(int(seed)); v = torch.randn(st.positions.shape, generator=gen, dtype=torch.float64) * torch.sqrt(KB_EV_PER_K * float(temperature_k) / (m * AMU_TO_EV_FS2_ANG2)).unsqueeze(-1)  # noqa: E501,E702
    v = v - (m.unsqueeze(-1) * v).sum(0, keepdim=True) / m.sum(); p_u = _make_pot(pot, checkpoint, use_holographic_rf, solvation_mode); p_u.polarization.set_aspc(bool(use_aspc))  # noqa: E501,E702
    _emit(progress_cb, "md", 0.0, t0, f"init {ens.upper()} N={st.n_atoms}"); ep, f = p_u.energy_and_forces(st)  # noqa: E501,E702
    baro = BussiCRescaleBarostat(temperature_k=float(temperature_k)) if ens == "npt" else None; temps: list[float] = []; press: list[float] = []  # noqa: E501,E701,E702
    try:
        for i in range(1, n_st + 1):
            if baro is not None: st, v, f, tel = baro.step(p_u, st, v, dt_fs, forces_in=f, generator=gen); e_val = tel.energy_pot_ev; press.append(tel.pressure_bar)  # noqa: E501,E701,E702
            else: st, v, f, ep = ig.velocity_verlet_step(st, v, f, dt_fs, p_u.energy_and_forces); e_val = float(ep.item())  # noqa: E501,E701,E702
            temps.append(2.0 * float(ig.kinetic_energy_ev(v, m).item()) / max(1e-12, 3.0 * st.n_atoms * KB_EV_PER_K))  # noqa: E501
            if out_traj is not None: write_extxyz_frame(out_traj, st, energy_ev=e_val, forces=f, append=(i > 1))  # noqa: E501,E701
            _emit(progress_cb, "md", 100.0 * i / n_st, t0, f"step {i}/{n_st} T={temps[-1]:.1f}K")
    finally: p_u.polarization.set_aspc(False)  # noqa: E701
    return MDRunReport(ens, n_st, sum(temps) / len(temps), (sum(press) / len(press)) if press else None, e_val, str(out_traj) if out_traj is not None else None, True)  # noqa: E501

def predict_binding_dg(
    host: str | Path | AtomState, guest: str | Path | AtomState, *, mode: str = "holographic",
    method: str = "bar", n_waters: int = 8, n_windows: int = 4, steps_per_win: int = 2,
    progress_cb: Callable[[ProgressSnapshot], None] | None = None, seed: int = 2026,
    checkpoint: str | Path | None = None, pot: QMBMDPotential | None = None,
) -> dict[str, object]:
    """Compute host-guest binding free energy (4D BAR or 4D-HREX) with zero post-hoc offset."""
    t0 = time.perf_counter(); m_s, meth = mode.lower(), method.lower()  # noqa: E702
    if m_s not in ("droplet", "holographic", "pbc") or meth not in ("bar", "hrex"): raise ValueError(f"Unsupported mode/method: {mode}/{method}")  # noqa: E501,E701
    _emit(progress_cb, "bind", 0.0, t0, f"load host+guest ({m_s}/{meth})"); h_st, g_st = _resolve(host), _resolve(guest); c_raw = combine_states(h_st, g_st)  # noqa: E501,E702
    if m_s == "pbc":
        bl = max(12.0, float((c_raw.positions.max(0).values - c_raw.positions.min(0).values).max().item()) + 6.0)  # noqa: E501
        cplx, solv = solvate_in_pbc_box(c_raw, box_len=bl, sd_steps=2, seed=seed), solvate_in_pbc_box(g_st, box_len=bl, sd_steps=2, seed=seed + 17)  # noqa: E501
    else: cplx, solv = _solvate_droplet(c_raw, n_waters, seed), _solvate_droplet(g_st, n_waters, seed + 17)  # noqa: E501,E701
    _emit(progress_cb, "bind", 20.0, t0, f"solvated cplx={cplx.n_atoms} solv={solv.n_atoms}"); p_u = _make_pot(pot, checkpoint, m_s == "holographic")  # noqa: E501,E702
    l_c = RestrainedLifted4DPotential(p_u, torch.arange(h_st.n_atoms, h_st.n_atoms + g_st.n_atoms, dtype=torch.int64), torch.arange(0, h_st.n_atoms, dtype=torch.int64), r0_ang=2.5, k_ev_ang2=0.20, w_max=6.5)  # noqa: E501
    l_s = Lifted4DPotential(p_u, torch.arange(0, g_st.n_atoms, dtype=torch.int64), w_max=6.5)
    if meth == "hrex":
        rc = run_4d_hrex_bar(l_c, cplx, n_windows=n_windows, n_cycles=max(2, steps_per_win), steps_per_cycle=2, seed=seed); rs = run_4d_hrex_bar(l_s, solv, n_windows=n_windows, n_cycles=max(2, steps_per_win), steps_per_cycle=2, seed=seed + 101)  # noqa: E501,E702
        dg_c, dg_s, ov = rc.dg_bar_kcal, rs.dg_bar_kcal, min(rc.min_overlap, rs.min_overlap)
    else:
        rb = estimate_dg_4d_ti_bar(l_c, cplx, n_windows=n_windows, steps_per_win=steps_per_win, seed=seed); rsb = estimate_dg_4d_ti_bar(l_s, solv, n_windows=n_windows, steps_per_win=steps_per_win, seed=seed + 101)  # noqa: E501,E702
        dg_c, dg_s, ov = rb.dg_bar_kcal, rsb.dg_bar_kcal, min(rb.min_overlap, rsb.min_overlap)
    _emit(progress_cb, "bind", 60.0, t0, f"complex {meth.upper()} dG={dg_c:.2f}")
    dg_r = standard_state_restraint_kcal(2.5, 0.20, 300.0); dg_b = dg_c - dg_s + dg_r; _emit(progress_cb, "bind", 100.0, t0, f"done dG_bind={dg_b:.2f} kcal/mol")  # noqa: E501,E702
    return {"mode": m_s, "method": meth, "dg_bind_kcal": round(dg_b, 4), "dg_complex_kcal": round(dg_c, 4), "dg_solvent_kcal": round(dg_s, 4), "dg_rest_kcal": round(dg_r, 4), "min_overlap": round(ov, 4), "zero_posthoc_offset": True}  # noqa: E501
