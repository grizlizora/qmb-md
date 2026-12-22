"""O(N*z) Rust-CSR conservative ClassicalBioMM (TIP3P water + bio LJ & analytical grad)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from qmb_md.constants import quintic_band, quintic_cutoff
from qmb_md.contracts import KE_EV_ANG, AtomState, pbc_min_half_length
from qmb_md.neighbor_edges import build_differentiable_csr_edges
from qmb_md.pair_helpers import water_atom_mask
from qmb_md.pair_terms import DifferentiablePairTerms
from qmb_md.periodic_table import rvdw_ang
from qmb_md.rust_bridge import rust_backend_available
from qmb_md.topology import MolecularTopology, infer_topology

_BIO_EPS_EV: dict[int, float] = {1: 0.00068, 6: 0.00370, 7: 0.00740, 8: 0.00660, 15: 0.00870, 16: 0.01080}  # noqa: E501


def quintic_switch(d: torch.Tensor, r_in: float, r_out: float) -> torch.Tensor: return quintic_band(d, r_in, r_out)  # noqa: E701,E501
def linear_ramp_switch(d: torch.Tensor, r_in: float, r_out: float) -> torch.Tensor: return 1.0 - torch.clamp((d - float(r_in)) / max(1e-6, float(r_out) - float(r_in)), 0.0, 1.0)  # noqa: E701,E501
def hard_step_switch(d: torch.Tensor, r_cut: float) -> torch.Tensor: return (d <= float(r_cut)).to(d.dtype)  # noqa: E701,E501


def water_oxygen_mask(state: AtomState, topo: MolecularTopology) -> torch.Tensor:
    dt, dev, m_ids, n_m = state.positions.dtype, state.positions.device, topo.mol_ids, topo.n_mols
    z_m = torch.zeros(n_m, device=dev, dtype=torch.int64)
    sz = z_m.clone().index_add_(0, m_ids, torch.ones(state.n_atoms, device=dev, dtype=torch.int64))
    no, nh = z_m.clone().index_add_(0, m_ids, (state.species == 8).to(torch.int64)), z_m.clone().index_add_(0, m_ids, (state.species == 1).to(torch.int64))  # noqa: E501
    return ((state.species == 8) & ((sz == 3) & (no == 1) & (nh == 2))[m_ids]).to(dt)


def _bio_lj_params(species: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    sig = rvdw_ang(species, dt) * 1.7817974362806785
    eps_t = torch.full((119,), 0.0040, device=species.device, dtype=dt)
    for z, ev in _BIO_EPS_EV.items(): eps_t[z] = ev  # noqa: E701
    return sig, eps_t[species.clamp(0, 118)]


def _to_bytes(t: torch.Tensor, dt: type[np.generic]) -> bytes:
    return bytes(np.ascontiguousarray(t.detach().cpu().numpy(), dtype=dt).tobytes())


class _RustPairwiseMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, pos: torch.Tensor, cell_b: bytes | None, pbc: tuple[bool, bool, bool], r_cap: float, q: torch.Tensor, sp: torch.Tensor, mol_ids: torch.Tensor, all_w3: bool, w_m: torch.Tensor | None) -> torch.Tensor:  # noqa: E501
        from qmb_md.rust_bridge import _RUST
        pos_b, q_b, sp_b, m_b = _to_bytes(pos, np.float64), _to_bytes(q, np.float64), _to_bytes(sp, np.uint32), _to_bytes(mol_ids, np.uint32)  # noqa: E501
        if all_w3: wm_b = sig_b = eps_b = b""  # noqa: E701
        else:
            assert w_m is not None
            sig, eps = _bio_lj_params(sp, pos.dtype)
            wm_b, sig_b, eps_b = _to_bytes(w_m, np.uint8), _to_bytes(sig, np.float64), _to_bytes(eps, np.float64)  # noqa: E501
        e_val, f_bytes = _RUST.py_classical_mm_nonbonded(pos_b, cell_b, pbc, float(r_cap), q_b, sp_b, m_b, bool(all_w3), wm_b, sig_b, eps_b)  # noqa: E501
        ctx.save_for_backward(-torch.from_numpy(np.frombuffer(f_bytes, dtype=np.float64).copy().reshape(-1, 3)).to(device=pos.device, dtype=pos.dtype))  # noqa: E501
        return torch.tensor(float(e_val), device=pos.device, dtype=pos.dtype)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> tuple[object, ...]:  # noqa: E501
        return grad_out * ctx.saved_tensors[0], None, None, None, None, None, None, None, None  # type: ignore[attr-defined]  # noqa: E501


class ClassicalWaterMM(nn.Module):
    """Conservative O(N*z) CSR flexible ClassicalBioMM: TIP3P water + bio LJ & covalent."""

    def __init__(self, r_cut: float = 8.0) -> None:
        super().__init__()
        self.r_cut, self.covalent = float(r_cut), DifferentiablePairTerms()

    def mm_charges(self, state: AtomState, topo: MolecularTopology) -> torch.Tensor:
        dt, dev = state.positions.dtype, state.positions.device
        q = -0.834 * (state.species == 8).to(dt) + 0.417 * (state.species == 1).to(dt)
        if state.charges is not None: q = state.charges.to(device=dev, dtype=dt)  # noqa: E701
        m_ids = topo.mol_ids
        q_mol = torch.zeros(topo.n_mols, device=dev, dtype=dt).index_add_(0, m_ids, q)
        cnt = torch.zeros(topo.n_mols, device=dev, dtype=dt).index_add_(0, m_ids, torch.ones_like(q))  # noqa: E501
        return q - (q_mol / cnt.clamp_min(1.0))[m_ids] if abs(state.total_charge) < 1e-15 else q

    def energy_fast(self, state: AtomState, topo: MolecularTopology | None = None) -> torch.Tensor:
        """Exact analytical-gradient total MM energy via zero-alloc Rust linked-cell kernel."""
        st = state.to_fp64_safe()
        tp = infer_topology(st) if topo is None else topo
        if (st.cell is not None and st.cell.requires_grad) or not rust_backend_available():
            return self.energy(st)
        r_pbc = pbc_min_half_length(st.cell, st.pbc)
        r_cap = min(self.r_cut, r_pbc) if r_pbc is not None else self.r_cut
        c_b = np.ascontiguousarray(st.cell.detach().cpu().numpy(), dtype=np.float64).tobytes() if st.cell is not None else None  # noqa: E501
        w_m = None if tp.all_water_3 else water_atom_mask(st.species, tp)
        e_nb: torch.Tensor = _RustPairwiseMM.apply(st.positions, c_b, st.pbc, r_cap, self.mm_charges(st, tp), st.species, tp.mol_ids, tp.all_water_3, w_m)  # noqa: E501
        return self.covalent.covalent_energy(st, tp).sum() + e_nb

    def atomic_energies(
        self, state: AtomState, topo: MolecularTopology | None = None, *, include_coul: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        st = state.to_fp64_safe()
        tp = infer_topology(st) if topo is None else topo
        dt, dev, n = st.positions.dtype, st.positions.device, st.n_atoms
        r_pbc = pbc_min_half_length(st.cell, st.pbc)
        r_cap = min(self.r_cut, r_pbc) if r_pbc is not None else self.r_cut
        u, v, disp = build_differentiable_csr_edges(st, r_cap, undirected=True)
        e_intra, e_lj, e_coul = self.covalent.covalent_energy(st, tp), torch.zeros(n, device=dev, dtype=dt), torch.zeros(n, device=dev, dtype=dt)  # noqa: E501
        if u.numel() > 0:
            im = torch.nonzero(tp.mol_ids.index_select(0, u) != tp.mol_ids.index_select(0, v), as_tuple=False).reshape(-1)  # noqa: E501
            if im.numel() > 0:
                u, v, disp = u.index_select(0, im), v.index_select(0, im), disp.index_select(0, im)
                r2 = (disp * disp).sum(dim=-1); r = torch.sqrt(r2 + 1e-18); f_c = quintic_cutoff(r, r_cap)  # noqa: E501,E702
                su, sv = st.species.index_select(0, u), st.species.index_select(0, v)
                if tp.all_water_3:
                    oo = torch.nonzero((su == 8) & (sv == 8), as_tuple=False).reshape(-1)
                    if oo.numel() > 0:
                        uo, vo, sr6 = u.index_select(0, oo), v.index_select(0, oo), (9.9225 / (r2.index_select(0, oo) + 0.36)).pow(3)  # noqa: E501
                        eo = 0.5 * f_c.index_select(0, oo) * (0.0264 * (sr6 * sr6 - sr6))
                        e_lj = e_lj.index_add(0, uo, eo).index_add(0, vo, eo)
                else:
                    r_sc2 = r2 + 0.36; sr6_w = (9.9225 / r_sc2).pow(3)  # noqa: E702
                    elj_w = ((su == 8) & (sv == 8)).to(dt) * (0.0264 * (sr6_w * sr6_w - sr6_w))
                    w_m = water_atom_mask(st.species, tp); ww = w_m.index_select(0, u) & w_m.index_select(0, v)  # noqa: E501,E702
                    sig, eps = _bio_lj_params(st.species, dt)
                    sr6_b = ((0.5 * (sig.index_select(0, u) + sig.index_select(0, v))).pow(2) / r_sc2).pow(3)  # noqa: E501
                    elj_e = 0.5 * f_c * torch.where(ww, elj_w, 4.0 * torch.sqrt(eps.index_select(0, u) * eps.index_select(0, v)) * (sr6_b * sr6_b - sr6_b))  # noqa: E501
                    e_lj = e_lj.index_add(0, u, elj_e).index_add(0, v, elj_e)
                if include_coul:
                    q = self.mm_charges(st, tp)
                    ec_e = 0.5 * KE_EV_ANG * q.index_select(0, u) * q.index_select(0, v) * f_c * torch.erf(0.95 * r) / r  # noqa: E501
                    e_coul = e_coul.index_add(0, u, ec_e).index_add(0, v, ec_e)
        return e_intra + e_lj, e_coul

    def energy(self, state: AtomState) -> torch.Tensor:
        loc, coul = self.atomic_energies(state)
        return (loc + coul).sum()
