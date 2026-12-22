"""4D w-axis spatial lifting potential (r_4D = sqrt(r^2 + dw^2), zero 3D-overlap singularity)."""

from __future__ import annotations

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.classical_mm import quintic_switch
from qmb_md.contracts import AtomState, check_finite
from qmb_md.energy_head import QMBMDPotential


def _substate(
    state: AtomState, idx: torch.Tensor, *, total_charge: float = 0.0,
    mol_ids: torch.Tensor | None = None, bonds: torch.Tensor | None = None,
) -> AtomState:
    return AtomState(
        state.positions[idx], state.species[idx],
        charges=state.charges[idx] if state.charges is not None else None,
        cell=state.cell, pbc=state.pbc, total_charge=float(total_charge),
        masses=state.masses[idx] if state.masses is not None else None,
        mol_ids=mol_ids, bonds=bonds,
    )


def _slice_topology(
    state: AtomState, idx: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    dev = idx.device
    m_sub = None
    if state.mol_ids is not None:
        _, m_sub = torch.unique(state.mol_ids[idx], return_inverse=True)
    if state.bonds is None:
        return m_sub, None
    remap = torch.full((state.n_atoms,), -1, device=dev, dtype=torch.int64)
    remap[idx] = torch.arange(idx.shape[0], device=dev, dtype=torch.int64)
    bu, bv = remap[state.bonds[:, 0]], remap[state.bonds[:, 1]]
    keep = (bu >= 0) & (bv >= 0)
    return m_sub, torch.stack([bu[keep], bv[keep]], dim=-1)


@PUZZLE_REGISTRY.register("quantum_bio_hybrids", "spatial_lifting_4d")
class Lifted4DPotential:
    """C^2 conservative 4D w-lifted potential: r_4D = sqrt(r^2 + dw^2) + smooth decoupling."""

    def __init__(
        self, pot: QMBMDPotential, solute_indices: torch.Tensor, *, w_max: float = 6.5
    ) -> None:
        self.pot, self.sol_idx = pot, solute_indices.detach().to(torch.int64).reshape(-1)
        self.w_max = max(1.0, float(w_max))
        self.last_dec: float | None = None
        self._sub_cache: list[tuple[int, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]]] = []  # noqa: E501

    def env_indices(self, n: int, dev: torch.device) -> torch.Tensor:
        mask = torch.ones(n, device=dev, dtype=torch.bool)
        mask[self.sol_idx.to(dev)] = False
        return torch.nonzero(mask, as_tuple=False).reshape(-1)

    def _cached_subs(self, st: AtomState, sol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:  # noqa: E501
        for n_ref, b_ref, m_ref, res in self._sub_cache:
            if n_ref == st.n_atoms and b_ref is st.bonds and m_ref is st.mol_ids: return res  # noqa: E701
        env = self.env_indices(st.n_atoms, sol.device)
        ms, bs = _slice_topology(st, sol)
        me, be = _slice_topology(st, env) if env.numel() > 0 else (None, None)
        res = (env, ms, bs, me, be)
        self._sub_cache.append((st.n_atoms, st.bonds, st.mol_ids, res)); del self._sub_cache[:-16]  # noqa: E702
        return res

    def energy(
        self, state: AtomState, w: torch.Tensor | float, *, e_dec_in: float | None = None
    ) -> torch.Tensor:
        st = state.to_fp64_safe()
        dev, sol = st.positions.device, self.sol_idx.to(st.positions.device)
        w_t = w if isinstance(w, torch.Tensor) else torch.tensor(float(w), device=dev, dtype=torch.float64)  # noqa: E501
        lam = quintic_switch(w_t.abs(), 0.0, self.w_max)
        lam_v = float(lam.detach().item())
        if lam_v >= 1.0 - 1e-15:
            self.last_dec = None
            if not w_t.requires_grad and abs(float(w_t.item())) == 0.0: return check_finite(self.pot.energy(st), "e_lifted_4d")  # noqa: E501,E701
            w_vec = torch.zeros(st.n_atoms, device=dev, dtype=torch.float64).index_add(0, sol, w_t.expand(sol.shape[0]))  # noqa: E501
            return check_finite(self.pot.energy(st.with_w_coords(w_vec)), "e_lifted_4d")
        if e_dec_in is not None: e_dec = torch.tensor(float(e_dec_in), device=dev, dtype=torch.float64); self.last_dec = float(e_dec_in)  # noqa: E501,E701,E702
        else:
            e_dec = self._decoupled_energy(st, sol)
            self.last_dec = float(e_dec.detach().item())
        if lam_v <= 1e-15: return check_finite(e_dec + 0.0 * w_t, "e_lifted_4d")  # noqa: E701
        w_vec = torch.zeros(st.n_atoms, device=dev, dtype=torch.float64).index_add(0, sol, w_t.expand(sol.shape[0]))  # noqa: E501
        return check_finite(lam * self.pot.energy(st.with_w_coords(w_vec)) + (1.0 - lam) * e_dec, "e_lifted_4d")  # noqa: E501

    def _decoupled_energy(self, st: AtomState, sol: torch.Tensor) -> torch.Tensor:
        env, ms, bs, me, be = self._cached_subs(st, sol)
        if sol.numel() == 0:
            if env.numel() == 0: return torch.zeros((), device=st.positions.device, dtype=torch.float64)  # noqa: E501,E701
            q_e = float(st.charges[env].sum().item()) if st.charges is not None else st.total_charge
            return self.pot.energy(_substate(st, env, total_charge=q_e, mol_ids=me, bonds=be))
        q_s = float(st.charges[sol].sum().item()) if st.charges is not None else st.total_charge
        e_sol = self.pot.energy(_substate(st, sol, total_charge=q_s, mol_ids=ms, bonds=bs), allow_holographic=False)  # noqa: E501
        if env.numel() == 0: return e_sol  # noqa: E701
        q_e = float(st.charges[env].sum().item()) if st.charges is not None else 0.0
        return e_sol + self.pot.energy(_substate(st, env, total_charge=q_e, mol_ids=me, bonds=be))

    def decoupled_energy_and_forces(self, state: AtomState) -> tuple[float, torch.Tensor]:
        st = state.to_fp64_safe(); pos = st.positions.detach().requires_grad_(True)  # noqa: E702
        e_d = self._decoupled_energy(st.with_positions(pos), self.sol_idx.to(pos.device))
        return float(e_d.detach().item()), (-torch.autograd.grad(e_d, pos)[0]).detach()

    def energy_and_forces(self, state: AtomState, w_val: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: E501
        st = state.to_fp64_safe(); pos = st.positions.detach().requires_grad_(True); self.last_dec = None  # noqa: E501,E702
        e = self.energy(st.with_positions(pos), float(w_val))
        return e.detach(), check_finite(-torch.autograd.grad(e, pos)[0], "f_4d").detach()

    def energy_forces_dedw(
        self, state: AtomState, w_val: float,
        *, dec_cache: tuple[float, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact FP64 (E, F = -dE/dr, dE/dw) in one autograd pass (exact dec_cache reuse)."""
        aw = abs(float(w_val))
        if aw == 0.0 or (aw >= self.w_max and dec_cache is None):
            e, f = self.energy_and_forces(state, w_val)
            return e, f, torch.zeros((), device=e.device, dtype=torch.float64)
        st = state.to_fp64_safe(); pos = st.positions.detach().requires_grad_(True)  # noqa: E702
        w_t = torch.tensor(float(w_val), device=pos.device, dtype=torch.float64, requires_grad=True)
        self.last_dec = None
        if dec_cache is not None and aw > 0.0:
            e_d, f_d = dec_cache
            lam_v = float(quintic_switch(w_t.abs(), 0.0, self.w_max).detach().item())
            e = self.energy(st.with_positions(pos), w_t, e_dec_in=e_d)
            gp, gw = torch.autograd.grad(e, (pos, w_t), allow_unused=True)
            self.last_dec = e_d
            f_out = (-gp if gp is not None else torch.zeros_like(pos)) + (1.0 - lam_v) * f_d
            gw_t = gw if gw is not None else torch.zeros_like(w_t)
            return e.detach(), check_finite(f_out, "f_4d").detach(), check_finite(gw_t, "dedw_4d").detach()  # noqa: E501
        e = self.energy(st.with_positions(pos), w_t)
        gp, gw = torch.autograd.grad(e, (pos, w_t), create_graph=False)
        return e.detach(), check_finite(-gp, "f_4d").detach(), check_finite(gw, "dedw_4d").detach()
