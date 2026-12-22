"""Stage 4 CI: FP64 SHA-256 checkpoints, tetrahedral water box & 3-guest SAMPL suite (W4-4)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from qmb_md import fixtures as fx
from qmb_md import observables as obs
from qmb_md.checkpoint_io import (
    load_potential_checkpoint,
    make_tetrahedral_water_box,
    save_potential_checkpoint,
)
from qmb_md.contracts import AtomState
from qmb_md.energy_head import QMBMDPotential
from qmb_md.sampl_suite import (
    SAMPL_GUEST_ORDER,
    evaluate_sampl_18c6_suite,
    make_18c6_guest_legs,
)

_BASE_POT = QMBMDPotential(use_polarization=True)


def test_checkpoint_roundtrip_sha256_and_tetrahedral_water_box(tmp_path: Path) -> None:
    """Verify FP64 checkpoint SHA-256 tamper guard & tetrahedral box eliminates cubic artifact."""
    ckpt = tmp_path / "stage4_ckpt.pt"
    sha = save_potential_checkpoint(_BASE_POT, ckpt, metadata={"tag": "stage4_test"})
    assert len(sha) == 64
    pot2 = QMBMDPotential(use_polarization=True)
    with torch.no_grad():
        pot2.short_range.w_coop3.add_(0.25)
    meta = load_potential_checkpoint(pot2, ckpt)
    assert meta["tag"] == "stage4_test" and meta["zero_posthoc_offset"] is True
    dim = fx.make_water_dimer(2.91)
    with torch.no_grad():
        assert abs(float((_BASE_POT.energy(dim) - pot2.energy(dim)).item())) < 1e-14
    # Tampering with a serialized parameter MUST trigger ValueError (SHA-256 check)
    bad = torch.load(ckpt, map_location="cpu", weights_only=False)
    bad["state_dict"]["short_range.w_coop3"] = bad["state_dict"]["short_range.w_coop3"] + 1e-3
    bad_path = tmp_path / "tampered.pt"
    torch.save(bad, bad_path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_potential_checkpoint(pot2, bad_path)
    # Reject zero_posthoc_offset=False even with valid SHA-256 (K15)
    bad_meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    bad_meta["metadata"]["zero_posthoc_offset"] = False
    bad_meta_p = tmp_path / "bad_meta.pt"
    torch.save(bad_meta, bad_meta_p)
    with pytest.raises(ValueError, match="zero_posthoc_offset"):
        load_potential_checkpoint(pot2, bad_meta_p)
    # Tetrahedral H-bonded 64-water box eliminates cubic 3.15/4.44 A artifact & boosts dH_vap
    t_box = make_tetrahedral_water_box(4, sd_steps=8, seed=2026)
    c_box = fx.make_water_box_n(4)
    assert t_box.cell is not None and c_box.cell is not None
    r_oo, g_oo = obs.compute_rdf(
        [t_box.positions], t_box.species, [t_box.cell], t_box.pbc, 8, 8, r_max=6.0
    )
    pk = int(torch.argmax(g_oo).item())
    r_pk, g_pk = float(r_oo[pk].item()), float(g_oo[pk].item())
    assert 2.5 <= r_pk <= 3.1 and g_pk < 10.0, f"Unexpected tetrahedral peak r={r_pk}, g={g_pk}"
    c_m, s_m = fx.water_monomer()
    m1, b1 = fx.water_bonds_and_mols(1)
    st_m = AtomState(torch.tensor(c_m, dtype=torch.float64), torch.tensor(s_m), mol_ids=m1, bonds=b1)  # noqa: E501
    with torch.no_grad():
        e_gas = float(_BASE_POT.energy(st_m).item())
        dh_tet = obs.enthalpy_of_vaporization_kcal(float(_BASE_POT.energy(t_box).item()), 64, e_gas, 300.0)  # noqa: E501
        dh_cub = obs.enthalpy_of_vaporization_kcal(float(_BASE_POT.energy(c_box).item()), 64, e_gas, 300.0)  # noqa: E501
    assert dh_tet > dh_cub, f"Expected tetrahedral dH_vap ({dh_tet:.3f}) > cubic ({dh_cub:.3f})"


def test_sampl_18c6_three_guest_suite_and_charge_conservation() -> None:
    """Verify clash-free 3-guest 18c6 legs, exact fragment charges & 4D BAR cycle closure."""
    exp_q = {"NH4+": 1.0, "CH3NH3+": 1.0, "CH3OH": 0.0}
    for name in SAMPL_GUEST_ORDER:
        st_c, g_c, h_c, st_s, g_s = make_18c6_guest_legs(name, n_waters=8, seed=2026)
        assert st_c.mol_ids is not None and st_s.mol_ids is not None
        for st in (st_c, st_s):
            heavy = st.species > 1
            d_hh = torch.cdist(st.positions[heavy], st.positions[heavy])
            inter_h = st.mol_ids[heavy][:, None] != st.mol_ids[heavy][None, :]
            assert float(d_hh[inter_h].min().item()) >= 2.5
        with torch.no_grad():
            bd_c, bd_s = _BASE_POT.evaluate(st_c), _BASE_POT.evaluate(st_s)
        w_c = torch.arange(int(g_c[-1].item()) + 1, st_c.n_atoms, dtype=torch.int64)
        w_s = torch.arange(int(g_s[-1].item()) + 1, st_s.n_atoms, dtype=torch.int64)
        assert abs(float(bd_c.charges[h_c].sum().item())) < 1e-10
        assert abs(float(bd_c.charges[g_c].sum().item()) - exp_q[name]) < 1e-10
        assert abs(float(bd_c.charges[w_c].sum().item())) < 1e-10
        assert abs(float(bd_s.charges[g_s].sum().item()) - exp_q[name]) < 1e-10
        assert abs(float(bd_s.charges[w_s].sum().item())) < 1e-10
    suite = evaluate_sampl_18c6_suite(
        _BASE_POT, n_waters=8, n_windows=4, steps_per_win=2, include_nqe=False, seed=2026
    )
    assert len(suite.results) == 3 and suite.zero_posthoc_offset is True and suite.cation_beats_neutral is True  # noqa: E501
    assert suite.min_overlap > 0.1 and math.isfinite(suite.rmse_kcal) and math.isfinite(suite.mae_kcal)  # noqa: E501
    for r in suite.results:
        rep = r.report
        cycle_err = abs(
            rep.dg_bind_kcal - (rep.dg_complex_bar_kcal - rep.dg_solvent_bar_kcal + rep.dg_rest_kcal)  # noqa: E501
        )
        assert cycle_err < 1e-12
