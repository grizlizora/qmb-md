# Reproducible Verification Guide (`VERIFY.md`)

Run every check below from the `qmb_md/` repository root with your virtual environment activated (`.venv/bin/...` on macOS/Linux or `.\.venv\Scripts\...` on Windows). All verification runs are deterministic (`seed = 2026`), offline (except explicit `--fetch` benchmarks), strictly FP64 on CPU, and enforce `zero_posthoc_offset = true`.

## 1. Build & Install Native Rust/PyO3 Core + CLI Entrypoint

```bash
maturin develop --release
python -m pip install --no-deps --no-build-isolation -e .
```

**Expected:** Builds `qmb_md._rust_core` (`v0.1.0`) in release mode (flat 3D linked-cell PBC neighbors + analytical-gradient `ClassicalBioMM` nonbonded kernel + matrix-free PCG) and installs the `qmb-md` CLI script.

## 2. Rust Core Unit Tests (`5/5`)

```bash
cd rust_core && cargo test --verbose
cd ..
```

**Expected:** `test result: ok. 5 passed; 0 failed` (covering `halfEvenDiv`, triclinic PBC neighbors, fixed-point accumulators, CoW arena, and matrix-free PCG).

## 3. Full Python Physics & Integration Test Suite (`66/66`)

```bash
pytest -v tests/
```

**Expected:** **`66 passed`** (`0` failures, `0` skipped), covering:
- `Gate 0`: Finite-difference force conservation (`< 1e-6 eV/Å`), $O(3)/E(3)$ equivariance (`< 1e-10`), $C^2$ continuity, exact 3D SPME-FFT + `k=0` jellium parity, and falsifiable negative checks.
- `Gate 1`: Pure NVE energy conservation, `cycle_residual` time-reversibility, `BAOAB-rRESPA`, stationary overlap-save `adQTB-r` colored-noise NQE (`[260, 340] K` free proton at `1536` and `3000` steps), and quorum replicas.
- `Gate 2`: CCSD(T)/CBS water dimer dissociation, trimer 3B cooperativity, and hexamer isomer ordering (`Prism < Cage < Book < Ring`).
- `Gate 3–5`: Virial stress, `BAOCAB` NPT barostat, double-decoupling 4D BAR binding cycle, SHA-256 `weights_only=True` checkpoints, universal $Z = 1\text{–}118$ periodic table, 3D-PBC solvation (with inter-water H-clash guard), and SAMPL/BindingDB/CASP suites.
- `Stage 6–9 (v0.1.0)`: `TriPlusPiThole` (`0.0` water drift, `c_quad_pi` live $E_{\text{LR}}$, FD `< 1e-7 eV/Å`), 8-param NSD `Gaussian-GB` + Multi-Directional 3D COSMO + Valence/Resonance SQE (`FD < 1e-7 eV/Å`, `max_eig <= 0`, $E(3) < 10^{-12}$ eV), exact $O(N_{\text{QM}})$ subgraph `AdaptiveMLMMBuffer` (`r_halo = 8.5 Å`, active-only `ThymusImmuneGuard`, PBC-wrapped center, charged ligand conservation), Rust `cell_grid`/`mm_kernel` exact half-shell & unwrapped MIC parity (`< 1e-12 eV`), per-atom PBC water `rho_hb` continuity (`< 1e-6 eV`), Thole/Tang-Toennies $r \to 0$ Taylor stability, `N=1` guard, `_TOPO_CACHE` version/device safety, `.sdf`/`.pdb`/`.extxyz` I/O, JSON-RPC 2.0, `9/9` formal verification, and cross-project stability/diagnostics modules (`mondrian_aci`, `spectral_guards`, `quorum_sheaf`, `online_diagnostics`).

## 4. Strict Static Typing & Lint Gates

```bash
mypy --strict src/
ruff check .
```

**Expected:**
- `mypy --strict src/`: `Success: no issues found in 74 source files`
- `ruff check .`: `All checks passed!`

## 5. Physics Ablation, Buffer Comparison & Scaling Benchmark

```bash
python benchmarks/ablation_suite.py
```

**Expected (`~0.9 s`, exit code `0`):**
- `dimer_err_kcal <= 0.05` (`0.047 kcal/mol` on `v0.1.0`), `trimer_3B_err_kcal <= 0.05` (`0.039 kcal/mol`), `dimer_e_coop_kcal == 0.0`.
- `hexamer_order_ok: true` for `c3_plus_dispersion_full`.
- `adaptive_c2` beats both `linear_c0` and `static_step` on `max_dF` and `nve_drift`.
- `rust_pbc_faster_than_python: true` (`~330×` speedup on `N=192`, `21.13 ms` at `N=10,125` / `5.5 Å`).
- `scale_n1000`: `n_atoms: 1029`, `finite: true`, `inv_r_max_rel_err < 0.001`.
- All 7 flags in `k16_honest_verdict` are `true` (script exits non-zero if any verdict fails).

## 6. Condensed-Phase Liquid Water Calibration Quick Check

```bash
python benchmarks/train_stage4_offline.py --quick
```

**Expected (`~0.85 s`, exit code `0`):**
- `final_loss < initial_loss` (`0.8559 -> 0.8127`), `npt_dh_vap_kcal ~ 10.526` (exp `10.52`), `hexamer_order_ok: true`, `zero_posthoc_offset: true`.

## 7. CLI, Built-In Industry Control Tracks & JSON-RPC 2.0 Bridge

```bash
qmb-md --help
qmb-md bench --quick --holographic-sampl
python -c "import json, shutil, subprocess; p = subprocess.run([shutil.which('qmb-md'), 'rpc'], input=json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'capabilities', 'params': {}}) + '\n', text=True, capture_output=True, check=True); r = json.loads(p.stdout.strip()); print(r); assert r['result']['rust_core_active'] is True and r['result']['fp64'] is True and r['result']['zero_posthoc_offset'] is True"
```

**Expected:**
- `qmb-md --help` lists `tui`, `energy`, `md`, `bind`, `bench`, `convert`, `rpc`, `verify-formal`.
- `qmb-md bench --quick --holographic-sampl` exits `0` in `~1.0 s` with valid JSON (`sampl.rmse_kcal = 36.292`, `sampl.mae_kcal = 30.103`, `sampl.cation_beats_neutral = true`, `bindingdb.zn_coordination_strong = true`, `casp.native_rank = 1`, `casp.energy_gap_kcal = 48.328`, `zero_posthoc_offset = true`).
- `qmb-md bench --quick --pbc-sampl` exits `0` in `~6.0 s` with valid JSON (`sampl.rmse_kcal = 60.537`, `sampl.mae_kcal = 49.452`, `CH3OH = -4.049 kcal/mol`, `cation_beats_neutral = true`, `zero_posthoc_offset = true`).
- `qmb-md rpc` returns JSON-RPC 2.0 response with `"version": "0.1.0"`, `"rust_core_active": true`, `"fp64": true`, and `"zero_posthoc_offset": true`.

## 8. Formal Mathematical Verification (`v0.1.0`, `9/9 SymPy + 9/9 Z3`)

```bash
qmb-md verify-formal --json
```

**Expected (exit code `0`):**
- `sympy_proofs_passed == 9`, `sympy_total == 9` (exact symbolic proofs for `quintic_switch_c2`, `newton_third_law_zero_net_force`, `m13_o3_inversion_parity`, `binding_cycle_confinement_sign`, `nullspace_invariant_residual_duality`, `gaussian_gb_nsd_and_taylor_c2`, `angular_hbond_gate_c_inf`, `amoeba_cubic_thole_consistency`, and `sqe_bond_charge_conservation`).
- When `z3` is installed on `PATH` (macOS locally via Homebrew and `ubuntu-latest` in CI): `z3_available: true`, `z3_proofs_passed == 9`, `z3_total == 9` (`unsat` × 9).
- `all_theorems_proved: true`.

## 9. Official Blind External Benchmarks & Reliability-Weighted Calibration (`v0.1.0`)

```bash
python benchmarks/train_organic_reliability.py --fetch --out benchmarks/organic_cal_last_run.json
python benchmarks/s22_benchmark.py --psi4-file data/s22/S22.py --checkpoint checkpoints/organic_reliability_v1.pt --out benchmarks/s22_last_run.json --markdown
python benchmarks/s66_benchmark.py --psi4-file data/s66/S66.py --checkpoint checkpoints/organic_reliability_v1.pt --out benchmarks/s66_last_run.json --markdown
python benchmarks/freesolv_benchmark.py --fetch --mode gb_sasa --calibrate-gb --max-mols 120 --out benchmarks/freesolv_120_last_run.json --markdown
python benchmarks/freesolv_benchmark.py --fetch --mode gb_sasa --calibrate-gb --max-mols 642 --out benchmarks/freesolv_last_run.json --markdown
```

**Expected (`zero_posthoc_offset = true`, 0% blind leakage into `S22`/`S66`/`FreeSolv Test`):**
- **Zero-shot `S22` (`S22B`, 22 dimers):** `MAE = 1.043`, `RMSE = 1.490 kcal/mol`, `Dispersion(7) MAE = 0.252`, `Pearson r = 0.9865`, `Spearman rho = 0.9537`, `sign_matches = 22/22`.
- **Zero-shot `S66` (66 dimers):** `MAE = 0.736`, `RMSE = 1.134 kcal/mol`, `Dispersion(23) MAE = 0.316`, `Pearson r = 0.9683`, `Spearman rho = 0.9374`, `sign_matches = 66/66`.
- **Reliability-weighted 18-DOF `TriPlusPiThole` organic calibration (`A24[16]+BBI[100]+HSG[21]`, 137 dimers, `water_anchor_drift_kcal = 0.0`):**
  - **Blind `S22` (`--checkpoint`):** **`MAE = 0.644`**, `RMSE = 0.845 kcal/mol`, `Bias = +0.037`, **`Pearson r = 0.9925`**, **`Spearman rho = 0.9706`**, `sign_matches = 22/22`, **`H-bonded(7) MAE = 0.554`**, **`Dispersion(7) MAE = 0.391`**, `Mixed(8) MAE = 0.942 kcal/mol`.
  - **Blind `S66` (`--checkpoint`):** **`MAE = 0.617`**, `RMSE = 0.812 kcal/mol`, `Bias = +0.069`, **`Pearson r = 0.9860`**, **`Spearman rho = 0.9506`**, `sign_matches = 66/66`, **`H-bonded(23) MAE = 0.847`**, **`Dispersion(23) MAE = 0.320`**, **`Mixed(20) MAE = 0.693 kcal/mol`**.
- **`FreeSolv` 50/50 Blind Split (`mode="gb_sasa"`, 8-param NSD `Gaussian-GB` + Multi-Directional 3D COSMO + RMS-standardized IRLS):**
  - **`N = 120` subset (Train `67` / Blind Test `53`):** **`MAE = 1.233`**, `RMSE = 1.861`, `Bias = +0.284 kcal/mol`, **`Pearson r = 0.9410`**, **`Spearman rho = 0.9393`**, `c_gb = 0.1604`, `shuffled_spearman_rho = +0.0058`.
  - **Full `N = 642` (Train `343` / Blind Test `299`):** **`MAE = 1.016`**, **`RMSE = 1.422`**, `Bias = +0.182 kcal/mol`, **`Pearson r = 0.9325`**, **`Spearman rho = 0.9397`**, `c_gb = 0.1749`, `shuffled_spearman_rho = +0.0325`.

## 10. Cross-OS Verification Matrix

The exact checks above run automatically on every push and pull request via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across:
- `ubuntu-latest` (Linux x86_64, with `z3` installed)
- `macos-15` (macOS Sequoia Apple Silicon ARM64)
- `windows-latest` (Windows x86_64)
