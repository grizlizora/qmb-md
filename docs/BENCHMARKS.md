# Benchmarks & Honest External Evaluation

All results in this document were measured live on **`v0.1.0`** (CPU FP64, Apple Silicon, `seed = 2026`, `QMB_MD_THREADS=1`, **`zero_posthoc_offset = true`**). Every table can be reproduced verbatim using the commands in [VERIFY.md](../VERIFY.md).

---

## 1. Internal Verification & Ablation Ladder

Command: `python benchmarks/ablation_suite.py` (`total_wall_s = 0.895 s`).

### Progressive Physics Ablation (`Cl(3,0)` → Full $\mathcal{M}_{13}$ + Scale-Space + Implicit Pol + Dispersion)

| Configuration | Dimer $D_e$ (kcal/mol) | Dimer Err | Trimer $E_{3B}$ (kcal/mol) | Trimer 3B Err | Dimer $E_{\text{coop}}$ | Hexamer Order (`P<C<B<R`) | Force Time (18 atoms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `a_cl3_only` | `-2.684` | `2.296` | `+0.478` | `2.878` | `0.0` | `false` | `1.662 ms` |
| `b_plus_m13_quad_chir` | `-2.684` | `2.296` | `-4.945` | `2.545` | `0.0` | `true` | `1.730 ms` |
| `c1_plus_scalespace_lr` | `-5.872` | `0.892` | `-0.775` | `1.625` | `0.0` | `false` | `2.244 ms` |
| `c2_plus_implicit_pol` | `-4.336` | `0.644` | `-2.396` | `0.004` | `0.0` | `false` | `2.837 ms` |
| **`c3_plus_dispersion_full`** | **`-5.027`** | **`0.047`** | **`-2.439`** | **`0.039`** | **`0.0`** | **`true`** | **`2.955 ms`** |

*Full calibrated hexamer energies (`c3_plus_dispersion_full`):* `Prism = -46.18`, `Cage = -45.83`, `Book = -44.40`, `Ring = -43.78 kcal/mol` (`0.0` drift across calibration).

### Conservative Adaptive $C^2$ ML/MM Buffer Comparison

| Switching Scheme | Max Force Jump `max_dF` (eV/Å) | NVE Energy Drift (eV) | Drift Ratio vs $C^2$ |
| :--- | :---: | :---: | :---: |
| **`adaptive_c2` (quintic $C^2$)** | **`0.003811`** | **`1.20e-6`** | **`1×`** |
| `linear_c0` (linear ramp) | `0.439030` | `2.755e-4` | `230×` worse |
| `static_step` (hard cutoff) | `1.221886` | `3.273e-2` | `27,278×` worse |

### `v0.1.0` CPU Scaling: Flat Linked-Cell Rust CSR & Exact $O(N_{\text{QM}})$ Subgraph `AdaptiveMLMMBuffer`

| Benchmark | Measured (`v0.1.0`) | Notes / Speedup vs Legacy HashMap |
| :--- | :--- | :--- |
| Rust flat linked-cell 3D-PBC CSR (`N = 192`) | **`0.405 ms`** | vs `133.429 ms` Python (**`329.5×`** speedup; `0` duplicate edges on `2*sten+1==dims`) |
| Rust flat linked-cell 3D-PBC CSR (`N = 10,125`, `r_cut = 5.5 Å`) | **`21.13 ms`** | `725,542` directed edges (**`2.58×`** faster than legacy HashMap `54.6 ms`) |
| Rust flat linked-cell 3D-PBC CSR (`N = 10,125`, `r_cut = 8.0 Å`) | **`87.28 ms`** | `2,277,870` directed edges (**`2.84×`** faster than legacy HashMap `248 ms`) |
| $O(N_{\text{QM}})$ Subgraph `AdaptiveMLMMBuffer` (`N = 3,000`, `r_halo = 8.5 Å`) | **`109.4 ms`** | vs `221.7 ms` Full QM (**`2.03×`** speedup; full `mm.r_cut=8.0` LJ halo, FD `< 1e-7 eV/Å`) |
| Matrix-free $O(N \log N)$ evaluation (`N = 1,029`) | **`127.2 ms`** | `finite = true`, `inv_r_max_rel_err = 0.000899` |
| 3D-PBC 4D $w$-lifting continuity ($\|E(10^{-6}) - E(0)\|$) & water `rho_hb` | **`6.9e-14 eV`** | Exact per-atom water `rho_hb` parity (`< 1e-6 eV` on decoupled guest) |
| `AdQTBRThermostat` free-proton $T_{\text{eff}}$ (`300 K`, `seed=42`) | **`282.0 K`** (`1536` steps) / **`328.2 K`** (`3000` steps) | Stationary within `[260, 340] K` |

### Condensed-Phase Liquid Water (`train_stage4_offline.py --quick`, `1.033 s`)

| Observable | Measured (`v0.1.0`) | Reference |
| :--- | :---: | :--- |
| Calibration loss (5 steps) | `0.8559 -> 0.8127` | Monotonic decrease (`0.0` drift) |
| First $g_{\text{OO}}(r)$ peak position | `2.65 Å` (`g_OO = 5.206`) | Exp ~`2.78 Å` |
| Liquid density $\rho$ | `0.968 g/cm³` | Exp `0.997 g/cm³` |
| NPT $\Delta H_{\text{vap}}$ | **`10.526 kcal/mol`** | Exp `10.52 kcal/mol` |
| Hexamer isomer ordering | `true` | `Prism < Cage < Book < Ring` |

---

## 2. Built-In Industry Control Tracks (`SAMPL`, `BindingDB`, `CASP`)

> **Honest Scope Disclosure:** The built-in tracks in `qmb-md bench --quick` are **fast deterministic control suites** (`zero_posthoc_offset = true`) designed to verify physical trends, charge/solvation sensitivity, metal coordination, and native-vs-decoy discrimination in `< 6 s`.

### SAMPL-Style 18-Crown-6 Host–Guest Binding Track

Measured across three solvation boundaries with identical default weights (`zero_posthoc_offset = true`):

| Solvation Mode | CLI Flag | Wall Time | `NH4+` (exp `-1.7`) | `CH3NH3+` (exp `-1.5`) | `CH3OH` (exp `+0.2`) | RMSE (kcal/mol) | MAE (kcal/mol) | Rank Correct? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vacuum droplet | `--quick` | `1.161 s` | `-55.842` | `-47.231` | `-1.641` | `40.931` | `33.904` | `true` |
| Holographic 2D RF | `--quick --holographic-sampl` | `0.997 s` | `-49.859` | `-41.858` | `-1.593` | **`36.292`** (`-4.64`) | `30.103` | `true` |
| Explicit 3D-PBC | `--quick --pbc-sampl` | `6.006 s` | `-90.967` | `-56.340` | **`-4.049`** | **`60.537`** (`-9.3×` vs legacy `rho_hb`) | `49.452` | `true` |

### BindingDB-Style Multi-Element Coordination & Halogen Series

- **$\text{Zn}^{2+}$ Active-Site Selectivity:** `Zn²⁺–sulfonamide = -60.106 kcal/mol` vs `Zn²⁺–propane = -15.885 kcal/mol` (`zn_coordination_strong = true`).
- **Substituted Phenyl Interaction Series:** `C6H5F (-1.750) < C6H5Cl (-1.641) < C6H5SH (-0.429) < C6H6 (-0.114) kcal/mol`.

### CASP-Style Peptide Fold Discrimination (`Ac-(Gly)₅-NHMe`)

- **Native α-Helix Energy:** `70.818 kcal/mol`
- **Energy Gap vs Misfolded/Stretched/Clashed Decoys:** **`+48.328 kcal/mol`** (`native_rank = 1`, `zero_posthoc_offset = true`).

---

## 3. Official External `S22` (`S22B` CCSD(T)/CBS, 100% Blind `v0.1.0`)

Command: `python benchmarks/s22_benchmark.py --psi4-file data/s22/S22.py --checkpoint checkpoints/organic_reliability_v1.pt --out benchmarks/s22_last_run.json --markdown`

Evaluated **100% blind** (`zero_posthoc_offset = true`, `S22` weight = `0.0` in training, CPU FP64, vacuum boundary, `wall_s = 0.089 s`) on all **22 unmodified official dimers** from Psi4's `S22.py` (Jurečka et al., *PCCP* **8**, 1985, 2006; `S22B` CCSD(T)/CBS references from Marshall et al., *J. Chem. Phys.* **135**, 194102, 2011):

| # | Complex | Subset | N | QMB-MD `v0.1.0` (kcal/mol) | CCSD(T)/CBS `S22B` | Error |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | Ammonia Dimer | H-bonded | 8 | `-3.290` | `-3.133` | `-0.157` |
| 2 | Water Dimer | H-bonded | 6 | `-6.111` | `-4.989` | `-1.122` |
| 3 | Formic Acid Dimer | H-bonded | 10 | `-19.034` | `-18.753` | `-0.281` |
| 4 | Formamide Dimer | H-bonded | 12 | `-16.024` | `-16.062` | `+0.038` |
| 5 | Uracil Dimer HB | H-bonded | 24 | `-21.224` | `-20.641` | `-0.583` |
| 6 | 2-Pyridone-2-Aminopyridine Complex | H-bonded | 25 | `-16.327` | `-16.934` | `+0.607` |
| 7 | Adenine-Thymine Complex WC | H-bonded | 30 | `-17.423` | `-16.660` | `-0.763` |
| 8 | Methane Dimer | Dispersion | 10 | `-0.468` | `-0.527` | `+0.059` |
| 9 | Ethene Dimer | Dispersion | 12 | `-1.066` | `-1.472` | `+0.406` |
| 10 | Benzene-Methane Complex | Dispersion | 17 | `-1.335` | `-1.448` | `+0.113` |
| 11 | Benzene Dimer PD | Dispersion | 24 | `-2.940` | `-2.654` | `-0.286` |
| 12 | Pyrazine Dimer | Dispersion | 20 | `-5.458` | `-4.255` | `-1.203` |
| 13 | Uracil Dimer Stack | Mixed | 24 | `-9.081` | `-9.805` | `+0.724` |
| 14 | Indole-Benzene Complex Stack | Dispersion | 28 | `-4.130` | `-4.524` | `+0.394` |
| 15 | Adenine-Thymine Complex Stack | Mixed | 30 | `-12.864` | `-11.730` | `-1.134` |
| 16 | Ethene-Ethine Complex | Mixed | 10 | `-1.278` | `-1.496` | `+0.218` |
| 17 | Benzene-Water Complex | Mixed | 15 | `-2.974` | `-3.275` | `+0.301` |
| 18 | Benzene-Ammonia Complex | Mixed | 16 | `-1.439` | `-2.312` | `+0.873` |
| 19 | Benzene-HCN Complex | Mixed | 15 | `-3.666` | `-4.541` | `+0.875` |
| 20 | Benzene Dimer T-Shape | Dispersion | 24 | `-2.511` | `-2.717` | `+0.206` |
| 21 | Indole-Benzene Complex T-Shape | Mixed | 28 | `-3.144` | `-5.627` | `+2.483` |
| 22 | Phenol Dimer | Mixed | 26 | `-7.934` | `-7.097` | `-0.837` |

**Blind `v0.1.0` `S22` Summary (`zero_posthoc_offset = true`, `0.0` water drift):**
- **Overall (`N = 22`):** **`MAE = 0.644 kcal/mol`**, **`RMSE = 0.845 kcal/mol`**, `Bias = +0.037 kcal/mol`, **`Pearson r = 0.9925`**, **`Spearman rho = 0.9706`**, `sign_matches = 22/22`.
- **H-bonded (`7` dimers):** **`MAE = 0.554 kcal/mol`**, `RMSE = 0.668 kcal/mol`.
- **Dispersion (`7` dimers):** **`MAE = 0.391 kcal/mol`**, `RMSE = 0.532 kcal/mol`.
- **Mixed (`8` dimers):** **`MAE = 0.942 kcal/mol`**, `RMSE = 1.150 kcal/mol`.

---

## 4. Official External `S66` (Řezáč 2011 CCSD(T)/CBS, 66 Dimers, 100% Blind `v0.1.0`)

Command: `python benchmarks/s66_benchmark.py --psi4-file data/s66/S66.py --checkpoint checkpoints/organic_reliability_v1.pt --out benchmarks/s66_last_run.json --markdown`

Evaluated **100% blind** (`zero_posthoc_offset = true`, `S66` weight = `0.0`, CPU FP64, `wall_s = 0.373 s`) on all **66 unmodified official dimers** from Psi4's `S66.py` (Řezáč, Riley & Hobza, *J. Chem. Theory Comput.* **7**, 2427, 2011):

| Subset | Count | `v0.1.0` Zero-Shot MAE | **`v0.1.0` Blind Cal MAE** | **`v0.1.0` Blind Cal RMSE** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Overall (`S66`)** | **66** | `0.736` | **`0.617`** | **`0.812`** | `Bias = +0.069`, **`Pearson r = 0.9860`**, **`Spearman rho = 0.9506`**, `sign_matches = 66/66`, `canary = -0.0998` |
| `H-bonded` (`1–23`) | 23 | `1.122` | **`0.847`** | — | $\pi$-gated Thole + $C^\infty$ angular H-bonds + per-atom water `rho_hb` |
| `Dispersion` (`24–46`) | 23 | `0.316` | **`0.320`** | — | Water-orthogonal `c6_org_scale = 0.681` + `c_quad_pi` |
| `Mixed` (`47–66`) | 20 | `0.774` | **`0.693`** | — | Active $\pi$-quadrupole + heteroatom quantum charge penetration $E_{\text{pen}}$ |

### `S66` Leave-One-Out Term Ablation (`python benchmarks/ablation_suite.py`)

Measured on the checked-in `organic_reliability_v1.pt` checkpoint (`zero_posthoc_offset = true`, gas-phase `S66`; `Gaussian-GB` is not active on `S66`):

| Configuration | `MAE` (kcal/mol) | Δ vs Full | `RMSE` | `H-bonded` | `Dispersion` | `Mixed` | `Pearson r` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_v010`** | **`0.617`** | — | **`0.812`** | `0.847` | `0.320` | `0.693` | **`0.9860`** |
| `wo_pi_gated_thole` (linear `a=0.55`) | `1.432` | `+0.815` | `1.983` | `2.202` | `0.609` | `1.492` | `0.9533` |
| `wo_pi_sqe_scale` (`=1.0`) | `1.403` | `+0.786` | `2.452` | `2.496` | `0.616` | `1.052` | `0.9128` |
| `wo_c6_org_scale` (`=1.0`) | `0.972` | `+0.355` | `1.191` | `1.129` | `1.172` | `0.560` | `0.9820` |
| `wo_c_quad_pi` (`=0.0`) | `0.773` | `+0.156` | `1.012` | `0.783` | `0.364` | `1.233` | `0.9762` |
| `wo_het_pen` (off) | `0.773` | `+0.156` | `1.146` | `0.873` | `0.572` | `0.890` | `0.9749` |

---

## 5. `v0.1.0` `TriPlusPiThole` Calibration Progression (`A24[16]+BBI[100]+HSG[21]` → Blind `S22` / `S66`)

Command: `python benchmarks/train_organic_reliability.py --fetch --out benchmarks/organic_cal_last_run.json` (`wall_s = 44.473 s`)

Adding 4 water-orthogonal physical DOF (`c_quad_pi`, `c6_org_scale`, `c_het_pen_raw`, `b_het_pen_raw`, 18 DOF total) and tiered dataset-balanced reliability weighting (`A24[16]` CCSD(T)/CBS $w=2.00$, `BBI[100]` $w=0.16$, `HSG[21]` $w=0.60$; `137` dimers, `0.00%` overlap with `S22`/`S66`, **`water_anchor_drift_kcal = 0.0`**):

| Blind Benchmark (`w = 0.0`) | Metric | Baseline Cal | `v0.1.0` Zero-Shot | **`v0.1.0` Cal (`TriPlusPiThole`, 137 dimers)** |
| :--- | :--- | :---: | :---: | :---: |
| **`S22` (`S22B`, 22 dimers)** | `MAE` (kcal/mol) | `1.254` | `1.043` | **`0.644`** (`-48.6%`) |
| `S22` | `RMSE` (kcal/mol) | `1.740` | `1.490` | **`0.845`** (`-51.4%`) |
| `S22` | `Bias` (kcal/mol) | `+0.377` | `+0.747` | **`+0.037`** |
| `S22` | `Pearson r` / `Spearman rho` | `0.9630` / `0.9221` | `0.9865` / `0.9537` | **`0.9925`** / **`0.9706`** |
| `S22` | `H-bonded(7)` / `Disp(7)` / `Mixed(8)` MAE | `0.773` / `0.692` / `2.167` | `1.930` / `0.252` / `0.960` | **`0.554`** / **`0.391`** / **`0.942`** |
| **`S66` (66 dimers)** | `MAE` (kcal/mol) | `1.139` | `0.736` | **`0.617`** (`-45.8%`) |
| `S66` | `RMSE` (kcal/mol) | `1.433` | `1.134` | **`0.812`** (`-43.3%`) |
| `S66` | `Bias` (kcal/mol) | `-0.235` | `+0.381` | **`+0.069`** |
| `S66` | `Pearson r` / `Spearman rho` | `0.9408` / `0.8345` | `0.9683` / `0.9374` | **`0.9860`** / **`0.9506`** |
| `S66` | `H-bonded(23)` / `Disp(23)` / `Mixed(20)` MAE | `1.421` / `0.953` / `1.028` | `1.122` / `0.316` / `0.774` | **`0.847`** / **`0.320`** / **`0.693`** |

---

## 6. Official External `FreeSolv`: 8-Param Multi-Directional 3D COSMO (`N=120` & Full `N=642`)

Commands:
- `python benchmarks/freesolv_benchmark.py --fetch --mode gb_sasa --calibrate-gb --max-mols 120 --markdown`
- `python benchmarks/freesolv_benchmark.py --fetch --mode gb_sasa --calibrate-gb --max-mols 642 --markdown`

Evaluated on neutral organic molecules from MobleyLab `FreeSolv` (`zero_posthoc_offset = true`, deterministic SHA-256 **50% Train / 50% Blind Test**, `0%` overlap). `v0.1.0` upgrades solvation-SQE with valence/resonance hardness & $\chi$ shifts (amides, semipolar `P=O`/`S=O`, `C–X`, `sp2` `=N-`), replaces the isotropic probe with a directional `O–H`/`N–H` donor probe (chelation damping + aliphatic saturation) and dual-direction lone-pair acceptor shell (`s_probe` + `s_lp`), and fits 8 non-negative physical parameters via RMS-standardized IRLS Huber (`FD < 1e-7 eV/Å`, `max_eig(J_Gauss) <= 0`, $E(3) < 10^{-12}$ eV).

| Solvation Mode | Blind Test `N` | MAE (kcal/mol) | RMSE (kcal/mol) | Bias (kcal/mol) | Pearson $r$ | Spearman $\rho$ | `c_gb` | Shuffled Canary $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_sphere` (zero-shot baseline) | 50 | `3.971` | `5.181` | `+3.666` | `0.0464` | `0.2679` | — | `+0.1116` |
| `gb_sasa` 4-param Still (baseline) | 53 | `3.239` | `4.532` | `+1.904` | `0.5414` | `0.4805` | `0.21` | `-0.0240` |
| `gb_sasa` 6-param IRLS (baseline, `N=120`) | 53 | `2.262` | `3.263` | `+1.312` | `0.8509` | `0.7754` | `0.4624` | `-0.0531` |
| **`gb_sasa` 8-param 3D COSMO (`v0.1.0`, `N=120`)** | **53** | **`1.233`** | **`1.861`** | **`+0.284`** | **`0.9410`** | **`0.9393`** | **`0.1604`** | **`+0.0058`** |
| **`gb_sasa` 8-param 3D COSMO (`v0.1.0`, Full `N=642`)** | **299** | **`1.016`** | **`1.422`** | **`+0.182`** | **`0.9325`** | **`0.9397`** | **`0.1749`** | **`+0.0325`** |

- *Full `N=642` (Train `343` / Blind Test `299`, `wall_s = 1.057 s`) 8-param fit:* `gamma_cav=0.01302`, `c_disp=0.01517`, `c_pi=0.02515`, `c_don_oh=4.287`, `c_don_nh=7.897`, `c_acc_o=2.248`, `c_acc_n=4.295`, `c_gb=0.1749`.

---

## 7. Running Blind External Evaluations & Offline Calibration

```bash
# Single-point FP64 energy & forces on any external PDB / SDF / MOL / XYZ / EXTXYZ
qmb-md energy downloaded_complex.pdb --json
qmb-md energy downloaded_ligand.sdf --gb-sasa --json

# Host-guest binding free energy (holographic 2D RF or explicit 3D-PBC, BAR or 4D-HREX)
qmb-md bind host.pdb guest.sdf --mode pbc --method hrex --n-windows 8 --steps-per-win 20 --json

# Evaluate an external PDB alongside the built-in suite
python benchmarks/industry_suite_benchmark.py --quick --holographic-sampl --pdb-file external_target.pdb

# Reuse a verified FP64 checkpoint in CLI energy, MD, binding, benchmarks, or JSON-RPC
qmb-md energy ligand.sdf --checkpoint checkpoints/organic_reliability_v1.pt --json
qmb-md md water_box.pdb --ensemble npt --steps 100 --checkpoint checkpoints/organic_reliability_v1.pt --gb-sasa --out traj.extxyz
```
