# QMB-MD

[![CI](https://img.shields.io/github/actions/workflow/status/grizlizora/qmb-md/ci.yml?branch=main&logo=github&label=CI)](https://github.com/grizlizora/qmb-md/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grizlizora/qmb-md/blob/main/examples/qmb_md_quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Rust PyO3](https://img.shields.io/badge/Rust-PyO3-DEA584?logo=rust&logoColor=black)](rust_core/Cargo.toml)
[![Formal Proofs](https://img.shields.io/badge/Formal%20Proofs-9%2F9%20SymPy%20%2B%20Z3-2EA44F)](formal/qmb_md_invariants.smt2)
[![Release](https://img.shields.io/badge/Release-v0.1.0-informational)](https://github.com/grizlizora/qmb-md/releases/tag/v0.1.0)

**TL;DR:** QMB-MD is a deterministic CPU **FP64** molecular dynamics, hydration, and drug-binding engine (`Python / PyTorch + Rust / PyO3`) that requires **no GPU pretraining** and uses **zero post-hoc energy offsets** (`zero_posthoc_offset = true`). It enforces strictly conservative forces ($F = -\nabla E < 10^{-7}\text{ eV/Å}$) across elements $Z = 1\text{–}118$ on macOS, Linux, and Windows, and ships `9/9` machine-checked `SymPy` + `Z3` formal proofs of its core physical invariants.

![QMB-MD Blind Benchmarks & NVE Drift](docs/assets/qmb-md-benchmarks.png)

## Documentation Index

- [VERIFY.md](VERIFY.md) — Step-by-step reproducible verification commands & expected gates.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full ablation ladder, `S66` leave-one-out breakdown, Rust scaling, `SAMPL`/`BindingDB`/`CASP` controls, and blind `S22`/`S66`/`FreeSolv (N=642)` tables.
- [docs/INTEGRATION.md](docs/INTEGRATION.md) — Guides for ASE, OpenMM, PyMOL/ChimeraX/Mol\*, JSON-RPC 2.0, TUI, and Python SDK.
- [docs/FAQ.md](docs/FAQ.md) — Technical FAQ, local run commands, honest comparisons, and CPU vs GPU boundaries.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Dependencies and scientific method attributions.
- [llms.txt](llms.txt) — Machine-readable summary and artifact index for AI crawlers and coding agents.
- [CITATION.cff](CITATION.cff) & [codemeta.json](codemeta.json) — CFF v1.2.0 citation metadata and Schema.org `SoftwareSourceCode` JSON-LD.

## Quickstart & Formal Verification

Requires **Python 3.10+** (`torch`, `numpy`) and optionally **Rust** + `maturin` for native PyO3 kernels (every Rust kernel has a bit-consistent FP64 pure-Python fallback).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install torch numpy sympy maturin pytest mypy ruff
maturin develop --release && pip install --no-deps --no-build-isolation -e .

# 1-command formal proof & physics smoke check
qmb-md verify-formal --json && qmb-md bench --quick --holographic-sampl
```

Pure-Python fallback (no Rust toolchain):

```bash
pip install torch numpy sympy
PYTHONPATH=src python -m qmb_md.cli verify-formal --json
```

High-level Python SDK:

```python
from qmb_md import predict_energy, run_md, predict_binding_dg

rep = predict_energy("water_dimer.xyz")
md = run_md("water_box.pdb", ensemble="npt", steps=20, out_traj="traj.extxyz")
dg = predict_binding_dg("host.pdb", "guest.sdf", mode="holographic", method="hrex")
```

Supports `.pdb`, `.sdf`/`.mol`, `.xyz`, `.extxyz`, interactive bilingual TUI (`qmb-md tui`), `QMBMDCalculator` (ASE), `OpenMMForceAdapter`, and `JSON-RPC 2.0` (`qmb-md rpc`). See [docs/INTEGRATION.md](docs/INTEGRATION.md) for complete examples.

## Core Architecture

```text
Coordinates (Z = 1..118, PBC / Vacuum)
   │
   ▼
13D Cl(3,0) Multivector 2B/3B/4B + ATM + E_pen (TriPlusPiThole)
   ├──► O(N log N) 3D SPME-FFT + SQE / π-Gated Thole Polarization (ASPC PCG)
   ├──► 8-Param NSD Gaussian-GB + 3D COSMO Solvation  |  O(N_QM) C² ML/MM (Rust)
   ▼
Conservative FP64 Forces (‖F - (-∇_FD E)‖_∞ < 1e-7 eV/Å)
   │
   ▼
BAOAB-rRESPA / BAOCAB NPT / adQTB-r / 4D-HREX + BAR  ──►  ASE / OpenMM / JSON-RPC
```

- **13D Physical Multivector Core (`TriPlusPiThole`):** $\mathcal{M}_{13} = Cl(3,0) \oplus \mathrm{Sym}_0^2(\mathbb{R}^3)$ with exact $8\times 8$ Cayley product, smooth $C^2$ $\pi$-quadrupole (`c_quad_pi`), grade-3 chirality, $O(N\bar{z})$ molecular-grouped 2B/3B/4B cooperativity (`0.0` dimer leakage), 3-body ATM repulsion, and heteroatom quantum charge penetration ($E_{\text{pen}}$).
- **Electrostatics, Solvation & Adaptive ML/MM:** 4D Scale-Space + 3D B-spline SPME-FFT, SQE + $\pi$-gated Thole polarization with Hellmann–Feynman implicit gradients + Kolafa ASPC PCG, 8-param NSD `Gaussian-GB` + 3D COSMO solvation, $O(N_{\text{QM}})$ $C^2$ subgraph ML/MM + Rust linked-cell `ClassicalBioMM`, and online governors (`QARZITE`, `MondrianHTACI`, $C^1$ `ImmuneRegimeGate`, `CoW` rollback).

## Verified Highlights (`v0.1.0`, CPU FP64, `zero_posthoc_offset = true`)

Full per-dimer tables, `S66` leave-one-out ablations, and scaling benchmarks are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Benchmark / Oracle | Measured (`v0.1.0`, CPU FP64) | Reference / Gate |
| :--- | :--- | :--- |
| **Blind `S22` (`S22B`, 22 dimers, `0.09 s`)** | **`MAE 0.644`**, `RMSE 0.845`, **`r = 0.9925`**, `HB 0.554`, `Disp 0.391`, `22/22` sign | 100% blind (`w=0.0`, 0% overlap) |
| **Blind `S66` (66 dimers, `0.28 s`)** | **`MAE 0.617`**, `RMSE 0.812`, **`r = 0.9860`**, `HB 0.847`, `Disp 0.320`, `66/66` sign | 100% blind (`w=0.0`, 0% overlap) |
| **Full Blind `FreeSolv` (`N = 642`, 50/50 split, `1.5 s`)** | **`MAE 1.016`**, `RMSE 1.422`, **`r = 0.9325`**, `rho = 0.9397`, `c_gb = 0.1749` | 299 unseen test mols, 0% overlap |
| **Water Anchors (`0.0` calibration drift)** | Dimer `De = -5.027` (`err 0.047`), 3B `-2.439` (`err 0.039`), `P<C<B<R`, `dH_vap = 10.526` | CCSD(T)/CBS & exp `10.52 kcal/mol` |
| **Forces, Invariance & CPU Scaling** | FD `< 1e-7 eV/Å`, $O(3)$ `< 1e-10`, Rust PBC `21.13 ms` (`N=10,125`), ML/MM `2.03×` (`N=3,000`) | `< 1e-7 eV/Å`, `< 1e-12` triclinic |
| **Formal Proofs & Static Gates** | **`9/9 SymPy` + `9/9 Z3`**, **`70/70 pytest`**, **`5/5 cargo`**, **`76/76 mypy --strict`**, `ruff 0` | `qmb-md verify-formal --json` |

## Honest Scope & Limitations

- **CPU FP64 & Calibration Scope:** Organic non-covalent accuracy comes from **18 water-orthogonal scalar parameters** (`TriPlusPiThole`, calibrated on 137 dimers `A24[16]+BBI[100]+HSG[21]` with `0.0` water drift) and **8 solvation parameters** (`Gaussian-GB` + 3D COSMO), not multi-million-structure GNN pretraining (`SPICE` / `OMol25`).
- **Built-in 18-Crown-6 Host–Guest Control (`--quick`):** Fast deterministic `< 6 s` physics trend checks (`zero_posthoc_offset = true`, exact rank order preserved), not converged multi-ns absolute binding FEP — raw unshifted RMSE is `36.292 kcal/mol` (`--holographic-sampl`) and `60.537 kcal/mol` (`--pbc-sampl`; `CH3OH = -4.049 kcal/mol`).
- **OpenMM / CUDA GPU Boundary:** PyTorch ops support `device="cuda"` in FP64, but flat linked-cell PBC (`cell_grid.rs`), `ClassicalBioMM` (`mm_kernel.rs`), and matrix-free PCG (`pol_pcg.rs`) are CPU Rust kernels. Multi-nanosecond MD on `50,000+` atom solvated proteins (`> 50 ns/day`) remains the domain of `OpenMM` / CUDA GPU engines until dedicated CUDA/Triton kernels are added.

## Design Inspirations & Mathematical Lineage

- **Clifford Geometric Algebra `Cl(3,0)` for Chirality & Quadrupoles:** Extending the 8D `Cl(3,0)` algebra with 5D traceless symmetric tensors ($\mathcal{M}_{13} = Cl(3,0) \oplus \mathrm{Sym}_0^2(\mathbb{R}^3)$) gives an exact $8\times 8$ Cayley product where grade-3 pseudoscalars encode 3D chirality parity and $\pi$-unsaturation quadrupoles transform equivariantly under $O(3)$ without spherical-harmonic Clebsch–Gordan trees.
- **AMOEBA/Thole Polarization & SQE Charge Equilibration:** Combines split-charge equilibration (SQE, which enforces exact bond-level charge conservation $1^\top B = 0$) with $\pi$-gated AMOEBA cubic Thole dipole damping (`a=0.39` on $\pi$/heteroatoms, linear `a=0.55` on water/$sp^3$), solved via Kolafa time-reversible ASPC warm-start PCG and Hellmann–Feynman implicit differentiation.
- **Axilrod–Teller–Muto (ATM) 3-Body Dispersion:** Explicit non-additive 3-body dispersion complements pairwise $C_6$ terms and molecular-grouped 2B/3B/4B cooperativity, preventing over-binding in dense aromatic stacks and liquid water hexamers while preserving `0.0` dimer leakage.
- **Quintic $C^2$ Adaptive ML/MM Switching:** Replaces discontinuous hard cutoffs and $C^0$ linear ramps with a quintic $C^2$ switching function (`quintic_switch_c2`, formally proved monotone with zero boundary first/second derivatives), cutting NVE energy drift by `27,278×` (`1.2e-6 eV` vs `3.273e-2 eV`) across adaptive `r_in..r_out` boundaries.

## License, Citation & Primary Literature

Released under the [MIT License](LICENSE). Cite via [CITATION.cff](CITATION.cff) (`codemeta.json` included).

- **Benchmarks & Calibration:** `S22`/`S22B` (Jurečka et al., *PCCP* 2006; Marshall et al., *JCP* 2011); `S66` (Řezáč et al., *JCTC* 2011); `A24`/`BBI`/`HSG` (Řezáč & Hobza 2013; Burns et al. 2014; Faver et al. 2011); `FreeSolv` (Mobley & Guthrie, *JCAMD* 2014).
- **Physics & Integrators:** SQE & Thole (Nistor et al. 2006; Ponder et al. 2010); SPME & Kolafa ASPC (Essmann et al. 1995; Kolafa 2004); `BAOAB` / Bussi C-rescale / `adQTB-r` / `BAR` (Leimkuhler & Matthews 2013; Bernetti & Bussi 2020; Mangaud et al. 2019; Bennett 1976).
