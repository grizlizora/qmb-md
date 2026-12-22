# Third-Party Notices & Scientific Attribution

QMB-MD is released under the [MIT License](LICENSE). It builds on open-source software libraries and established physical/mathematical methods credited below.

## Software Dependencies & Build Tooling

| Component | License | Role in QMB-MD |
| :--- | :--- | :--- |
| **PyTorch** (`torch`) | BSD-3-Clause | FP64 tensor execution, exact reverse-mode autograd forces/stress, FFTs |
| **NumPy** (`numpy`) | BSD-3-Clause | Interoperable FP64 arrays for I/O, ASE Calculator, and Rust FFI buffers |
| **PyO3** (`pyo3`) | Apache-2.0 / MIT | Zero-overhead Rust-to-Python (`abi3`) native extension bindings |
| **Maturin** (`maturin`) | Apache-2.0 / MIT | Cross-platform PEP 517 build backend for mixed Python/Rust wheels |
| **ASE** *(optional soft-import)* | LGPL-2.1+ | Optional base class for `QMBMDCalculator` when `ase` is installed |
| **OpenMM** *(optional external caller)* | MIT / LGPL | Supported via standalone `OpenMMForceAdapter` (`nm`, `kJ/mol`) |

## Foundational Scientific & Algorithmic Methods

- **Clifford Algebra & Physical Multivectors ($Cl(3,0) \oplus \mathrm{Sym}_0^2(\mathbb{R}^3)$):** Geometric algebra representations of grade-0..3 physical tensors and traceless symmetric quadrupoles.
- **Smooth Particle Mesh Ewald (SPME) & Jellium Background:** Essmann et al. (1995), *J. Chem. Phys.* 103, 8577; periodic charged-system background correction for $k = 0$.
- **Split-Charge Equilibration (SQE) & Thole Induced Dipoles:** Nistor et al. (2006); Thole (1981), *Chem. Phys.* 59, 341; Hellmann–Feynman / implicit differentiation at the variational fixed point.
- **Always Stable Predictor-Corrector (ASPC):** Kolafa (2004), *J. Comput. Chem.* 25, 335 — time-reversible warm-start PCG polarization extrapolation.
- **Stochastic Cell Rescaling (C-Rescale) Barostat:** Bernetti & Bussi (2020), *J. Chem. Phys.* 153, 114107 — symmetric BAOCAB NPT dynamics.
- **Adaptive Quantum Thermal Bath (`adQTB-r`):** Mangaud, Huppert, Plé, Depondt, Bonella & Finocchi (2019), *J. Chem. Theory Comput.* 15, 2863 — colored-noise nuclear quantum effects with FDT feedback.
- **4D Spatial Lifting, Bennett Acceptance Ratio (BAR) & Crooks Fluctuation Theorem:** Bennett (1976), *J. Comput. Phys.* 22, 245; Crooks (1999), *Phys. Rev. E* 60, 2721; Hamiltonian Replica Exchange (`4D-HREX`).
- **Kirkwood–Onsager Reaction Field:** Kirkwood (1934) & Onsager (1936) $l=0$ Born and $l=1$ Onsager dielectric boundary screening.
- **Axilrod–Teller–Muto (ATM) & Tang–Toennies Dispersion:** Axilrod & Teller (1943); Tang & Toennies (1984) $f_6$ damped $C_6$ dispersion.
- **Yeh–Hummer Finite-Size Diffusion Correction:** Yeh & Hummer (2004), *J. Phys. Chem. B* 108, 15873.
- **Adaptive Conformal Inference (ACI):** Gibbs & Candès (2021) online quantile update for uncertainty-gated QM/ML region expansion.
- **S22 Noncovalent Benchmark Database (`S22` / `S22B`):** Jurečka, Šponer, Černý & Hobza (2006), *Phys. Chem. Chem. Phys.* 8, 1985 (geometries & benchmark definition); Marshall, Burns & Sherrill (2011), *J. Chem. Phys.* 135, 194102 (`S22B` CCSD(T)/CBS reference energies). Fetched on demand from the official Psi4 database (`psi4/psi4/share/psi4/databases/S22.py`, LGPL-3.0) into gitignored `data/s22/S22.py` and never redistributed in this repository.
- **S66 Noncovalent Benchmark Database (`S66`):** Řezáč, Riley & Hobza (2011), *J. Chem. Theory Comput.* 7, 2427. Fetched on demand from the official Psi4 database (`psi4/psi4/share/psi4/databases/S66.py`, LGPL-3.0) into gitignored `data/s66/S66.py` and never redistributed in this repository.
- **FreeSolv Hydration Free-Energy Database:** Mobley & Guthrie (2014), *J. Comput.-Aided Mol. Des.* 28, 711 (`MobleyLab/FreeSolv`, MIT License). Fetched on demand into gitignored `data/freesolv/` and never redistributed in this repository.
- **Generalized Born (`OBC-II`) & Pairwise SASA (`HHS`):** Onufriev, Bashford & Case (2004), *Proteins* 55, 383 (OBC-II effective Born radii); Still et al. (1990), *J. Am. Chem. Soc.* 112, 6127 (Still GB kernel); Hasel, Hendrickson & Still (1988), *Tetrahedron Comput. Methodol.* 1, 103 (analytical pairwise-overlap SASA).
- **A24 Noncovalent Benchmark Database (`A24`):** Řezáč & Hobza (2013), *J. Chem. Theory Comput.* 9, 2151 (CCSDT(Q)/CBS reference energies). Fetched on demand from Psi4 (`A24.py`, LGPL-3.0) into gitignored `data/a24/` and never redistributed in this repository.
- **HSG HIV-II Protease Drug-Site Database (`HSG`):** Marshall, Burns & Sherrill (2011), *J. Chem. Phys.* 135, 194102. Fetched on demand from Psi4 (`HSG.py`, LGPL-3.0) into gitignored `data/hsg/` and never redistributed in this repository.
- **BBI Peptide Backbone–Backbone Interaction Database (`BBI`):** Burns, Faver, Zheng, Marshall, Smith, Vanommeslaeghe, MacKerell, Merz & Sherrill (2017), *J. Chem. Phys.* 147, 161727. Fetched on demand from Psi4 (`BBI.py`, LGPL-3.0) into gitignored `data/bbi/` and never redistributed in this repository.
