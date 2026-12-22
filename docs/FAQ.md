# Frequently Asked Questions (`docs/FAQ.md`)

### 1. What is QMB-MD and what problem does it solve?
QMB-MD (`v0.1.0`) is an open-source, deterministic **FP64** quantum many-body molecular dynamics and drug-binding engine built in **Python/PyTorch + Rust/PyO3**. It bridges the gap between classical fixed-charge force fields (which lack polarization and many-body cooperativity) and multi-million-parameter GPU machine-learning potentials by achieving sub-kcal/mol blind organic interaction accuracy (`S22 MAE = 0.644`, `S66 MAE = 0.617 kcal/mol`) and `FreeSolv` hydration accuracy (`MAE = 1.016 kcal/mol`, `r = 0.9325`) on a standard laptop CPU with only 26 physical parameters and zero post-hoc energy offsets.

### 2. How do I verify the claims locally on my own CPU in under 60 seconds?
Clone the repo, build the Rust extension, and run the deterministic test suite, formal proofs, and ablation gate:
```bash
maturin develop --release
pip install --no-deps --no-build-isolation -e .
pytest -q && qmb-md verify-formal --json && python benchmarks/ablation_suite.py
```
This runs `66/66` physics/integration tests, `9/9` symbolic `SymPy` + `Z3` formal proofs, and the water/buffer/Rust scaling ablation suite (`~25 s` total on a laptop CPU). See [VERIFY.md](../VERIFY.md) for the exact external `S22`, `S66`, and `FreeSolv` commands.

### 3. Are the `S22`, `S66`, and `FreeSolv` benchmarks genuinely blind with zero post-hoc offsets?
Yes. Every benchmark enforces `zero_posthoc_offset = true` (no fitted constant shift) and `0.00%` train/test overlap: `S22` (`22` dimers) and `S66` (`66` dimers) have weight `0.0` during organic calibration on `A24[16]+BBI[100]+HSG[21]` (`137` dimers, `0.0` drift on water anchors), and `FreeSolv` (`N = 642`) uses a deterministic SHA-256 50/50 split (`343` train / `299` blind test) with a label-shuffle canary (`rho = +0.0325`).

### 4. How does QMB-MD compare honestly to MACE-OFF, GFN2-xTB, OpenMM, and FEP+?
On blind `S22`/`S66`, QMB-MD (`MAE 0.644 / 0.617 kcal/mol`, `r = 0.9925 / 0.9860`, `0.09–0.28 s` on CPU) matches or beats classical force fields and semiempirical `GFN2-xTB` at `50–100×` higher CPU speed, while sitting `~0.15–0.20 kcal/mol` behind multi-million-parameter GPU MLIPs (`MACE-OFF`, `OMol25`) trained on millions of DFT structures. On full `FreeSolv` (`N = 299` blind test), QMB-MD (`MAE 1.016 kcal/mol`, `r = 0.9325`, `~4.5 ms/mol`) reaches the typical `0.9–1.2 kcal/mol` accuracy band of explicit GPU FEP at a fraction of the compute cost. However, `OpenMM` and `FEP+` remain far ahead for multi-nanosecond/microsecond explicit-solvent MD on `50,000+` atom proteins because QMB-MD does not yet ship custom CUDA/Triton kernels.

### 5. What does `qmb-md verify-formal` actually prove?
Unlike numerical unit tests that only sample finite points, `qmb-md verify-formal --json` executes `9/9` symbolic (`SymPy`) and `9/9` SMT (`Z3` `QF_NRA`, `unsat`) proofs valid for all real inputs: $C^2$ quintic switching continuity, Newton's 3rd law zero net force, $\mathcal{M}_{13}$ $O(3)$ inversion parity, binding-cycle confinement sign, nullspace invariant-residual entropy duality, 2-atom `Gaussian-GB` NSD + Taylor $C^2$ continuity, $C^\infty$ angular H-bond gate bounds, AMOEBA cubic Thole consistency, and bond-space SQE charge conservation.

### 6. Can I run QMB-MD on an NVIDIA GPU or Apple Silicon?
On macOS (Apple Silicon / Intel), Linux, and Windows, QMB-MD defaults to deterministic CPU `FP64` accelerated by flat 3D linked-cell Rust/PyO3 kernels (`21.13 ms` for `N = 10,125` atoms at `5.5 Å`). On machines with an NVIDIA CUDA GPU, PyTorch tensor ops support `device="cuda"` in `FP64`, while Apple MPS automatically falls back to CPU because MPS lacks `FP64`. Dedicated fused CUDA/Triton kernels for `50,000+` atom protein dynamics are planned future work.

### 7. What file formats and ecosystem tools are supported?
QMB-MD natively reads and writes `.pdb` (including `CRYST1` and formal charges), `.sdf`/`.mol` (V2000 `M  CHG`), `.xyz`, and `.extxyz` (`Lattice`, `pbc`, `Properties`). It integrates directly with **ASE** (`QMBMDCalculator`), **OpenMM** (`OpenMMForceAdapter`), **PyMOL / ChimeraX / Mol\***, an interactive bilingual TUI (`qmb-md tui`), a Python SDK, and a language-agnostic **JSON-RPC 2.0** bridge (`qmb-md rpc`). See [docs/INTEGRATION.md](INTEGRATION.md).
