# Integrations & Multi-Platform Usage Guide

QMB-MD exposes five clean integration surfaces with **zero new mandatory third-party dependencies** beyond `torch` and `numpy` (and optional Rust/PyO3 acceleration). All adapters execute strictly in `FP64` with `zero_posthoc_offset = true`.

---

## 1. ASE (`QMBMDCalculator`)

`QMBMDCalculator` soft-inherits `ase.calculators.calculator.Calculator` when `ase` is installed, and works identically on duck-typed `Atoms` objects when `ase` is absent. Repeated calls on unchanged `(positions, cell, pbc)` reuse cached `(energy, forces, stress)`.

```python
from ase.build import molecule
from ase.optimize import BFGS
from qmb_md import QMBMDCalculator

atoms = molecule("H2O")
atoms.calc = QMBMDCalculator(use_holographic_rf=False)

print("Energy (eV):", atoms.get_potential_energy())
print("Forces (eV/A):\n", atoms.get_forces())

# Periodic cells also expose the exact Voigt 6-vector virial stress (eV/A^3):
# stress_voigt = atoms.get_stress()

opt = BFGS(atoms, logfile=None)
opt.run(fmax=0.05)
```

---

## 2. OpenMM / OpenFE (`OpenMMForceAdapter`)

`OpenMMForceAdapter` is a standard `torch.nn.Module` accepting native OpenMM nanometer coordinates (`positions_nm`) and optional periodic box vectors (`box_vectors_nm`), returning `(energy_kj_mol, forces_kj_mol_nm)` with exact CODATA conversion (`1 eV = 96.48533212331002 kJ/mol`, `1 eV/Å = 964.8533212331002 kJ/(mol·nm)`).

```python
import torch
from qmb_md import OpenMMForceAdapter, load_structure
from qmb_md.energy_head import QMBMDPotential

state = load_structure("water_box.pdb")
pot = QMBMDPotential(use_polarization=True)
adapter = OpenMMForceAdapter(
    pot,
    state.species,
    charges=state.charges,
    total_charge=state.total_charge,
    pbc=state.pbc,
    mol_ids=state.mol_ids,
    bonds=state.bonds,
)

pos_nm = state.positions / 10.0
box_nm = state.cell / 10.0 if state.cell is not None else None
energy_kj_mol, forces_kj_mol_nm = adapter(pos_nm, box_nm)
print(f"E = {float(energy_kj_mol):.4f} kJ/mol, max|F| = {float(forces_kj_mol_nm.abs().max()):.4f} kJ/(mol*nm)")
```

---

## 3. PyMOL, ChimeraX, Mol\*, Ovito & VMD

QMB-MD natively reads `.pdb` (including triclinic `CRYST1` and blank-col-77 `HETATM` fallback), V2000 `.sdf` / `.mol` (explicit bonds + `M  CHG` formal charges), `.xyz`, and `.extxyz`, and writes standard `.pdb` and `.extxyz` trajectories:

```bash
# Run MD and write an Ovito / ASE / PyMOL-compatible multi-frame .extxyz trajectory
qmb-md md system.pdb --ensemble nve --steps 50 --dt 0.25 --out trajectory.extxyz

# Convert V2000 SDF ligand or EXTXYZ snapshot to standard PDB (with CRYST1 & cols 77-78)
qmb-md convert ligand.sdf ligand.pdb
qmb-md convert trajectory.extxyz snapshot.pdb
```

- **Ovito / ASE GUI:** Open `trajectory.extxyz` directly to inspect atomic positions, lattice vectors, energies, and per-atom force arrows (`Properties=species:S:1:pos:R:3:forces:R:3`).
- **PyMOL / ChimeraX / Mol\* / VMD:** Open `snapshot.pdb` or `ligand.pdb` directly.

---

## 4. Cross-Language `JSON-RPC 2.0` Bridge (`qmb-md rpc`)

`qmb-md rpc [--checkpoint model.pt]` serves newline-delimited JSON-RPC 2.0 over `stdin`/`stdout`, allowing TypeScript, Rust, C++, Go, or web backends to embed QMB-MD as a clean subprocess with zero Python FFI boilerplate.

### Supported Methods

| Method | Parameters | Result Fields |
| :--- | :--- | :--- |
| `"capabilities"` | `{}` | `version`, `methods`, `formats`, `fp64`, `rust_core_active`, `zero_posthoc_offset` |
| `"energy"` | `{"path": "..."}` or `{"positions": [[x,y,z],...], "species": [8,1,1], "cell"?: ..., "pbc"?: ..., "total_charge"?: 0.0, "use_holographic_rf"?: false}` | `n_atoms`, `energy_ev`, `energy_kcal`, `zero_posthoc_offset` |
| `"forces"` | Same as `"energy"` | Same as `"energy"` + `forces_ev_ang`, `max_force_ev_ang` |
| `"md"` | Same + `ensemble` (`"nve"`/`"npt"`), `steps`, `dt_fs`, `temperature_k`, `seed` | `ensemble`, `steps`, `mean_temp_k`, `mean_pressure_bar`, `final_energy_ev`, `zero_posthoc_offset` |

### Python Subprocess Client Example

```python
import json, subprocess

proc = subprocess.Popen(
    ["qmb-md", "rpc"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
assert proc.stdin is not None and proc.stdout is not None

req = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "forces",
    "params": {
        "positions": [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.9266, 0.0]],
        "species": [8, 1, 1],
    },
}
proc.stdin.write(json.dumps(req) + "\n")
proc.stdin.flush()
print(json.loads(proc.stdout.readline()))
proc.stdin.close()
proc.wait()
```

### Node.js / Shell Pipe Example

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"capabilities","params":{}}\n' | qmb-md rpc
```

---

## 5. Interactive QARZITE-Style TUI & Python SDK

### Interactive Console (`EN` / `UK`)

```bash
qmb-md tui --lang en   # English interactive menu
qmb-md tui --lang uk   # Ukrainian interactive menu
```

Every sub-prompt supports single-step back navigation (`b`), non-crashing error recovery on invalid paths/inputs, and live TTY progress bars (falling back to clean newline progress on CI pipes).

### High-Level Python SDK (`qmb_md.api`)

```python
from qmb_md import predict_binding_dg, predict_energy, run_md
from qmb_md.tui_console import render_progress

e_rep = predict_energy("water_dimer.xyz", use_holographic_rf=True)
md_rep = run_md(
    "water_dimer.xyz",
    ensemble="nve",
    steps=10,
    out_traj="out.extxyz",
    progress_cb=render_progress,
)
dg_rep = predict_binding_dg(
    "host.pdb",
    "guest.sdf",
    mode="holographic",   # "holographic" | "droplet" | "pbc"
    method="bar",         # "bar" | "hrex"
    progress_cb=render_progress,
)
```
