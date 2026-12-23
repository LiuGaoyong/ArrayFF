# Differentiable Training & Parameter Export

ArrayFF provides end-to-end differentiable potential training in PyTorch
(`TorchModel`, `arrayff.train`, and `arrayff train`), closed-form linear
fitting (`ridge_fit`) for `UF2`/`UF3` and `SNAP`, and unified export back to
native LAMMPS or JSON parameter files (`arrayff.io.export`).

## 1. Differentiable `TorchModel`

`TorchModel` turns any potential spec or additive composite into a single
`torch.nn.Module` (requires `arrayff[torch]`):

```python
import torch
from ase.build import molecule
from arrayff import TorchModel

frames = []
for seed in range(4):
    atoms = molecule("H2O")
    atoms.center(vacuum=6.0)
    atoms.rattle(stdev=0.03, seed=seed)
    frames.append(atoms)

e_ref = torch.zeros(len(frames), dtype=torch.float64)
f_ref = torch.zeros(sum(len(a) for a in frames), 3, dtype=torch.float64)

model = TorchModel(
    "lj+qeq",
    species=[8, 1],
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
)
out = model(frames)  # energy (B,), forces (N, 3)
loss = ((out["energy"] - e_ref) ** 2).mean() + ((out["forces"] - f_ref) ** 2).mean()
loss.backward()

# Convert trained weights back to a standalone immutable ASE calculator
calc = model.to_calculator()
```

- Components with a trainable `*Torch` module are optimized; components listed
  in `frozen=[...]` run as plain fixed potentials on the PyTorch backend.
- Forces are summed per component: components with closed-form forces add them
  directly (staying differentiable with respect to parameters for force
  matching), while any remaining components share one positions leaf and one
  per-structure strain leaf in a single reverse pass.
- All `*Torch` modules follow `module.to(device, dtype)`, expose standard
  `nn.Module.parameters()`, and provide `.as_potential()` / `.as_parameters()`.
- `TorchModel.cache_structures(...)` caches neighbor tables (and ReaxFF bond
  topology) across epochs while geometries remain fixed.

### Notes on Specialized Trainable Modules

- **`PQEqTorch`**: Trains `chi`, `J`, `K_s`, and Gaussian `radius`. Energy
  gradients are exact via the envelope theorem. With `implicit=True` (default),
  forces and stress are also differentiable through the relaxed charges and
  shells via the bordered Hessian sensitivity system (`implicit_solver="auto"`
  uses dense solve for $4N \le 128$ and matrix-free MINRES on Hessian–vector
  products above that; `implicit=False` sets force parameter gradients to zero).
- **`MEAMTorch`**: Trains per-element `alpha`, `beta` (4), `t1..t3`, `esub`,
  `asub`, `re`, `rozero`, and screening bounds `Cmin`/`Cmax` while keeping
  `ibar`, `Z`, and the reference crystal lattice fixed; reference densities are
  recomputed dynamically.
- **`ReaxFFTorch`**: Trains entries across `ffield` sections (`general`,
  `atom`, `bond`, `offdiag`, `angle`, `torsion`, `hbond`), rebuilding expanded
  tables and automatically refreshing neighbor/bond topology when trained radii
  exceed the cached skin. Even under default `charge_response="frozen"`,
  only geometry is detached during charge equilibration so gradients for charge
  parameters (`chi`, `eta`, `gamma`, `swa`, `swb`) flow accurately while forces
  remain Hellmann-Feynman / LAMMPS-matched; set `charge_response="relaxed"`
  only when exact total-energy finite-difference spatial forces are desired.
- **`QEqTorch` / `EEMTorch`**: Geometry-only detachment under default
  `charge_response="frozen"` preserves parameter gradients through equilibrium
  charges across both analytic and `forces_tensor()` (`method="autodiff"`)
  paths.
- **`EMTTorch`**: Trains all 7 per-element EMT parameters (`E0`, `s0`, `V0`,
  `eta2`, `kappa`, `lambda`, `n0`; log-parameterized with `E0 < 0`) while
  keeping the cutoff fixed at the initial table.
- **`DFTD3Torch`**: Trains damping parameters (`s6`, `s8`, `a1`, `a2` or
  `rs6`, `rs8`, `alp`) with analytic energy/force/stress gradients.
- **`NequIPTorch`**: Wraps `NequIPGNNModel` for training inside `TorchModel`
  and `arrayff train` (requires `arrayff[nequip]`).

### Accelerating Training with `TorchModel(..., compile=True)`

Passing `compile=True` (or a dict of `torch.compile` kwargs) compiles the
`analytic` and `total_energy` kernels with `torch.compile(dynamic=True)`,
falling back to eager with one `TorchCompileWarning` if compilation fails:

- First call runs eagerly; second call compiles (4 s for LJ, 20–50 s for
  MEAM/ReaxFF on CPU) with zero graph breaks.
- Measured CPU float64 speedups: **2.5–3.2×** forward and **2.2–2.8×** per
  training step for LJ (108 atoms), ReaxFF (9 and 243 atoms), and MEAM (256
  atoms), paying off after ~1,300 (MEAM) to ~5,000 (LJ) calls.

## 2. Closed-Form Linear Fitting (`ridge_fit`)

For linear-in-parameters potentials (`UF2`/`UF3` cubic B-splines and linear
`SNAP`), closed-form ridge regression fits energies, forces, and stresses
without PyTorch or iterative optimizers:

```python
from arrayff.models.uf import UF3
from arrayff.models.uf.fit import ridge_fit, template

start = UF3(template(["Nb"], 0.001, 8.0, 24, r_cut_3b=4.0, n_intervals_3b=8))
model = ridge_fit(start, structures, energies, forces, stresses, alpha=1e-8)
```

Linear `SNAP` exposes the analogous helper `arrayff.models.snap.fit.ridge_fit`.
`arrayff.models.uf.fit.ridge_fit` also accepts `UF2Torch`/`UF3Torch` modules
and skips stress rows automatically when all training structures are
non-periodic.

## 3. Parameter Export Formats {#parameter-export-formats}

`arrayff.io.export.export(model, path)` exports a trained module, `TorchModel`,
or plain `Potential` to a single file (when exactly one trainable component is
present), a directory (writing `<component><default_suffix>` per trainable
component), or a `{component: path}` mapping. `export_targets(model, path)`
validates the export plan without touching disk.

| Suffix | Content |
| --- | --- |
| `.eam.alloy` / `.setfl` / `.eam.fs` | EAM alloy `setfl` or Finnis-Sinclair (`eam/fs`) table |
| `.adp` | Angular Dependent Potential (`.adp`) table |
| `.sw` | Stillinger-Weber parameter file |
| `.tersoff` / `.tersoff.mod` / `.tersoff.modc` / `.tersoff.zbl` | Tersoff family parameter file |
| `.vashishta` | Vashishta parameter file |
| `.KC` / `.KC-full` / `.ILP` | Kolmogorov-Crespi / ILP interlayer parameter file |
| `.snapcoeff` / `.snap` | SNAP / Quadratic SNAP `.snapcoeff` + `.snapparam` pair |
| `.ffield` / `.reax` | ReaxFF force field |
| `.meam` / `.library` | MEAM library plus `<stem>.params.meam` |
| `.uf3` | UF2/UF3 LAMMPS table |
| `.json` | UF2/UF3 coefficients, or parameters of `LJ`, `LJ93`, `Morse`, `Buckingham`, `ZBL`, `EMT` (`EMT(**read_emt_json(path))`), `DFTD3`, `Coulomb`, `QEq`, `EEM`, and `PQEq` (`read_parameters_json(path)`) |

Every format is round-trip tested in the suite and reproduces trained energies;
exported MEAM files are additionally validated directly in LAMMPS.

## 4. Silicon Training Benchmark (`tutorial/1-Training-Si`)

Test-set accuracy measured in `tutorial/1-Training-Si/Training_Si.ipynb` on the
64-atom Silicon AIMD trajectory (`sitraj.xyz`, 77 train / 16 valid / 17 test,
`data.energy_shift = "auto"`, CPU) under the stopping criteria of
`mir-group/nequip-tutorial` (`max_epochs=1000`, `EarlyStopping(min_delta=1e-3,
patience=20)`, `ReduceLROnPlateau(factor=0.6, patience=5, min_lr=1e-6)`):

| Experiment | Mode & Key Settings | Split | Epochs | E MAE (eV/atom) | F RMSE (eV/Å) |
| --- | --- | --- | ---: | ---: | ---: |
| `lj_scratch` | From scratch (CPU, `energy_shift="auto"`) | 77/16/17 | 261 | 0.06087 | 0.49654 |
| `lj_finetune` | Fine-tune (`init_from`, CPU) | 77/16/17 | 40 | 0.06038 | 0.49619 |
| `eam_scratch` | From scratch (`nr=100, nrho=100`, CPU) | 77/16/17 | 133 | 0.00305 | 0.52551 |
| `eam_finetune` | Fine-tune (`Cu_zhou.eam.alloy`, CPU) | 77/16/17 | 32 | 2.54058 | 6.02782 |
| `uf2_scratch` | From scratch (`n_intervals=12`, CPU) | 77/16/17 | 111 | 0.01216 | 0.12853 |
| `uf3_scratch` | From scratch (`2B+3B`, CPU) | 77/16/17 | 66 | 0.00103 | 0.06264 |
| `uf3_finetune` | Fine-tune (`Nb.uf3`, CPU) | 77/16/17 | 360 | 0.00109 | 0.06689 |
| `uf3+qeq` | Composite (`uf3` + Gaussian Ewald `qeq`, CPU) | 77/16/17 | 66 | 0.00103 | 0.06264 |
| `uf3+qeq+lj` | Composite (`uf3` + Gaussian Ewald `qeq` + `lj`, CPU) | 77/16/17 | 74 | 0.00142 | 0.06524 |
| `reaxff_scratch` | From scratch (CPU) | 77/16/17 | 484 | 0.00322 | 0.13976 |
| `reaxff_finetune` | Fine-tune (`ffield.reax.cho`, CPU) | 77/16/17 | 463 | 0.05525 | 0.46240 |
| `nequip_scratch` | From scratch (`nequip==0.19.2`, `layers=2, feat=16, l_max=1`, CPU) | 77/16/17 | 142 | 0.00135 | 0.06623 |
| `nequip_finetune` | Fine-tune (`init_from`, `layers=2, feat=16, l_max=1`, CPU) | 77/16/17 | 21 | 0.00232 | 0.06616 |
| `nequip official` | Reference (`mir-group/nequip-tutorial`, deeper GPU net, force-RMS scale) | 88/11/11 | ≤1000 | 0.00110 | 0.04743 |

See [CLI Reference](../getting-started/cli.md) for `arrayff train` / `eval` /
`export` usage and [Performance & Scaling](performance.md) for 64–1,000 atom
inference timings of these trained models.
