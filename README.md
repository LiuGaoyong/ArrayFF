#  ArrayFF

![Conda Version](https://img.shields.io/conda/vn/conda-forge/arrayff.svg)
![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/arrayff.svg)
![Pypi version](https://img.shields.io/pypi/v/arrayff)
![PyPI Downloads](https://static.pepy.tech/badge/arrayff)

The Force Field Library Based on Multiple Array Backends like NumPy, PyTorch
and JAX.

ArrayFF is designed as a pure-Python drop-in alternative to the LAMMPS
potential engine—reading standard LAMMPS potential files directly—while
providing end-to-end differentiable **potential training** (`TorchModel` and
`arrayff train`) and **additive potential composition** (`CompositePotential`,
e.g. `"lj+qeq"`, `"eam+qeq"`, `"uf3+qeq+lj"`).

Kernels are written once against a small dispatch layer, so the backend is
chosen by the arrays you pass in: NumPy (and autograd) run on a built-in
dispatcher, PyTorch and JAX go through
[`autoray`](https://github.com/jcmgray/autoray). Structural I/O uses
`ase.Atoms` throughout.

The only required array backend is NumPy. Automatic differentiation of NumPy
arrays uses [`autograd`](https://github.com/HIPS/autograd); autograd, autoray,
PyTorch and JAX are optional extras.

## Install

```bash
uv pip install -e .
uv pip install -e ".[autograd]"  # NumPy autodiff (method="autodiff")
uv pip install -e ".[torch]"     # PyTorch backend + nn wrappers (with autoray)
uv pip install -e ".[jax]"       # JAX backend (with autoray)
uv pip install -e ".[sklearn]"   # scikit-learn neighbour builder
uv pip install -e ".[builders]"  # sklearn / vesin / matscipy / pymatgen neighbours
uv pip install -e ".[uf3]"       # NumPy autodiff for UF3
uv pip install -e ".[reaxff]"    # NumPy autodiff for ReaxFF (optional)
uv pip install -e ".[nequip]"    # Optional external NequIP adapter
uv pip install -e ".[yaml]"      # YAML config support for `arrayff train`
```

The hard dependencies are NumPy, SciPy (>= 1.6) and ASE. Without autograd
every NumPy feature works except `method="autodiff"`. Torch/JAX arrays and
`jit=True`
on those backends need autoray (pulled in by the `torch`/`jax` extras). A
missing optional dependency raises `MissingBackendError` with the install
command.

## Quick start

```python
from ase.build import bulk
from arrayff import ArrayFFCalculator, build_potential

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

calc = build_potential("emt")  # backend="auto" (JAX+JIT > Torch+JIT > NumPy)
energy, forces = calc.energy_and_forces(atoms)
energies = calc.energies(atoms)  # per atom; they sum to `energy`

atoms.calc = ArrayFFCalculator("emt")  # same model, ASE calculator
energy = atoms.get_potential_energy()
per_atom = atoms.calc.get_property("energies", atoms)
```

`build_potential` and `ArrayFFCalculator` take a name or a sum of names
(`lj`, `lj93`, `morse`, `buck`, `zbl`, `emt`, `eam` / `eam_fs`, `adp`,
`sw`, `tersoff`, `vashishta`, `meam`, `kc`, `ilp`, `snap`, `uf2`, `uf3`,
`reaxff`, `coul`, `qeq`, `eem`, `pqeq`, `nequip`). Options
shared by every component (`backend`,
`dtype`, `device`, `jit`, `method`, `builder`, `skin`, `max_neighbors`) are
passed directly; options of one component go in a dict named after it:

```python
atoms.calc = ArrayFFCalculator(
    "lj+qeq",
    lj={"sigma": 3.405, "epsilon": 0.01032, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    backend="torch",
)
```

Several structures can be evaluated in one call.
`EMT().evaluate_batch([atoms_a, atoms_b], properties=("energy", "forces", "stress"))` returns `energy` with shape `(B,)`, `forces` with shape `(N, 3)`
and `stress` with shape `(B, 3, 3)`; only `energy` is returned by default.

Backends default to `backend="auto"`, which selects **JAX** (with 64-bit
floats and `jit=True`) when `jax` and `autoray` are installed, otherwise
**PyTorch** (with `jit=True`), otherwise **NumPy** (`jit=False`). Requesting
a PyTorch accelerator (`device="cuda"` or `"mps"`) routes `"auto"` to
`"torch"`. Explicit backends (`"numpy"`, `"torch"`, `"jax"`, `"autograd"`)
keep `jit=False` unless `jit=True` is passed:

```python
from arrayff.models import EMT

calc = EMT()                             # backend="auto" (compiled when possible)
calc = EMT(backend="numpy")              # eager NumPy, zero compile overhead
calc = EMT(backend="jax", jit=True)      # explicit JAX + jit
calc = EMT(backend="torch", dtype=torch.float32, device="cuda")
```

Each potential exposes analytic and autodiff forces/stress:

```python
from arrayff.models import LennardJones

calc = LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032)
calc.energy_and_forces(atoms)  # method="auto": analytic when the model has it
calc.energy_and_forces(atoms, method="autodiff")
calc.stress(atoms, method="analytic")
```

`LennardJones()` without arguments uses the OpenKIM universal shifted
parameters (118 elements, cutoff `4*sigma` per pair, Lorentz-Berthelot
mixing: arithmetic `r0`/cutoff and geometric `epsilon`). The neighbour
table only reaches the largest cutoff of the elements actually present.

`jit=True` compiles the array-level kernel with `autoray.autojit` (JAX and
PyTorch only; NumPy runs eagerly). See
[Backend and derivative support](#backend-and-derivative-support) and
[Performance](#performance).

### Neighbour tables

Tables default to `builder="auto"`, which uses `vesin` when installed (for
fully periodic 3D or non-periodic cells without `indices`) and falls back to
`scipy.spatial.KDTree` (`builder="scipy"`). `sklearn` (scikit-learn
`NearestNeighbors`, optional extra), `matscipy`, `pymatgen` and `ase_kdtree`
are alternatives. Tables are built with `cutoff + skin` and reused until an
atom has moved more than `skin / 2`, measured with the minimum-image
convention: wrapping atoms back into the cell does not trigger a rebuild, the
cached image shifts are corrected in place. The default `skin=0.5` Angstrom
suits MD, relaxations and Monte Carlo; `skin=0.0` rebuilds whenever the
positions change.

In an additive composite the short-ranged components share one table built
at the largest cutoff; each component sees the pairs inside its own cutoff.
Charge models and ReaxFF keep their own tables.

## Models

### Short-ranged potentials

- **Lennard-Jones, LJ 9-3, Morse, Buckingham, ZBL**: generic pairwise layer,
  optional energy shift and smooth switch (`Buckingham` supports per-element
  mixing or explicit per-pair `(A, rho, C)` tables; `ZBL` matches LAMMPS
  `pair_style zbl inner outer` with additive polynomial switching).
- **EMT**: matches `ase.calculators.emt` (including `asap_cutoff`).
- **EAM / EAM-FS**: `setfl` (`eam/alloy`) and Finnis-Sinclair (`eam/fs`) tables
  with the not-a-knot cubic spline of `ase.calculators.eam` (continuous forces).
- **ADP**: LAMMPS `.adp` Angular Dependent Potential adding dipole and
  quadrupole distortions on top of EAM using only pair tables.
- **Stillinger-Weber (`sw`)**: LAMMPS `.sw` two- and three-body potential
  (single- and multi-element, e.g. `Si.sw`, `GaN.sw`).
- **Tersoff (`tersoff`)**: LAMMPS `.tersoff`, `.tersoff.mod` and `.tersoff.zbl`
  bond-order potentials with closed-form forces and stress.
- **Vashishta (`vashishta`)**: LAMMPS `.vashishta` shifted-force two-body plus
  three-body potential (e.g. `SiC.vashishta`, `SiO.*.vashishta`).
- **MEAM (1NN and 2NN)**: LAMMPS `library.meam` / `library_2nn.meam` plus an
  optional `.meam` parameter file. Partial densities `rho^(0..3)`, `G(Gamma)`
  (`ibar` 0/1/3/4/-5), `augt1`, `ialloy` (0/1/2), `erose_form` (0/1/2) with
  `attrac`/`repuls`, 1NN and 2NN (`nn2=1`) reference-crystal pair potentials
  for `fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12` (pure elements and
  binary alloy pairs), and elliptical many-body screening (`Cmin`/`Cmax`).
  Forces and stress are closed form and agree with `method="autodiff"` to
  1e-14. On a 256-atom Cu cell energy+forces cost 1.4-1.5x the energy alone
  (2.3x with autodiff).
  ```python
  from arrayff.models import MEAM

  meam = MEAM("library.meam", "Cu.meam", elements=("Cu",))
  ```
- **Kolmogorov-Crespi (`kc`) and ILP (`ilp`)**: LAMMPS `.KC` / `.KC-full`
  (`kolmogorov/crespi/full` and `kolmogorov/crespi/z`) and `.ILP`
  (`ilp/graphene/hbn`, `MoS2.ILP`, `TMD.ILP`) anisotropic 2D interlayer
  potentials with automatic layer detection, local layer normals and closed-form
  normal backpropagation.
- **SNAP / Quadratic SNAP (`snap`)**: LAMMPS `.snapcoeff` + `.snapparam`
  4D hyperspherical bispectrum potentials supporting linear SNAP, quadratic
  SNAP (`quadraticflag=1`) and explicit multi-element chemistry
  (`chemflag=1`, `bnormflag=1`, `bzeroflag=1`, `wselfallflag=1`), with
  closed-form adjoint forces/stress and closed-form `ridge_fit`.
- **UF2 / UF3**: uniform-knot cubic B-splines, LAMMPS `.uf3` files and a
JSON form; two-body (`UF2`) or two- plus three-body (`UF3`) terms.
- **ReaxFF**: LAMMPS `ffield`; bond orders with corrections, bond,
lone-pair, over/under-coordination, valence-angle, penalty, coalition,
torsion, conjugation, hydrogen-bond, van der Waals and Coulomb terms.
Charges from the built-in QEq/EEM solve (`charges="qeq"` / `"eem"`,
`solver_method="auto" | "dense" | "cg"`: `"auto"` uses dense Cholesky for
small systems and switches to $O(N)$ matrix-free CG on non-compiled paths
above `cg_threshold`, default `64`) or from an external charge model
(`charges="none"`, e.g. `"reaxff+qeq"`).
Forces and stress are closed form (every term's derivative by the bond
orders, `Delta` and the geometry, carried back through the bond order
corrections as in LAMMPS), at fixed charges; they agree with
`method="autodiff"` to 1e-12 and with LAMMPS to 1e-9. On ethanol energy+
forces take 1.8 ms on NumPy (2.0x the energy alone; autodiff 7 ms).

All of them provide per-atom energies except ReaxFF. File-based potentials
(`EAM`, `ADP`, `SW`, `Tersoff`, `Vashishta`, `MEAM`, `KC`, `ILP`, `SNAP`,
`UF2`/`UF3`, `ReaxFF`) accept local paths or bundled parameter files shipped
under `arrayff.data` (`eam/`, `adp/`, `sw/`, `tersoff/`, `vashishta/`, `meam/`,
`interlayer/`, `snap/`, `reaxff/`, `uf3/`, resolved by exact filename or
unambiguous stem).

### External potentials

- **NequIP** (`NequIP`, `NequIPTorch`, optional extra `arrayff[nequip]`):
  wraps compiled `.nequip.pth` / TorchScript models for ASE inference and
  `NequIPGNNModel` for training inside `TorchModel` and `arrayff train`.
- **`ExternalASEPotential`**: wraps any external ASE `Calculator` so it can
  participate in `CompositePotential` sums and Monte Carlo.

### Charge models

```python
from arrayff.models.electrostatics import EEM, PQEq, QEq

qeq = QEq(chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0}, shielding=1.0)
charges = qeq.charges(atoms)  # sum == total charge

# additive composite: energy/forces/stress add, charges come from QEq
composite = LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032) + qeq
energy, forces = composite.energy_and_forces(atoms)
```

A charge model is assembled from a charge model (`QEqCharges`,
`EEMCharges`), a Coulomb kernel and a solver:

- **Coulomb (`coul`)**: fixed-charge electrostatics (per-element charge mapping
  or `atoms.get_initial_charges()`), supporting `direct`, `ewald`, `pme`,
  `wolf` and `dsf` (`coul/dsf`), composable with short-range potentials such as
  `"buck+coul"`.
- **QEq** (Rappe-Goddard, `chi q + 1/2 J q^2`) and **EEM** (Mortier,
`chi q + eta q^2`).
- Kernels: `"shielded"` (default, `1/sqrt(r^2 + lambda^2)`), `"gaussian"`
(`erf(r/lambda)/r`), `"point"`, `ReaxFFShieldedKernel` (with the ReaxFF
taper) and `PairGaussianKernel` (per-element Gaussian widths).
- Solvers: direct sums (`solver="direct"`) for clusters and tapered kernels;
  half-space Ewald sums (`solver="ewald"`, `ewald_accuracy`, `ewald_cutoff`)
  and Smooth Particle Mesh Ewald (`solver="pme"`, `PMESolver`, cubic cardinal
  B-spline spreading + 3D `rfftn`/`irfftn` with $O(N \log N)$ scaling,
  `pme_grid_spacing`) for fully periodic cells. `solver="auto"` picks
  `PMESolver` automatically when `len(atoms) >= pme_threshold` (default `512`)
  with an iterative charge solver (`"minres"` or `"cg"`), and `EwaldSolver`
  otherwise. With Gaussian kernels Ewald/PME is exact to target accuracy; the
  shielded kernel's `r^-3` remainder is truncated at `shielded_cutoff` (an
  `AccuracyWarning` is emitted), so prefer `kernel="gaussian"` for periodic
  systems. Mixed boundary conditions are not supported.
- Charge solve: `solver_method="dense"` (default) solves the bordered system
  (using Cholesky + Schur complement on SPD NumPy matrices, falling back to LU
  when indefinite); `"cg"` runs two matrix-free Jacobi-preconditioned
  conjugate-gradient solves warm-started from the previous geometry;
  `"minres"` runs a single matrix-free MINRES solve directly on the symmetric
  bordered KKT system (converging even when `H` is indefinite). Monte Carlo
  switches charge models to `"cg"`.
- `charge_response="frozen"` (Hellmann-Feynman, default) or `"relaxed"`
(differentiate through the charge solve); both give the same forces.

**PQEq** (Naserifar et al. 2017; Kwon et al. 2018) adds a Gaussian shell
of charge `-Z` bound to each core by `1/2 K_s |r_s - r_c|^2`. Charges and
shell displacements are minimised together (charge solve, then a damped
per-atom Newton step on the shells with a line search); forces use the
envelope theorem at that minimum, and periodic cells go through the same
Ewald solver as the core-shell energy. The stress is the closed-form virial
at the relaxed charges and shells (real-space and reciprocal Ewald parts,
own core-shell pair, spring). A uniform external `field` is supported for
clusters. The 2N-site pair table keeps a Verlet skin (`site_skin`, default
0.5 A), so one relaxation builds it once; pairs beyond the cutoff are
dropped, so the energy does not depend on the skin.

```python
pqeq = PQEq(chi={1: 4.5, 8: 8.5}, J={1: 12.0, 8: 10.0},
            radius={1: 0.35, 8: 0.30}, spring={1: 300.0, 8: 400.0},
            charge={1: 1.0, 8: 6.0})
result = pqeq.evaluate(atoms, properties=("energy", "forces", "charges",
                                          "shell_displacements"))
```

The built-in table `PQEQ_PARAMETERS` (H, C, N, O, Cu) is used when
parameters are omitted; its values have not been checked entry by entry
against the published tables, so pass explicit parameters for production
work.

PQEq runs on NumPy, PyTorch and JAX (`backend=`). The charge and shell
relaxation always runs in NumPy (L-BFGS on the shells, preconditioned by
the per-atom spring and self-curvature, charges solved exactly at each
step); the energy is then rebuilt on the backend
with the charges and shells held fixed, so `method="autodiff"` forces and
stress are exact (envelope theorem) and agree with the analytic ones to
1e-9 on clusters and periodic cells. One relaxation sets up the Ewald
lattice and the core-core block of the Coulomb matrix once and updates
only the shell columns at each line-search point; the set-up is kept
while the cell and the parameters are unchanged. On a 16-atom periodic
cell the relaxation takes about 17 ms and energy, forces and stress
together about 22-28 ms on NumPy (see Performance).

## Monte Carlo

`arrayff.mc` samplers are `ase.optimize.optimize.Dynamics` objects: one
`step()` is one move, and `run`, `irun`, `attach(fn, interval)`,
`trajectory=` and `logfile=` work as in `ase.md`. `run()` returns an
`MCRunResult` with the sampled energies, volumes, atom counts and acceptance
ratios.

```python
from arrayff.mc import NPT, NVE, NVT, ForceBiasMove, GrandCanonical, TimeStampedMove

mc = NVT(atoms, "emt", temperature=300.0, max_step=0.05, rng=0,
         trajectory="mc.traj")
result = mc.run(5000, n_equil=1000)
result.mean_energy, result.acceptance

NPT(atoms, "emt", 300.0, pressure=0.0)          # displacement + volume moves
NVE(atoms, "emt", demon_energy=0.1)             # Creutz demon
GrandCanonical(atoms, "emt", 300.0, chemical_potential=-3.0, elements=[29])

# force-bias MC (uniform acceptance or Metropolis) and time-stamped MC
NVT(atoms, "emt", 300.0, moves=[ForceBiasMove(0.05)])
tf = NVT(atoms, "emt", 300.0, moves=[TimeStampedMove(0.05)]).run(1000)
tf.time  # simulated time of each sample
```

- Moves: `DisplacementMove`, `SwapMove`, `VolumeMove`, `InsertDeleteMove`,
`ForceBiasMove` and `TimeStampedMove`; several moves are picked by
`weight`.
- `ForceBiasMove(delta, lambda_=0.5)` draws every Cartesian component from
`exp(gamma xi)` with `gamma = lambda beta F delta` (Neyts and Bogaerts
2013). Uniform acceptance satisfies detailed balance only for small
`delta`; `acceptance="metropolis"` adds the forward/reverse proposal ratio.
Each step costs one energy+forces evaluation; the forces of an accepted
trial are reused for the next proposal.
- `TimeStampedMove(delta)` (tfMC, Mees et al. 2012) scales the step by
`(m_min / m)^(1/4)` and accumulates the mean timestep
`delta / 3 * sqrt(pi m_min / (2 kT))`.
- For one-atom displacements and swaps on potentials with per-atom energies,
`LocalEnergy` recomputes only the atoms whose energy changes, on the cached
neighbour table. It falls back to a full evaluation when the neighbourhood
covers more than half of the system.
- Observers see the current state through `atoms.calc`: the energy always,
the forces only when they are known (force-bias moves).

## Training (optional)

`TorchModel` turns any spec into one `nn.Module`. Components with a
trainable torch module (`LJTorch`, `QEqTorch`, `UF3Torch`, `ReaxFFTorch`,
...) are trained; the others (and those listed in `frozen=`) run as plain
potentials on the torch backend.

```python
from arrayff import TorchModel

model = TorchModel(
    "lj+qeq",
    species=[8, 1],
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
)
out = model([atoms_a, atoms_b])  # energy (B,), forces (N, 3)
loss = ((out["energy"] - e_ref) ** 2).sum() + ((out["forces"] - f_ref) ** 2).sum()
loss.backward()

atoms.calc = model.to_calculator()  # trained parameters back into ASE
```

Forces are summed per component: components with closed-form forces add
them directly (they stay differentiable in the parameters, so force matching
trains them); components without them are differentiated with
respect to one positions leaf shared by the batch, together with one strain
leaf per structure when stress is requested, in a single backward pass.
All modules follow `module.to(device, dtype)`.

Notes on the trainable modules:

- `PQEqTorch` trains `chi`, `J`, `K_s` and the Gaussian `radius`. The
energy gradient with respect to them is exact (envelope theorem). With
`implicit=True` (default) the forces and stress are also differentiable
through the relaxed charges and shells: the sensitivity
`d(q, u)/d(theta)` is solved from the bordered Hessian system (total
charge fixed), which matches central differences that re-relax at every
step. `implicit_solver="auto"` (default) builds the dense `4N x 4N`
Hessian while `4N <= implicit_dense_max_size` (default 128, the measured
crossover on CPU float64) and above that solves with MINRES on
Hessian-vector products, one column per parameter (the projected Hessian
is indefinite, so CG does not apply); `"dense"` or `"minres"` forces one
of them. With `implicit=False` the force gradients with
respect to these parameters are zero (forces do not depend on them at
fixed `q`, `u`); `arrayff train` warns in that case when the force
weight is positive.
- `MEAMTorch(library, meam, elements, trainable=...)` trains, per element,
`alpha`, `beta` (4), `t1..t3`, `esub`, `asub`, `re` and `rozero`, and the
screening bounds `Cmin`/`Cmax`; `ibar`, `Z` and the reference lattice stay
fixed. The reference density is recomputed from the parameters. Energy
and force gradients with respect to them match finite differences.
`as_parameters()` returns the library elements and the parameter file.
- `ReaxFFTorch(ffield, species, trainable=...)` trains the entries of the
`ffield` file itself (sections `general`, `atom`, `bond`, `offdiag`,
`angle`, `torsion`, `hbond`); the expanded tables are rebuilt from them
in torch on every call, including the taper radii `swa`/`swb` and the
bond-order cutoff. Bond radii and the neighbour cutoff follow the current
parameters: the cached bond topology and neighbour table are rebuilt when
a radius moves past the reach they were built with (`skin`). Gradients
with respect to `swa`/`swb` include the charge response only with
`charge_response="relaxed"`. `as_parameters()` returns a
`ReaxFFParameters`.
- `EMTTorch(species, parameters=None)` trains the seven EMT parameters per
element (`E0`, `s0`, `V0`, `eta2`, `kappa`, `lambda`, `n0`; log
parametrised, `E0 < 0`); the cutoff stays at the initial table.
`as_parameters()` and `as_potential()` return the trained table and an
`EMT(parameters=...)`.
- `TorchModel(..., compile=True)` (or a dict of `torch.compile` options)
compiles the `analytic` and `total_energy` kernels with `torch.compile`
(`dynamic=True`). It falls back to eager with one `TorchCompileWarning`
when compilation fails. The first call of each kernel runs eagerly and
the second compiles it: 4 s for LJ, 20-50 s for MEAM and ReaxFF on CPU.
Each kernel then traces as one graph without graph breaks (checked for
LJ and EMT in `src/tests/test_compile.py`; measured also for EAM, MEAM
and ReaxFF). Measured on CPU (float64): forward
2.5-3.2x and a training step 2.2-2.8x faster than eager for LJ (108
atoms), ReaxFF (9 and 243 atoms) and MEAM (256 atoms); with those
compile times it pays off after roughly 1300 (MEAM) to 5000 (LJ) calls.
Changing the number of atoms does not recompile, except that ReaxFF
recompiles once when a structure first has hydrogen bonds. GPUs were
not measured.

`arrayff.io.export.export(model, path)` writes the parameters of a trained
module or `TorchModel`. `path` is a file, a directory (existing, ending in
`/` or without a suffix; one `<component><suffix>` file per trainable
component, `.ffield` for ReaxFF, `.library` for MEAM, `.uf3` for UF2/UF3,
`.json` otherwise) or a `{component: file}` dict. A single file needs
exactly one trainable component. It returns the written paths;
`export_targets(model, path)` checks the plan without writing. The format
follows the suffix:

| Suffix | Content |
| --- | --- |
| `.eam.alloy` / `.setfl` / `.eam.fs` | EAM alloy setfl or Finnis-Sinclair (`eam/fs`) table |
| `.adp` | Angular Dependent Potential table |
| `.sw` | Stillinger-Weber parameter file |
| `.tersoff` / `.tersoff.mod` / `.tersoff.zbl` | Tersoff parameter file |
| `.vashishta` | Vashishta parameter file |
| `.KC` / `.KC-full` / `.ILP` | Kolmogorov-Crespi / ILP interlayer parameter file |
| `.snapcoeff` / `.snap` | SNAP / Quadratic SNAP `.snapcoeff` + `.snapparam` pair |
| `.ffield` / `.reax` | ReaxFF force field |
| `.meam` / `.library` | MEAM library, plus `<stem>.params.meam` |
| `.uf3` | UF2/UF3 LAMMPS table |
| `.json` | UF2/UF3 coefficients, or per element LJ, Morse, LJ 9-3, QEq (`chi`, `J`), EEM (`chi`, `eta`), PQEq (`chi`, `J`, `K_s`, `radius`, `Z`) and EMT parameters (read back with `EMT(**read_emt_json(path))`) |

Every format is read back in the tests and reproduces the trained energy;
the exported MEAM files are also run through LAMMPS `pair_style meam`.

### Training CLI

`arrayff train` fits a `TorchModel` to reference structures read with
`ase.io.read` (energies, forces and stresses from `atoms.info`,
`atoms.arrays` or an attached single-point calculator, as ASE writes
extxyz). It needs the `torch` extra.

```bash
arrayff train config.toml --set train.epochs=200 --set train.lr=1e-3
arrayff train --spec lj --data train.extxyz --epochs 50
arrayff eval  run/best.pt --data test.extxyz
arrayff export run/best.pt --out trained.json
arrayff export run/best.pt --out lj=lj.json --out qeq=qeq.json
arrayff train --spec emt --data train.extxyz --export run/params/
```

```toml
[model]
spec = "reaxff"
species = [1, 8]
[model.reaxff]                  # options of the component
ffield = "ffield.reax.cho"
charges = "none"
trainable = ["atom", "bond"]

[data]
train = "train.extxyz"
valid = "valid.extxyz"          # or valid_fraction = 0.1
energy_key = "energy"
forces_key = "forces"

[loss]
energy = 1.0                    # on the energy per atom
forces = 10.0
stress = 0.0

[train]
optimizer = "adam"              # adam | lbfgs
lr = 3e-5
epochs = 100
batch_size = 8
patience = 20                   # early stop after this many epochs
seed = 0
device = "cpu"

[output]
dir = "run/"
export = "trained.ffield"       # written from best.pt, inside dir
# export = {reaxff = "a.ffield", qeq = "b.json"}   # several components
```

With two trainable components and a single export file, `arrayff train`
stops before the first epoch.

- Precedence: defaults, the config file (`.toml`, `.yaml`/`.yml` or
  `.json`), the CLI flags (`--spec`, `--data`, `--epochs`, `--lr`,
  `--init-from`, ...), then `--set section.key=value`, which takes TOML
  values (`--set model.species=[1,8]`). No config file is needed.
- Supports `adam`, `adamw` and `lbfgs` optimizers, EMA (`train.ema_decay`),
  LR schedulers (`plateau`, `cosine`, `step`), gradient clipping,
  `mse` / `mae` / `huber` losses with optional dynamic weight schedules,
  automatic per-species energy shifts (`data.energy_shift = "auto"`), and
  checkpoint fine-tuning (`--init-from` / `model.init_from`). Every epoch
  prints and appends to `log.csv` the MAE and RMSE of each quantity on the
  validation set (or, without one, on the training set).
- `best.pt` (lowest validation loss) and `last.pt` hold the config, the
`state_dict`, the optimizer state, the shuffle state and the
early-stopping counters; `--resume run/last.pt` continues, and a resumed
run reproduces the uninterrupted one (tested with several batches per
epoch).
- Neighbour tables (and the ReaxFF topology) of the training and
validation structures are built once and reused while their geometry is
unchanged (`TorchModel.cache_structures`).
- `eval` prints the metrics (`--json` also writes them); `export` writes a
checkpoint in any of the formats above.

Checked in `src/tests/test_cli.py` with LJ (Adam, resume, export),
Morse (L-BFGS, config file, eval, export) and, under `-m slow`, a ReaxFF
water fit exported to `ffield`.

UF2/UF3 coefficients can also be fitted in closed form:

```python
from arrayff.models.uf import UF3
from arrayff.models.uf.fit import ridge_fit, template

start = UF3(template(["Nb"], 0.001, 8.0, 24, r_cut_3b=4.0, n_intervals_3b=8))
model = ridge_fit(start, structures, energies, forces, stresses, alpha=1e-8)
```

### Silicon Training Benchmark (`tutorial/1-Training-Si`)

`arrayff train` accepts `.toml`, `.yaml`/`.yml` and `.json` configs, supports
EMA (`train.ema_decay`), LR schedulers (`plateau`, `cosine`, `step`),
MSE/MAE/Huber losses with dynamic schedules, gradient clipping, automatic
per-species reference energy shifts (`data.energy_shift = "auto"`), and
checkpoint fine-tuning (`--init-from` / `model.init_from`).

Test-set errors measured in
[`tutorial/1-Training-Si/Training_Si.ipynb`](tutorial/1-Training-Si/Training_Si.ipynb)
on the 64-atom Silicon AIMD trajectory (`sitraj.xyz`, 77 train / 16 valid / 17
test, `energy_shift = "auto"`, CPU) trained to convergence with the same
stopping criteria as `mir-group/nequip-tutorial` (`max_epochs=1000`,
`EarlyStopping(min_delta=1e-3, patience=20)`,
`ReduceLROnPlateau(factor=0.6, patience=5, min_lr=1e-6)`):

#### Accuracy (E MAE & F RMSE)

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
| `nequip_scratch` | From scratch (`nequip==0.19.2`, `layers=2, feat=16, l_max=1`, `scale=1.0`, CPU) | 77/16/17 | 142 | 0.00135 | 0.06623 |
| `nequip_finetune` | Fine-tune (`init_from`, `layers=2, feat=16, l_max=1`, CPU) | 77/16/17 | 21 | 0.00232 | 0.06616 |
| `nequip official` | Reference ([`NequIP_Tutorial.ipynb`](https://github.com/mir-group/nequip-tutorial/blob/main/NequIP_Tutorial.ipynb), deeper network, force-RMS `per_type_energy_scales`, GPU) | 88/11/11 | ≤1000 | 0.00110 | 0.04743 |

With identical stopping criteria (`min_delta=1e-3, patience=20, plateau factor=0.6`),
the remaining gap between `nequip_scratch` and `nequip official` reflects the
compact CPU network (`num_layers=2, num_features=16`), fewer training frames
(77 vs. 88), and fixed `per_type_energy_scales=1.0` (official NequIP scales
outputs by the training force RMS in addition to the energy shift).

For the full 64–1000 atom CPU inference speed comparison across all models
(including `NequIP-OAM-S/M/L/XL-0.1`), see
[Performance — Inference Speed on Si Supercells](#inference-speed-on-si-supercells-msstep-cpu).

## Status

| Model | Validated against | Notes |
|---|---|---|
| Lennard-Jones (OpenKIM universal shifted or explicit), LJ 9-3, Morse, Buckingham, ZBL | closed form, autodiff, LAMMPS `pair_style buck` / `zbl` | per-atom energies |
| EMT | `ase.calculators.emt` | per-atom energies |
| EAM / EAM-FS | `ase.calculators.eam`, LAMMPS `pair_style eam/fs` (`AlFe_mm.eam.fs`) | per-atom energies |
| ADP | LAMMPS `pair_style adp` (`AlCu.adp`), autodiff | per-atom energies, pair-only angular terms |
| Stillinger-Weber (`sw`) | LAMMPS `pair_style sw` (`Si.sw`, `GaN.sw`), autodiff, FD | per-atom energies |
| Tersoff (`tersoff`) | LAMMPS `tersoff` (`SiC.tersoff`), `tersoff/mod` (`Si.tersoff.mod`), `tersoff/zbl` (`SiC.tersoff.zbl`), autodiff | per-atom energies |
| Vashishta (`vashishta`) | LAMMPS `pair_style vashishta` (`SiC.vashishta`), autodiff | per-atom energies |
| MEAM (1NN & 2NN) | LAMMPS `pair_style meam` (1NN Cu/Ni/Si/Mg/SiC; 2NN Mo/Ni/Co/MoCo HEA) | `fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12`, `nn2=1`, `ialloy`, `erose_form` |
| Kolmogorov-Crespi (`kc`) / ILP (`ilp`) | LAMMPS `kolmogorov/crespi/full` (`CC.KC-full`), `ilp/graphene/hbn` (`BNCH.ILP`), autodiff | automatic layer detection, local normal backpropagation |
| SNAP / Quadratic SNAP (`snap`) | LAMMPS `pair_style snap` (`Cu`, `Si` quadratic, `InP` `chemflag=1`), autodiff | linear, quadratic, multi-element chemistry, `ridge_fit` |
| UF2 / UF3 | LAMMPS `pair_style uf3` (Nb, NbMo; orthorhombic and triclinic cells: energy, forces, stress) | ridge fitting, analytic clamped cubic B-splines |
| ReaxFF | LAMMPS `pair_style reaxff` + `fix qeq/reaxff`, term by term (C/H/O) | no per-atom energies |
| `Coulomb` (`coul`, fixed charges) | LAMMPS `coul/dsf` and `coul/long` (Ewald), finite differences | `direct`, `ewald`, `pme`, `wolf`, `dsf` |
| QEq / EEM | closed-form solve, finite differences, Madelung energy | dense (Cholesky/LU), matrix-free CG or MINRES; Ewald or Smooth PME (FFT) |
| PQEq | finite differences; Gaussian-QEq limit for `K_s -> inf`; induced dipole `alpha E` | built-in parameter table not checked against the papers |
| NequIP / External ASE (`NequIP`, `ExternalASEPotential`) | `nequip.integrations.ase.NequIPCalculator`, ASE calculators | optional `nequip` extra; trainable via `NequIPTorch` |
| Monte Carlo | equipartition, ideal-gas `<V>` and `<N>`, NVE energy conservation, LAMMPS `fix tfmc` (Cu EAM) | |
| Additive composites (`"lj+qeq"`, `"uf3+qeq+lj"`, `"reaxff+qeq"`, ...) | sum of components | |

## Backend and derivative support

Every built-in model runs on NumPy, PyTorch and JAX unless noted, and provides
energy, forces and (for fully periodic cells) stress. The default
`backend="auto"` selects **JAX** (with 64-bit floats and `jit=True`) >
**PyTorch** (`jit=True`) > **NumPy** (`jit=False`), routing CUDA/MPS devices
to PyTorch and keeping `jit=False` for models/modes that do not trace cleanly
(`PQEq`, iterative charge solvers). Each combination below was checked against
the NumPy result.

| Model | NumPy | PyTorch | JAX | Analytic forces/stress | Autodiff forces/stress | Trainable torch module |
|---|---|---|---|---|---|---|
| `LennardJones` (KIM or explicit sigma/epsilon) | yes | yes | yes | yes | yes | `LJTorch` |
| `LJ93` | yes | yes | yes | yes | yes | `LJ93Torch` |
| `Morse` | yes | yes | yes | yes | yes | `MorseTorch` |
| `Buckingham` | yes | yes | yes | yes | yes | `BuckinghamTorch` |
| `ZBL` | yes | yes | yes | yes | yes | `ZBLTorch` |
| `EMT` | yes | yes | yes | yes | yes | `EMTTorch` |
| `EAM` / `EAM-FS` | yes | yes | yes | yes | yes | `EAMTorch` |
| `ADP` | yes | yes | yes | yes | yes | `ADPTorch` |
| `StillingerWeber` (`sw`) | yes | yes | yes | yes | yes | `SWTorch` |
| `Tersoff` (`standard`/`mod`/`zbl`) | yes | yes | yes | yes | yes | `TersoffTorch` |
| `Vashishta` | yes | yes | yes | yes | yes | `VashishtaTorch` |
| `MEAM` (1NN & 2NN) | yes | yes | yes | yes | yes | `MEAMTorch` |
| `KolmogorovCrespi` (`kc`) / `ILP` | yes | yes | yes | yes | yes | `KCTorch` / `ILPTorch` |
| `SNAP` (linear / quadratic / chem) | yes | yes | yes | yes | yes | `SNAPTorch` |
| `Coulomb` (fixed charges) | yes | yes | yes | yes | yes | `CoulombTorch` |
| `QEq` / `EEM` (cluster / periodic) | yes | yes | yes | yes, envelope theorem | yes, frozen or relaxed charges | `QEqTorch` / `EEMTorch` |
| `PQEq` | yes | yes | yes | yes, envelope theorem | yes, fixed relaxed charges and shells | `PQEqTorch` |
| `UF2` / `UF3` | yes | yes | yes | yes | yes | `UF2Torch` / `UF3Torch` |
| `ReaxFF` | yes | yes | yes | yes, frozen or relaxed charges | yes | `ReaxFFTorch` |
| `NequIP` | - | yes | - | yes (model autograd) | yes | `NequIPTorch` |
| `CompositePotential` | yes | yes | yes | sum of components | sum of components | - |

- `method="auto"` (default) uses closed-form derivatives when the model
provides them, and automatic differentiation otherwise. `method="analytic"`
is the closed-form path and raises `ScopeError` when the model has none.
For QEq, the analytic forces and stress equal the relaxed-charge result to
solver accuracy, because the charge-response term vanishes at the minimum.
ReaxFF is different: its charges minimise the EEM energy with
`ke = 14.4` while the ReaxFF Coulomb and polarisation energies use
`332.06371 kcal/mol` and `23.02` (as in LAMMPS), so the response term
does not vanish (about 5e-3 eV/A on ethanol). `charge_response="frozen"`
(default) drops it, like LAMMPS `fix qeq/reaxff`;
`charge_response="relaxed"` adds it through one adjoint solve, and the
forces and stress then match finite differences of the energy.
- `method="autodiff"` uses autograd for NumPy (optional extra
`arrayff[autograd]`), `torch.func` for PyTorch and `jax.grad` for JAX.
Stress is the derivative with respect to a homogeneous strain; when
forces and stress are both requested one reverse pass over positions and
strain gives both (also under `jit`).
- `method="finite-difference"` is a diagnostic: forces stay analytic and only
the stress is obtained by central differences.
- `float32` and accelerators (`dtype=`, `device=`) are supported on PyTorch;
CPU and Apple MPS are tested.

`jit=True` compiles the following paths; everything else runs eagerly and
gives the same numbers:

| Backend | Analytic | Autodiff energy+forces | Autodiff stress |
|---|---|---|---|
| NumPy | eager (`jit` is ignored silently) | eager | eager |
| PyTorch | compiled (`torch.jit.trace`) | compiled energy kernel, then `torch.autograd` | compiled with forces (one pass), eager alone |
| JAX | compiled (`jax.jit`) | compiled `value_and_grad` | compiled with forces (one pass), eager alone |

For QEq, `jit` applies to the analytic path only.

Compiled kernels are keyed on the array shapes. For pair-type models
(`pads_pairs = True`: LJ, Morse, LJ 9-3, EAM, EMT, UF2/UF3 without
three-body terms) the pair table handed to a compiled kernel is padded to
a bucketed length with masked entries, so a Verlet rebuild usually reuses
the compiled kernel. `src/tests/test_jit_shapes.py` checks this for LJ
(32 atoms, 25 rattled steps on JAX); in 200 MD steps of 108-atom LJ and
EAM on JAX one compiled kernel was kept instead of one per rebuild. MEAM, ReaxFF and three-body UF3 still
recompile when the number of pairs or triplets changes.

## Performance

### Inference Speed on Si Supercells (`ms/step`, CPU)

Median CPU wall time (float64, Apple M-series CPU, `backend="auto"` →
JAX+JIT for classical and composite potentials, `torch` for NequIP and
compiled `NequIP-OAM-*-0.1.nequip.pth` models, `builder="auto"` with `vesin`,
1 warm-up step + `1e-3 Å` atomic jitter) on rattled 64-, 216-, 512- and
1000-atom diamond-Si supercells
(see [`tutorial/1-Training-Si/benchmark_speed.py`](tutorial/1-Training-Si/benchmark_speed.py)):

**Energy (`energy()`, ms/step):**

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) | 1000 atoms (ms) |
| --- | ---: | ---: | ---: | ---: |
| `lj` | 0.56 | 0.84 | 1.17 | 1.96 |
| `eam` | 0.48 | 0.65 | 0.82 | 1.00 |
| `uf2` | 0.39 | 0.59 | 0.94 | 1.19 |
| `uf3` | 2.16 | 4.22 | 7.29 | 11.59 |
| `uf3+qeq` | 3.57 | 7.71 | 28.72 | 123.38 |
| `uf3+qeq+lj` | 4.23 | 7.95 | 28.00 | 141.48 |
| `reaxff` | 1.42 | 2.31 | 6.51 | 16.47 |
| `nequip` (`layers=2, feat=16`) | 7.21 | 16.38 | 35.54 | 61.51 |
| `NequIP-OAM-S-0.1` | 6.50 | 15.54 | 37.38 | 63.90 |
| `NequIP-OAM-M-0.1` | 183.62 | 474.99 | 1190.57 | 2410.55 |
| `NequIP-OAM-L-0.1` | 825.42 | 2475.53 | 5918.11 | 11677.78 |
| `NequIP-OAM-XL-0.1` | 2478.77 | 6630.59 | 30132.10 | 234948.86 |

**Forces (`energy_and_forces()`, ms/step):**

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) | 1000 atoms (ms) |
| --- | ---: | ---: | ---: | ---: |
| `lj` | 0.51 | 0.93 | 1.44 | 2.46 |
| `eam` | 0.43 | 0.90 | 1.19 | 1.36 |
| `uf2` | 0.45 | 0.72 | 1.04 | 1.54 |
| `uf3` | 2.71 | 6.06 | 11.93 | 22.12 |
| `uf3+qeq` | 4.21 | 10.95 | 38.09 | 161.24 |
| `uf3+qeq+lj` | 5.17 | 10.92 | 36.81 | 164.54 |
| `reaxff` | 1.92 | 3.64 | 8.50 | 19.86 |
| `nequip` (`layers=2, feat=16`) | 6.55 | 16.17 | 35.18 | 54.90 |
| `NequIP-OAM-S-0.1` | 5.98 | 15.53 | 36.13 | 63.14 |
| `NequIP-OAM-M-0.1` | 139.96 | 478.67 | 1099.93 | 2307.72 |
| `NequIP-OAM-L-0.1` | 618.68 | 2063.74 | 6290.05 | 11727.13 |
| `NequIP-OAM-XL-0.1` | 1954.71 | 6567.62 | 28073.44 | 200116.05 |

### Additional System Timings

Reference micro-benchmarks on other chemical systems (float64, warm caches,
Apple M-series CPU; expect 10–30 % scatter under load):

| System | Path | Time |
|---|---|---|
| ReaxFF ethanol, 9 atoms, NumPy | energy + forces, analytic | 1.3 ms (1.8x energy) |
| ReaxFF ethanol, 243 atoms, NumPy | energy + forces, analytic | 17 ms (1.3x energy) |
| ReaxFF ethanol, 9 atoms, PyTorch | energy + forces, analytic | 2.9 ms |
| ReaxFF ethanol, 243 atoms, PyTorch | energy + forces, analytic | 20 ms |
| ReaxFF ethanol, 243 atoms, NumPy | energy + forces, `method="autodiff"` | 33 ms |
| ReaxFF ethanol, 9 atoms, PyTorch `jit=True` | energy + forces + stress, autodiff | 2.6 ms |
| MEAM Cu, 256 atoms, NumPy | energy + forces, analytic | 26 ms |
| MEAM Cu, 256 atoms, PyTorch | energy + forces, analytic | 16 ms |
| PQEq 16-atom periodic cell, NumPy | relaxation alone | 17 ms |
| PQEq 16-atom periodic cell, NumPy | energy + forces + stress | 22-28 ms |
| QEq NaCl, 1000 atoms, NumPy | Ewald (`dense` Cholesky) / PME (`minres`) | 144 ms / 166 ms |

Local Monte Carlo on a 2048-atom cell (one step, NumPy): MEAM 4.0 ms
(9.7 ms before the cluster changes), EAM 10.4 ms (13.4 ms), EMT 5.4 ms
(6.0 ms). Below about 500 atoms the moved cluster covers more than half
of the cell and a step evaluates the whole cell instead.

### Key Performance Optimizations

- **Automatic compiled backend (`backend="auto"`)**: defaults to JAX + `jit`
  (with 64-bit floats enabled) when available, falling back to PyTorch + `jit`
  or NumPy. Pair-type models pad edge lists to bucketed lengths so Verlet
  rebuilds reuse compiled kernels.
- **Fast neighbour construction (`builder="auto"`)**: uses `vesin` when
  installed (2.4–5.3x faster rebuilds than `scipy` on Si supercells) and
  falls back to `scipy.spatial.KDTree` otherwise.
- **UF3 three-body kernel**:
  - analytic 5-case monomial table for clamped uniform cubic B-splines
    (`n_intervals >= 4`), eliminating de Boor knot gathers and divisions;
  - active-triplet (`r < cutoff3`) and active-edge filtering on non-padded
    eager paths, plus edge-basis reuse when radial knots are shared;
  - pre-packed 1D `(R * s1 * s2 * s3, 16, 4)` cell table cached across calls
    on immutable `UF3` models, with fused batched matmuls so `(T, 16, 4)` is
    streamed once for energy and derivatives.
- **Pairwise, EAM & EMT kernels**:
  - pairwise forms fuse `energy_and_derivative` (halving Morse `exp()` calls
    and using repeated squaring for LJ 12-6 / 9-3), pre-mix parameters and
    cutoff shifts on `(S, S)` species grids, and cache per-element tables;
  - EAM shares radial spline segment lookups across `rphi`, `density_j`, and
    `density_slope_i`, short-circuits single-element density slopes, and
    caches `EAMTorch` tridiagonal Green's function kernels;
  - EMT short-circuits single-species pair/density exponentials and checks
    neighbour presence directly from `sigma1 > 0`.
- **Electrostatics (Ewald, Smooth PME & PQEq)**:
  - Ewald uses half-space conjugate symmetry (halving reciprocal vectors and
    memory), caches the reciprocal structure across energy and derivative
    passes, and factors reciprocal forces without `(N, K)` temporaries;
  - `solver_method="dense"` uses Cholesky + Schur complement on SPD NumPy
    and PyTorch matrices (falling back to LU when indefinite); `"cg"` and
    bordered `"minres"` are matrix-free;
  - `solver="pme"` (`PMESolver`, auto-selected for `N >= pme_threshold` with
    iterative solvers) computes the reciprocal sum in $O(N \log N)$ via cubic
    cardinal B-spline spreading, 3D `rfftn`/`irfftn`, and separable force
    contractions (no `(N, 4, 4, 4)` derivative temporaries);
  - PQEq fuses core forces and stress into one real-space + Ewald pass,
    evaluates `total_energy` matrix-free, and uses diagonal stiffness
    preconditioning in L-BFGS.
- **Backend & model-specific fast paths**:
  - `do` calls with plain NumPy arrays (including `einsum`/`stack`/
    `concatenate`) skip `autoray` and go to a cached NumPy function; Torch
    native reductions bind `torch.*` once; under `autograd`, integer-gather
    backward uses `bincount`;
  - `NeighborCache` checks raw Euclidean displacement before invoking
    `ase.geometry.find_mic`, skipping Minkowski reduction on >99% of MD steps;
  - ReaxFF on NumPy compacts active torsion rows before forward geometry,
    halves VdW `exp()` calls (`exp1 = exp2 * exp2`), supports `solver_method="auto"`
    ($O(N)$ matrix-free CG for larger systems and Cholesky factor reuse under
    `charge_response="relaxed"`), and uses overflow-safe adjoints;
  - MEAM compresses symmetric `tensor2` (9 → 6) and `tensor3` (27 → 10)
    scatter-gather channels, skips zero-weighted angular reference shells for
    fcc/bcc, and prunes screening triplets within the Verlet skin (256-atom
    Cu: 220k → 98k triplets);
  - PQEq reuses the 2N-site pair table and shell rows while the neighbour
    table is unchanged.

For molecular dynamics, the default `backend="auto"` (JAX + `jit`, or PyTorch
+ `jit` on GPU) gives the best throughput; pass `backend="numpy"` for short
one-off scripts where compilation latency outweighs execution time.

## Limitations

- **ReaxFF**: the triple-bond switch (an integer), masses, hydrogen-bond
types and which interactions exist stay as in the initial force field
during training. Each term computes its energy and its closed-form
derivative side by side; `test_analytic_terms_match_autodiff` catches a
change made to only one of them.
- **MEAM**: `ibar=3` and `ibar=-5` are checked against autodiff only, not
LAMMPS.
- **PQEq**: `relax(tol=1e-12)` is limited by float64; on some structures the
shell gradient stalls between 1e-12 and 5e-12. Some clusters in an
external field do not converge with the default parameters. The dense
versus MINRES threshold of the implicit sensitivity depends on the
hardware.
- **JAX without `jit`**: every operation is dispatched and compiled on its
  own, which made LJ, ReaxFF and MEAM 3-30x slower than NumPy in our
  measurements. Use `jit=True` with `backend="jax"`.
- **EMT**: the cutoff is set by the largest `s0` of the table, so a custom
table with fewer elements has a smaller cutoff than ASE's full table.
- `TorchModel(compile=True)`: the compile time (tens of seconds) only
pays off over long runs; frames that hit Dynamo's recompile limit would
fall back to eager silently, without `TorchCompileWarning`. GPUs were
not measured.

## Tests and benchmarks

```bash
pytest -q                 # everything
pytest -q -m "not slow"   # skip JAX compilation and LAMMPS runs
pytest -q -m slow
pytest -s src/tests-benchmark/bench_potentials.py
pytest -s src/tests-benchmark/bench_derivatives.py
```

The `slow` marker (set in `src/tests/conftest.py`) covers every `[jax]`
parametrisation and the tests that call `lmp_serial`. CI runs the fast set on
Python 3.12 and 3.13, the slow set separately, a minimal job with only the
hard dependencies, `ruff` and `pyright`.

Reference data:

- UF3 and ReaxFF compare against `reference.npz` files in
`src/tests/data/uf3/` and `src/tests/data/reaxff/`, produced by the
`generate_lammps.py` scripts next to them. Running the tests needs neither
LAMMPS nor the `uf3` package.
- The MEAM and tfMC tests call `lmp_serial` directly and skip when it, or the
LAMMPS potential files under `/opt/homebrew/share/lammps/potentials`, are
missing. `src/tests/data/meam/generate_lammps.py` can write a reference
archive.

## Layout

| Package | Contents |
|---|---|
| `arrayff.core` | dispatch, autodiff, jit, `System` (one structure or a batch), B-splines, switching functions |
| `arrayff.data` | bundled potential parameter files (`eam/`, `meam/`, `reaxff/`, `uf3/`) and automatic lookup (`resolve_potential`, `list_potentials`) |
| `arrayff.neighbors` | neighbour lists, triplets/quadruplets, Verlet cache |
| `arrayff.models` | potentials, charge models, external adapters (`NequIP`, `ExternalASEPotential`), registry, composites |
| `arrayff.engine` | derivative method, compilation, stress |
| `arrayff.io` | file formats (EAM setfl, MEAM library and parameter file, UF3 `.uf3`/JSON, ReaxFF `ffield`; readers and writers) and `export` |
| `arrayff.interfaces` | `ArrayFFCalculator` (ASE), `TorchModel` (PyTorch) |
| `arrayff.train` | training engine (`Trainer`, EMA, LR schedulers, MSE/MAE/Huber & dynamic loss schedules, fine-tuning via `init_from`) |
| `arrayff.cli` | the `arrayff train` / `eval` / `export` command line (TOML, YAML and JSON configs) |
| `arrayff.mc` | Monte Carlo samplers, moves, local energy updates |
| `arrayff.optimize` | ASE optimization, NEB and dimer helpers |

`arrayff.potentials`, `arrayff.electrostatics` and `arrayff.utils` still
import, and warn that they moved.
