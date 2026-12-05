# ArrayFF

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![Pypi version](https://img.shields.io/pypi/v/arrayff)](https://pypi.org/project/arrayff/)
[![PyPI Downloads](https://static.pepy.tech/badge/arrayff)](https://pepy.tech/projects/arrayff)

The Force Field Library Based on Multiple Array Backends like NumPy, PyTorch
and JAX.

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

calc = build_potential("emt")  # numpy backend; "auto" uses analytic forces
energy, forces = calc.energy_and_forces(atoms)
energies = calc.energies(atoms)  # per atom; they sum to `energy`

atoms.calc = ArrayFFCalculator("emt")  # same model, ASE calculator
energy = atoms.get_potential_energy()
per_atom = atoms.calc.get_property("energies", atoms)
```

`build_potential` and `ArrayFFCalculator` take a name or a sum of names
(`lj`, `lj93`, `morse`, `emt`, `eam`, `meam`, `uf2`, `uf3`, `reaxff`, `qeq`,
`eem`, `pqeq`). Options shared by every component (`backend`, `dtype`,
`device`, `jit`, `method`, `builder`, `skin`, `max_neighbors`) are passed
directly; options of one component go in a dict named after it:

```python
atoms.calc = ArrayFFCalculator(
    "lj+qeq",
    lj={"sigma": 3.405, "epsilon": 0.01032, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    backend="torch",
)
```

Several structures can be evaluated in one call.
`EMT().evaluate_batch([atoms_a, atoms_b], properties=("energy", "forces",
"stress"))` returns `energy` with shape `(B,)`, `forces` with shape `(N, 3)`
and `stress` with shape `(B, 3, 3)`; only `energy` is returned by default.

Backends are selected at construction:

```python
from arrayff.models import EMT

calc = EMT(backend="torch")  # or "jax"
calc = EMT(backend="jax", jit=True)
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
[Backend and derivative support](#backend-and-derivative-support).

### Neighbour tables

Tables are built with `scipy.spatial.KDTree` (`builder="scipy"`, default).
`sklearn` (scikit-learn `NearestNeighbors`, optional extra), `vesin`,
`matscipy`, `pymatgen` and `ase_kdtree` are alternatives. They are built
with `cutoff + skin` and reused until an atom has moved more than `skin / 2`,
measured with the minimum-image convention: wrapping atoms back into the cell
does not trigger a rebuild, the cached image shifts are corrected in place.
The default `skin=0.5` Angstrom suits MD, relaxations and Monte Carlo;
`skin=0.0` rebuilds whenever the positions change.

In an additive composite the short-ranged components share one table built
at the largest cutoff; each component sees the pairs inside its own cutoff.
Charge models and ReaxFF keep their own tables.

## Models

### Short-ranged potentials

- **Lennard-Jones, LJ 9-3, Morse**: generic pairwise layer, optional energy
  shift and smooth switch.
- **EMT**: matches `ase.calculators.emt` (including `asap_cutoff`).
- **EAM**: setfl tables with the not-a-knot cubic spline of
  `ase.calculators.eam` (continuous forces).
- **MEAM**: LAMMPS `library.meam` plus an optional `.meam` parameter file.
  Partial densities `rho^(0..3)`, `G(Gamma)` (`ibar` 0/1/3/4/-5), `augt1`,
  the pair potential of the fcc/bcc reference crystal and elliptical
  many-body screening (`Cmin`/`Cmax`). Forces and stress are closed form
  (chain rule through `rho_l`, the pair potential and the screening
  triplets) and agree with `method="autodiff"` to 1e-14. On a 256-atom Cu
  cell energy+forces cost 1.4-1.5x the energy alone (2.3x with autodiff).

  ```python
  from arrayff.models import MEAM

  meam = MEAM("library.meam", "Cu.meam", elements=("Cu",))
  ```

- **UF2 / UF3**: uniform-knot cubic B-splines, LAMMPS `.uf3` files and a
  JSON form; two-body (`UF2`) or two- plus three-body (`UF3`) terms.
- **ReaxFF**: LAMMPS `ffield`; bond orders with corrections, bond,
  lone-pair, over/under-coordination, valence-angle, penalty, coalition,
  torsion, conjugation, hydrogen-bond, van der Waals and Coulomb terms.
  Charges from the built-in QEq/EEM solve (`charges="qeq"` / `"eem"`) or
  from an external charge model (`charges="none"`, e.g. `"reaxff+qeq"`).
  Forces and stress are closed form (every term's derivative by the bond
  orders, `Delta` and the geometry, carried back through the bond order
  corrections as in LAMMPS), at fixed charges; they agree with
  `method="autodiff"` to 1e-12 and with LAMMPS to 1e-9. On ethanol energy+
  forces take 1.8 ms on NumPy (2.0x the energy alone; autodiff 7 ms).

All of them provide per-atom energies except ReaxFF.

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

- **QEq** (Rappe-Goddard, `chi q + 1/2 J q^2`) and **EEM** (Mortier,
  `chi q + eta q^2`).
- Kernels: `"shielded"` (default, `1/sqrt(r^2 + lambda^2)`), `"gaussian"`
  (`erf(r/lambda)/r`), `"point"`, `ReaxFFShieldedKernel` (with the ReaxFF
  taper) and `PairGaussianKernel` (per-element Gaussian widths).
- Solvers: direct sums for clusters and tapered kernels, Ewald sums for fully
  periodic cells (`ewald_accuracy`, `ewald_cutoff`). With Gaussian kernels
  the Ewald sum is exact to `ewald_accuracy`; the shielded kernel's `r^-3`
  remainder is truncated at `shielded_cutoff`, which is approximate (an
  `AccuracyWarning` is emitted), so prefer `kernel="gaussian"` for periodic
  systems. Mixed boundary conditions are not supported.
- Charge solve: `solver_method="dense"` (default) factorises the bordered
  system; `"cg"` runs two Jacobi-preconditioned conjugate-gradient solves
  warm-started from the previous geometry. Monte Carlo switches charge
  models to `"cg"`.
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
cell the relaxation takes about 21 ms and energy, forces and stress
together 26 ms on NumPy.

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
  when compilation fails. The first call compiles each kernel, which took
  about 30 s per kernel on CPU in the tests.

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

- Precedence: defaults, the TOML file, the flags (`--spec`, `--data`,
  `--epochs`, `--lr`, ...), then `--set section.key=value`, which takes
  TOML values (`--set model.species=[1,8]`). No config file is needed.
- The loss is the weighted mean squared error of the per-atom energy, the
  force components and the stress components. Every epoch prints and
  appends to `log.csv` the MAE and RMSE of each quantity on the validation
  set (or, without one, on the training set).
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

## Status

| Model | Validated against | Notes |
|---|---|---|
| Lennard-Jones (OpenKIM universal shifted or explicit), LJ 9-3, Morse | closed form, autodiff | per-atom energies |
| EMT | `ase.calculators.emt` | per-atom energies |
| EAM | `ase.calculators.eam` | per-atom energies |
| MEAM | LAMMPS `pair_style meam` (Cu, Ni; ideal, displaced and rattled cells up to 256 atoms: energy, forces, per-atom energies) | fcc/bcc reference structures only; the second-nearest-neighbour (`nn2`) formulation and other reference lattices are not implemented |
| UF2 / UF3 | LAMMPS `pair_style uf3` (Nb, NbMo; orthorhombic and triclinic cells: energy, forces, stress) | ridge fitting |
| ReaxFF | LAMMPS `pair_style reaxff` + `fix qeq/reaxff`, term by term (C/H/O) | no per-atom energies |
| QEq / EEM | closed-form solve, finite differences, Madelung energy | dense or CG solve |
| PQEq | finite differences; Gaussian-QEq limit for `K_s -> inf`; induced dipole `alpha E` | built-in parameter table not checked against the papers |
| Monte Carlo | equipartition, ideal-gas `<V>` and `<N>`, NVE energy conservation, LAMMPS `fix tfmc` (Cu EAM) | |
| Additive composites (`"lj+qeq"`, `"reaxff+qeq"`, ...) | sum of components | |

## Backend and derivative support

Every model runs on the three backends unless noted, and provides energy,
forces and (for fully periodic cells) stress. Each combination below was
checked against the NumPy result.

| Model | NumPy | PyTorch | JAX | Analytic forces/stress | Autodiff forces/stress | Trainable torch module |
|---|---|---|---|---|---|---|
| `LennardJones` (KIM or explicit sigma/epsilon) | yes | yes | yes | yes | yes | `LJTorch` |
| `LJ93` | yes | yes | yes | yes | yes | `LJ93Torch` |
| `Morse` | yes | yes | yes | yes | yes | `MorseTorch` |
| `EMT` | yes | yes | yes | yes | yes | `EMTTorch` |
| `EAM` | yes | yes | yes | yes | yes | `EAMTorch` |
| `MEAM` | yes | yes | yes | yes | yes | `MEAMTorch` |
| `QEq` / `EEM` (cluster / periodic) | yes | yes | yes | yes, envelope theorem | yes, frozen or relaxed charges | `QEqTorch` / `EEMTorch` |
| `PQEq` | yes | yes | yes | yes, envelope theorem | yes, fixed relaxed charges and shells | `PQEqTorch` |
| `UF2` / `UF3` | yes | yes | yes | yes | yes | `UF2Torch` / `UF3Torch` |
| `ReaxFF` | yes | yes | yes | yes, frozen or relaxed charges | yes | `ReaxFFTorch` |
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

## Performance

Timings measured once, not checked by the tests (float64, warm caches,
Apple M-series CPU, best of 7; the machine was loaded, so expect about
10 % scatter):

| System | Path | Time |
|---|---|---|
| ReaxFF ethanol, 9 atoms, NumPy | energy + forces, analytic | 1.5 ms (1.9x energy) |
| ReaxFF ethanol, 243 atoms, NumPy | energy + forces, analytic | 22 ms (1.6x energy) |
| ReaxFF ethanol, 9 atoms, PyTorch | energy + forces, analytic | 2.9 ms |
| ReaxFF ethanol, 243 atoms, PyTorch | energy + forces, analytic | 20 ms |
| ReaxFF ethanol, 243 atoms, NumPy | energy + forces, `method="autodiff"` | 33 ms |
| ReaxFF ethanol, 9 atoms, PyTorch `jit=True` | energy + forces + stress, autodiff | 2.7 ms |
| PQEq 16-atom periodic cell, NumPy | energy + forces + stress | 26 ms |

`do` calls with plain NumPy arrays skip autoray and go to a cached NumPy
function. Under autograd, the backward of an integer gather uses
`bincount` instead of `np.add.at` (registered once per process). For
molecular dynamics, prefer the PyTorch backend with `jit=True`.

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
- **EMT**: the cutoff is set by the largest `s0` of the table, so a custom
  table with fewer elements has a smaller cutoff than ASE's full table.
- **`TorchModel(compile=True)`**: compilation takes tens of seconds per
  kernel; its run-time speed-up has not been measured.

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
| `arrayff.neighbors` | neighbour lists, triplets/quadruplets, Verlet cache |
| `arrayff.models` | potentials, charge models, registry, composites |
| `arrayff.engine` | derivative method, compilation, stress |
| `arrayff.io` | file formats (EAM setfl, MEAM library and parameter file, UF3 `.uf3`/JSON, ReaxFF `ffield`; readers and writers) and `export` |
| `arrayff.interfaces` | `ArrayFFCalculator` (ASE), `TorchModel` (PyTorch) |
| `arrayff.cli` | the `arrayff train` / `eval` / `export` command line |
| `arrayff.mc` | Monte Carlo samplers, moves, local energy updates |
| `arrayff.optimize` | ASE optimization, NEB and dimer helpers |

`arrayff.potentials`, `arrayff.electrostatics` and `arrayff.utils` still
import, and warn that they moved.
