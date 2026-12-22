#  ArrayFF

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![PyPI version](https://img.shields.io/pypi/v/arrayff)](https://pypi.org/project/arrayff/)
[![PyPI Downloads](https://static.pepy.tech/badge/arrayff)](https://pepy.tech/projects/arrayff)
[![Docs](https://img.shields.io/badge/docs-EN%20%7C%20%E4%B8%AD%E6%96%87-blue)](https://liugaoyong.github.io/ArrayFF/)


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
uv pip install -e ".[ray]"       # Optional Ray distributed backend
uv pip install -e ".[dask]"      # Optional Dask distributed backend
uv pip install -e ".[dask-mpi]"  # Optional Dask-MPI multi-node Slurm HPC backend
uv pip install -e ".[mpi]"       # Optional mpi4py native RDMA multi-node backend
uv pip install -e ".[docs]"      # Optional bilingual MkDocs documentation toolchain
```

The hard dependencies are NumPy, SciPy (>= 1.6), ASE, `joblib` (>= 1.3), and
`threadpoolctl` (>= 3.2) (`arrayff[parallel]` is kept as a backward-compatible
extra alias). Without autograd every NumPy feature works except
`method="autodiff"`.
Torch/JAX arrays and `jit=True` on those backends need autoray (pulled in by
the `torch`/`jax` extras). A missing optional dependency raises
`MissingBackendError` with the install command.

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
(`lj`, `lj93`, `morse`, `buck`, `zbl`, `emt`, `eam`, `adp`,
`sw`, `tersoff`, `vashishta`, `meam`, `kc`, `ilp`, `snap`, `uf2`, `uf3`,
`reaxff`, `dftd3`/`d3`, `coul`, `qeq`, `eem`, `pqeq`, `nequip`). Options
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

calc = EMT()  # backend="auto" (compiled when possible)
calc = EMT(backend="numpy")  # eager NumPy, zero compile overhead
calc = EMT(backend="jax", jit=True)  # explicit JAX + jit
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
fully periodic 3D, non-periodic, and mixed-PBC 2D/1D cells without `indices`,
using orthogonal vacuum padding for mixed PBC) and falls back to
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
- **Tersoff (`tersoff`)**: LAMMPS `.tersoff`, `.tersoff.mod`, `.tersoff.modc`
  and `.tersoff.zbl` bond-order potentials with closed-form forces and stress.
- **Vashishta (`vashishta`)**: LAMMPS `.vashishta` shifted-force two-body plus
  three-body potential (e.g. `SiC.vashishta`, `SiO.*.vashishta`).
- **MEAM (1NN and 2NN)**: LAMMPS `library.meam` / `library_2nn.meam` plus an
  optional `.meam` parameter file (or in-memory `MEAMElement` / `MEAMFile`
  mappings). Partial densities `rho^(0..3)`, `G(Gamma)` (`ibar` 0/1/3/4/-5),
  `augt1`, `ialloy` (0/1/2), `erose_form` (0/1/2) with `attrac`/`repuls`,
  `delta(i,j)`, `bkgd_dyn`, `emb_lin_neg`, 1NN and 2NN (`nn2=1`)
  reference-crystal pair potentials for
  `fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12` (pure elements and binary
  alloy pairs), and elliptical many-body screening (`Cmin`/`Cmax`). Supports
  batched evaluation (`evaluate_batch`). Forces and stress are closed form and
  agree with `method="autodiff"` to 1e-14. On a 256-atom Cu cell energy+forces
  take ~1.95 ms (`skin=0.0`, ~1.66x energy) or ~2.78 ms (default `skin=0.5`,
  which includes the FCC 3rd shell) on NumPy, and ~2.98 ms under JAX+JIT.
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
  closed-form SU(2) `compute_yi` adjoint forces/stress, `pads_pairs=True`
  bucketed JIT padding, and closed-form `ridge_fit`.
- **UF2 / UF3**: uniform-knot cubic B-splines, LAMMPS `.uf3` files and a
  JSON form; two-body (`UF2`) or two- plus three-body (`UF3`) terms.
- **ReaxFF**: LAMMPS `ffield`; bond orders with corrections, bond,
  lone-pair, over/under-coordination, valence-angle, penalty, coalition,
  torsion, conjugation, hydrogen-bond, van der Waals and Coulomb terms.
  Charges from the built-in QEq/EEM solve (`charges="qeq"` / `"eem"`,
  `solver_method="auto" | "dense" | "cg"`: `"auto"` uses dense Cholesky for
  small-to-medium systems and switches to $O(N)$ SciPy-CSR matrix-free CG on
  non-compiled paths at or above `cg_threshold`, default `1536`) or from an
  external charge model (`charges="none"`, e.g. `"reaxff+qeq"`).
  Forces and stress are closed form (every term's derivative by the bond
  orders, `Delta` and the geometry, carried back through the bond order
  corrections as in LAMMPS), at fixed charges; they agree with
  `method="autodiff"` to 1e-12 and with LAMMPS to 1e-9. On ethanol
  energy+forces take ~0.85 ms on NumPy (~1.76x the energy alone).
- **DFT-D3 (`dftd3` / `d3`)**: Grimme D3 dispersion correction supporting
  Becke-Johnson (`damping="bj"`) and zero (`damping="zero"`) damping,
  coordination-number-dependent $C_6$ interpolation, optional Axilrod-Teller-Muto
  three-body term (`three_body=True`), built-in functional parameter presets
  (`pbe`, `b3lyp`, `rpbe`, `revpbe`, `blyp`, `pbe0`, `tpss`, `scan`, etc.),
  closed-form analytic forces/stress, per-atom energies, and `DFTD3Torch`.

All of them provide per-atom energies except ReaxFF. File-based potentials
(`EAM`, `ADP`, `SW`, `Tersoff`, `Vashishta`, `MEAM`, `KC`, `ILP`, `SNAP`,
`UF2`/`UF3`, `ReaxFF`) accept local paths or bundled parameter files shipped
under `arrayff.data` (`eam/`, `adp/`, `sw/`, `tersoff/`, `vashishta/`, `meam/`,
`interlayer/`, `snap/`, `reaxff/`, `uf3/`, `dispersion/`, resolved by exact
filename or unambiguous stem), expose their parsed parameter dataclass via
`potential_params`, and all built-in potentials and `*Torch` modules support
`element_map` (including non-chemical LAMMPS labels such as `"Si1"`,
`"Si(D)"`, or `"C_g"`).

### External potentials

- **NequIP** (`NequIP`, `NequIPTorch`, optional extra `arrayff[nequip]`):
  wraps compiled `.nequip.pth` / TorchScript models for ASE inference and
  `NequIPGNNModel` for training inside `TorchModel` and `arrayff train`.
- **`ExternalASEPotential`**: wraps any external ASE `Calculator` (defaulting
  to `backend="numpy"`, passing detached `Atoms` copies preserving
  `initial_charges`, `initial_magmoms`, `info`, and custom per-atom arrays
  without mutating calculator state in place, and backend-agnostic when
  composed inside `CompositePotential`) so it can participate in
  `CompositePotential` sums and Monte Carlo.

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
  `wolf` and `dsf` (`coul/dsf`, with per-atom energies and `evaluate_batch`),
  composable with short-range potentials such as `"buck+coul"`.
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
- Charge solve: `solver_method="auto"` (default) uses dense Cholesky + Schur
  complement for small systems (`len(atoms) < pme_threshold`, default `512`) and
  switches to projected Jacobi-preconditioned `"minres"` (paired with
  `PMESolver` when `solver="auto"` on periodic cells) at or above
  `pme_threshold`; `"dense"` always solves the bordered system (using Cholesky +
  Schur complement on SPD matrices, falling back to symmetric indefinite
  `assume_a="sym"` on NumPy or dense solve on Torch/JAX when indefinite; emits a
  `UserWarning` when combined with `solver="pme"`); `"cg"` runs a single
  projected Jacobi-preconditioned conjugate-gradient solve on the zero-sum
  subspace (automatically falling back to projected PMINRES if indefinite),
  warm-started from the previous geometry; `"minres"` runs a single projected
  Jacobi-preconditioned MINRES solve on the zero-sum subspace (converging even
  when `H` is indefinite). On JAX, both `"cg"` and `"minres"` are differentiable
  and `jax.jit`-compatible via `jax.lax.custom_linear_solve`. Monte Carlo
  evaluates charge models with `"cg"` without mutating the potential's
  `solver_method`.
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
pqeq = PQEq(
    chi={1: 4.5, 8: 8.5},
    J={1: 12.0, 8: 10.0},
    radius={1: 0.35, 8: 0.30},
    spring={1: 300.0, 8: 400.0},
    charge={1: 1.0, 8: 6.0},
)
result = pqeq.evaluate(
    atoms, properties=("energy", "forces", "charges", "shell_displacements")
)
```

The built-in table `PQEQ_PARAMETERS` (H, C, N, O, Cu) is used when
parameters are omitted; its values have not been checked entry by entry
against the published tables, so pass explicit parameters for production
work.

PQEq runs on NumPy, PyTorch and JAX (`backend=`). The charge and shell
relaxation always runs in NumPy (L-BFGS on the shells, preconditioned by
the per-atom spring and self-curvature, charges solved via `solver_method="auto"`
using cached Cholesky factorization of the dense core–core block by default, or
`"dense"` / `"cg"` explicitly; default `ewald_accuracy=1e-10`); the energy is
then rebuilt on the backend with the charges and shells held fixed, so
`method="autodiff"` forces and stress are exact (envelope theorem) and agree
with the analytic ones to 1e-9 on clusters and periodic cells. One relaxation
sets up the Ewald lattice and the N-site half-edge core–core block of the
Coulomb matrix once and updates only the shell blocks at each line-search point;
the set-up is kept while the cell and the parameters are unchanged. On a 12-atom
periodic water cell (6.2 Å cubic box) energy, forces and stress together take
about 11 ms on NumPy (see Performance).

## Monte Carlo

`arrayff.mc` samplers are `ase.optimize.optimize.Dynamics` objects: one
`step()` is one move, and `run`, `irun`, `attach(fn, interval)`,
`trajectory=` and `logfile=` work as in `ase.md`. `run()` returns an
`MCRunResult` with the sampled energies, volumes, atom counts and acceptance
ratios.

```python
from arrayff.mc import (
    NPT,
    NVE,
    NVT,
    ForceBiasMove,
    GrandCanonical,
    TimeStampedMove,
)

mc = NVT(
    atoms, "emt", temperature=300.0, max_step=0.05, rng=0, trajectory="mc.traj"
)
result = mc.run(5000, n_equil=1000)
result.mean_energy, result.acceptance

NPT(atoms, "emt", 300.0, pressure=0.0)  # displacement + volume moves
NVE(atoms, "emt", demon_energy=0.1)  # Creutz demon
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
loss = ((out["energy"] - e_ref) ** 2).sum() + (
    (out["forces"] - f_ref) ** 2
).sum()
loss.backward()

atoms.calc = model.to_calculator()  # trained parameters back into ASE
```

Forces are summed per component: components with closed-form forces add
them directly (they stay differentiable in the parameters, so force matching
trains them); components without them are differentiated with
respect to one positions leaf shared by the batch, together with one strain
leaf per structure when stress is requested, in a single backward pass.
All modules follow `module.to(device, dtype)`, preserve
`nn.Module.parameters()`, and expose `as_potential()` to export trained weights
into a standalone immutable inference `Potential`.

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
| `.json` | UF2/UF3 coefficients, or per element LJ, Morse, LJ 9-3, DFT-D3 (`s6`, `s8`, `a1`, `a2`, `s9`), QEq (`chi`, `J`), EEM (`chi`, `eta`), PQEq (`chi`, `J`, `K_s`, `radius`, `Z`) and EMT parameters (read back with `EMT(**read_emt_json(path))`) |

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
- Supports `adam`, `adamw` and `lbfgs` optimizers, `train.dtype` (`float64` or
  `float32`), mixed-stress batches (`stress_mask`), EMA (`train.ema_decay`),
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
- `eval` prints the metrics (`--json` also writes them, `--device` selects the
  target device); `export` writes a checkpoint in any of the formats above
  (also accepting `--device`).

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
(including `NequIP-OAM-S/M/L-0.1`), see
[Performance — Inference Speed on Si Supercells](#inference-speed-on-si-supercells-msstep-cpu).

## Status

| Model | Validated against | Notes |
|---|---|---|
| Lennard-Jones (OpenKIM universal shifted or explicit), LJ 9-3, Morse, Buckingham, ZBL | LAMMPS `lj/cut`, `mie/cut` (9,3), `morse`, `buck`, `zbl`, ASE, autodiff | per-atom energies |
| EMT | `ase.calculators.emt` | per-atom energies |
| EAM / EAM-FS | `ase.calculators.eam`, LAMMPS `eam/alloy` (`Cu_zhou.eam.alloy`, `AlCu.eam.alloy`) & `eam/fs` (`AlFe_mm.eam.fs`) | per-atom energies |
| ADP | LAMMPS `pair_style adp` (`AlCu.adp`), autodiff | per-atom energies, pair-only angular terms |
| Stillinger-Weber (`sw`) | LAMMPS `pair_style sw` (`Si.sw`, `GaN.sw`), autodiff, FD | per-atom energies |
| Tersoff (`tersoff`) | LAMMPS `tersoff` (`SiC.tersoff`), `tersoff/mod` (`Si.tersoff.mod`), `tersoff/zbl` (`SiC.tersoff.zbl`), autodiff | per-atom energies |
| Vashishta (`vashishta`) | LAMMPS `pair_style vashishta` (`SiC.vashishta`), autodiff | per-atom energies |
| MEAM (1NN & 2NN) | LAMMPS `pair_style meam` (1NN Cu/Ni/Si/Mg/SiC; 2NN Mo/Ni/Co/MoCo HEA) | `fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12`, `nn2=1`, `ialloy`, `erose_form` |
| Kolmogorov-Crespi (`kc`) / ILP (`ilp`) | LAMMPS `kolmogorov/crespi/full` (`CC.KC-full`), `kolmogorov/crespi/z` (`CC.KC`), `ilp/graphene/hbn` (`BNCH.ILP`), autodiff | automatic layer detection, local normal backpropagation |
| SNAP / Quadratic SNAP (`snap`) | LAMMPS `pair_style snap` (`Cu`, `Si` quadratic, `InP` `chemflag=1`), autodiff | linear, quadratic, multi-element chemistry, `ridge_fit` |
| UF2 / UF3 | LAMMPS `pair_style uf3` (Nb, NbMo; orthorhombic and triclinic cells: energy, forces, stress) | ridge fitting, analytic clamped cubic B-splines |
| ReaxFF | LAMMPS `pair_style reaxff` + `fix qeq/reaxff`, term by term (C/H/O) | no per-atom energies |
| DFT-D3 (`dftd3` / `d3`) | `autodiff`, finite differences (forces & stress), BJ/zero damping + ATM 3-body | per-atom energies, `DFTD3Torch` |
| `Coulomb` (`coul`, fixed charges) | LAMMPS `coul/cut`, `coul/long` (Ewald), `coul/dsf`, `coul/wolf` (energy), autodiff | `direct`, `ewald`, `pme`, `wolf`, `dsf` |
| QEq / EEM | LAMMPS `fix qeq/shielded` (charges), autodiff (forces & stress), Madelung energy | dense (Cholesky/LU), matrix-free CG or MINRES; Ewald or Smooth PME (FFT) |
| PQEq | autodiff & finite differences (forces & stress); Gaussian-QEq limit for `K_s -> inf`; induced dipole `alpha E` | built-in parameter table not checked against the papers |
| NequIP / External ASE (`NequIP`, `ExternalASEPotential`) | `nequip.integrations.ase.NequIPCalculator`, ASE calculators | optional `nequip` extra; trainable via `NequIPTorch` |
| Monte Carlo | equipartition, ideal-gas `<V>` and `<N>`, NVE energy conservation, LAMMPS `fix tfmc` (Cu EAM) | |
| Additive composites (`"lj+qeq"`, `"uf3+qeq+lj"`, `"reaxff+qeq"`, ...) | sum of components | |

### Accuracy vs. Reference Standards (Energy MAE & Force RMSE)

Evaluated in `float64` (`backend="numpy"`) across rattled and mildly strained
multi-frame structures by
[`src/tests-benchmark/bench_lammps_accuracy.py`](src/tests-benchmark/bench_lammps_accuracy.py)
against LAMMPS (`lmp_serial`) where a native LAMMPS style exists, `ase.calculators.emt.EMT`
for `emt`, `nequip.integrations.ase.NequIPCalculator` for `nequip`, and
`method="autodiff"` (analytic vs. automatic differentiation for forces and
stress) for charge models without an independent external energy/force style:

| Model | Variant / File | System (Frames) | Reference | Energy MAE (eV/atom) | Force RMSE (eV/Å) | Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| `lj` | shifted `lj/cut` | Ar FCC 32 atoms (5) | LAMMPS `lj/cut` | 1.14e-16 | 4.46e-16 | |
| `lj93` | `GeneralizedLJ(9, 3)` | Ar FCC 32 atoms (5) | LAMMPS `mie/cut` (9,3) | 1.39e-16 | 2.42e-16 | |
| `morse` | shifted `Morse` | Ar FCC 32 atoms (5) | LAMMPS `morse` | 1.33e-16 | 5.43e-16 | |
| `buck` | pair table `Buckingham` | NaCl 64 atoms (5) | LAMMPS `buck` | 2.66e-16 | 5.05e-15 | |
| `zbl` | `ZBL(1.0, 2.2)` | Dense SiC 8 atoms (5) | LAMMPS `zbl` | 3.30e-14 | 5.28e-14 | |
| `eam` (alloy) | `Cu_zhou.eam.alloy` | Cu FCC 32 atoms (5) | LAMMPS `eam/alloy` | 8.70e-15 | 1.17e-12 | |
| `eam` (alloy) | `AlCu.eam.alloy` | AlCu FCC 32 atoms (5) | LAMMPS `eam/alloy` | 9.87e-04 | 5.60e-03 | coarse `drho=1.04` grid (not-a-knot vs LAMMPS 5-pt spline) |
| `eam` (FS) | `AlFe_mm.eam.fs` | AlFe BCC 16 atoms (5) | LAMMPS `eam/fs` | 1.92e-11 | 3.75e-07 | |
| `adp` | `AlCu.adp` | AlCu FCC 32 atoms (5) | LAMMPS `adp` | 3.59e-12 | 4.01e-08 | |
| `sw` | `Si.sw` | Si diamond 64 atoms (5) | LAMMPS `sw` | 5.68e-15 | 2.13e-14 | |
| `sw` (multi) | `GaN.sw` | GaN wurtzite 32 atoms (5) | LAMMPS `sw` | 8.53e-15 | 2.68e-14 | |
| `tersoff` | `SiC.tersoff` | SiC zincblende 64 atoms (5) | LAMMPS `tersoff` | 8.35e-15 | 1.08e-13 | |
| `tersoff` (mod) | `Si.tersoff.mod` | Si diamond 64 atoms (5) | LAMMPS `tersoff/mod` | 3.02e-15 | 2.36e-14 | |
| `tersoff` (zbl) | `SiC.tersoff.zbl` | SiC zincblende 64 atoms (5) | LAMMPS `tersoff/zbl` | 1.14e-08 | 1.56e-07 | |
| `vashishta` | `SiC.vashishta` | SiC zincblende 64 atoms (5) | LAMMPS `vashishta` | 1.46e-14 | 3.25e-14 | |
| `meam` (1NN) | `library.meam` + `Cu.meam` | Cu FCC 32 atoms (5) | LAMMPS `meam` | 5.56e-11 | 1.84e-08 | |
| `meam` (2NN) | `library_2nn` + `MoCoNi...` | MoCo B2 16 atoms (5) | LAMMPS `meam` | 8.24e-11 | 2.37e-08 | |
| `kc` (`full`) | `CC.KC-full` | Bilayer graphene 16 atoms (5) | LAMMPS `kolmogorov/crespi/full` | 1.04e-16 | 6.94e-16 | |
| `kc` (`z`) | `CC.KC` | Bilayer graphene 16 atoms (5) | LAMMPS `kolmogorov/crespi/z` | 4.89e-17 | 8.63e-16 | |
| `ilp` | `BNCH.ILP` | Bilayer graphene 16 atoms (5) | LAMMPS `ilp/graphene/hbn` | 1.84e-16 | 4.93e-16 | |
| `snap` (linear) | `Cu_Zuo_JPCA2020` | Cu FCC 32 atoms (5) | LAMMPS `snap` | 9.24e-15 | 7.35e-15 | |
| `snap` (quad) | `Si_Zuo_JPCA2020.quadratic` | Si diamond 8 atoms (5) | LAMMPS `snap` | 4.26e-15 | 7.60e-15 | |
| `snap` (chem) | `InP_JCPA2020` (`chemflag=1`) | InP zincblende 8 atoms (5) | LAMMPS `snap` | 3.38e-15 | 1.00e-10 | |
| `coul` (`direct`) | cluster `direct` | Na4Cl4 cluster 8 atoms (5) | LAMMPS `coul/cut` | 3.11e-15 | 1.30e-15 | |
| `coul` (`ewald`) | periodic `ewald` | NaCl 64 atoms (5) | LAMMPS `coul/long` (ewald) | 7.30e-07 | 4.42e-07 | `ewald_accuracy=1e-8` |
| `coul` (`pme`) | Smooth PME (`h=0.35 Å`) | NaCl 64 atoms (5) | LAMMPS `coul/long` (ewald) | 1.88e-05 | 1.38e-04 | cubic B-spline FFT grid error |
| `coul` (`dsf`) | damped shifted force | NaCl 64 atoms (5) | LAMMPS `coul/dsf` | 1.49e-06 | 6.46e-08 | LAMMPS `coul/dsf` uses A&S polynomial `erfc` (~1.5e-7) |
| `coul` (`wolf`) | Wolf (`alpha=0.2`) | NaCl 64 atoms (5) | LAMMPS `coul/wolf` (E) / `Autodiff` (F) | 6.75e-15 | 5.94e-16 | LAMMPS `coul/wolf` uses non-conservative force; F vs Autodiff |
| `uf2` | `Nb.uf3` | Nb BCC 16 atoms (5) | LAMMPS `uf3 2` | 2.65e-12 | 3.20e-14 | |
| `uf3` | `Nb.uf3` | Nb BCC 16 atoms (5) | LAMMPS `uf3 3` | 2.98e-12 | 1.50e-13 | |
| `reaxff` | `ffield.reax.cho` | C/H/O molecules + box (10) | LAMMPS `reaxff` + `qeq/reaxff` | 3.44e-15 | 8.06e-14 | all 14 terms & charges match to 1e-9 |
| `emt` | 7 FCC metals | Cu/Ag/Au/Ni/Al/Pd/Pt (7) | ASE `EMT` | 4.28e-16 | 6.76e-15 | |
| `nequip` | `NequIPGNNModel` | Si diamond 8 atoms (5) | `NequIPCalculator` | 3.47e-18 | 2.05e-16 | |
| `qeq` | Gaussian Ewald / shielded | NaCl 8 atoms (5) / (H2O)2 (5) | `Autodiff` + LAMMPS `qeq/shielded` | 2.66e-15 | 2.80e-15 | stress RMSE 2.24e-16 eV/Å³; charge MAE vs LAMMPS 2.87e-15 e |
| `eem` | Gaussian Ewald / shielded | NaCl 8 atoms (5) / (H2O)2 (5) | `Autodiff` + LAMMPS `qeq/shielded` | 2.66e-15 | 2.80e-15 | stress RMSE 2.24e-16 eV/Å³; charge MAE vs LAMMPS 2.87e-15 e |
| `pqeq` | periodic core-shell Ewald | H2O box 6 atoms (5) | `Autodiff` (analytic vs autodiff) | 5.80e-14 | 1.59e-12 | stress RMSE 3.44e-15 eV/Å³ |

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
| `DFTD3` (BJ / zero + optional ATM 3-body) | yes | yes | yes | yes | yes | `DFTD3Torch` |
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

For QEq on JAX, `jit` supports both dense and Krylov (`cg`/`minres`) paths
(via `jax.lax.custom_linear_solve`); on PyTorch, `jit` applies to the analytic
path only.

Compiled kernels are keyed on the array shapes. For pair-type models
(`pads_pairs = True`: LJ, Morse, LJ 9-3, Buckingham, ZBL, EAM, ADP, EMT, SNAP,
and UF2/UF3 without three-body terms) the pair table handed to a compiled
kernel is padded to a bucketed length with masked entries, so a Verlet rebuild
usually reuses the compiled kernel. `src/tests/test_jit_shapes.py` checks this
for LJ (32 atoms, 25 rattled steps on JAX); in 200 MD steps of 108-atom LJ and
EAM on JAX one compiled kernel was kept instead of one per rebuild. MEAM,
ReaxFF and three-body UF3 still recompile when the number of pairs or triplets
changes.

## Performance

### Inference Speed on Si Supercells (`ms/step`, CPU)

Median CPU wall time (float64, Apple M2 CPU, `backend="auto"` →
JAX+JIT for classical and composite potentials, `torch` for NequIP and
compiled `NequIP-OAM-*-0.1.nequip.pth` models, `builder="auto"` with `vesin`,
1 warm-up step + `1e-3 Å` atomic jitter) on rattled 64-, 216-, 512- and
1000-atom diamond-Si supercells
(see [`tutorial/1-Training-Si/benchmark_speed.py`](tutorial/1-Training-Si/benchmark_speed.py)):

**Energy (`energy()`, ms/step):**

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) | 1000 atoms (ms) |
| --- | ---: | ---: | ---: | ---: |
| `lj` | 0.49 | 1.03 | 2.06 | 3.61 |
| `eam` | 0.41 | 0.73 | 1.16 | 2.21 |
| `uf2` | 0.39 | 0.91 | 1.50 | 2.24 |
| `uf3` | 1.98 | 4.76 | 9.28 | 15.74 |
| `uf3+qeq` | 4.35 | 15.05 | 18.09 | 33.10 |
| `uf3+qeq+lj` | 4.94 | 16.20 | 20.45 | 36.81 |
| `reaxff` | 2.24 | 4.59 | 8.47 | 14.01 |
| `nequip` (`layers=2, feat=16`) | 5.41 | 12.57 | 25.63 | 48.41 |
| `NequIP-OAM-S-0.1` | 6.09 | 14.33 | 32.12 | 59.70 |
| `NequIP-OAM-M-0.1` | 174.90 | 461.82 | 1075.57 | 2026.88 |
| `NequIP-OAM-L-0.1` | 774.92 | 1969.52 | 5691.21 | 12597.62 |

**Forces (`energy_and_forces()`, ms/step):**

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) | 1000 atoms (ms) |
| --- | ---: | ---: | ---: | ---: |
| `lj` | 0.62 | 1.25 | 2.54 | 4.46 |
| `eam` | 0.43 | 0.97 | 1.45 | 2.86 |
| `uf2` | 0.46 | 1.09 | 1.98 | 2.92 |
| `uf3` | 3.04 | 6.87 | 13.96 | 25.21 |
| `uf3+qeq` | 5.43 | 18.53 | 24.65 | 45.33 |
| `uf3+qeq+lj` | 6.01 | 19.76 | 27.66 | 49.60 |
| `reaxff` | 3.74 | 6.83 | 12.62 | 21.01 |
| `nequip` (`layers=2, feat=16`) | 5.22 | 12.53 | 25.71 | 48.29 |
| `NequIP-OAM-S-0.1` | 5.67 | 14.27 | 32.10 | 59.48 |
| `NequIP-OAM-M-0.1` | 131.31 | 441.11 | 1035.71 | 2041.77 |
| `NequIP-OAM-L-0.1` | 577.54 | 1970.54 | 5694.81 | 9545.54 |

### Additional System Timings

Reference micro-benchmarks on other chemical systems (float64, warm Verlet
caches, default `skin=0.5` with `1e-4 Å` jitter unless noted, Apple M2 CPU):

| System | Path | Time |
|---|---|---|
| ReaxFF ethanol, 9 atoms, NumPy | energy + forces, analytic | 0.85 ms (1.76x energy) |
| ReaxFF ethanol, 243 atoms, NumPy | energy + forces, analytic | 2.55 ms (1.68x energy) |
| ReaxFF ethanol, 9 atoms, PyTorch | energy + forces, analytic | 1.95 ms |
| ReaxFF ethanol, 243 atoms, PyTorch | energy + forces, analytic | 3.89 ms |
| MEAM Cu, 256 atoms, NumPy | energy + forces, analytic (`skin=0.0` / `skin=0.5`) | 1.95 ms (1.66x E) / 2.78 ms |
| MEAM Cu, 256 atoms, PyTorch / JAX+JIT | energy + forces, analytic (`skin=0.5`) | 4.67 ms / 2.98 ms |
| Stillinger-Weber Si, 216 atoms, NumPy | energy + forces, analytic (`skin=0.0` / `skin=0.5`) | 0.39 ms / 0.58 ms |
| Tersoff Si, 216 atoms, NumPy | energy + forces, analytic | 0.63 ms |
| Vashishta SiC, 64 atoms, NumPy | energy + forces, analytic | 1.58 ms |
| SNAP Ta, 128 atoms, NumPy / JAX+JIT | energy + forces, analytic | 6.64 ms / 6.02 ms |
| DFT-D3(BJ) ethanol, 243 atoms, NumPy | energy + forces, analytic | 1.46 ms |
| PQEq 12-atom periodic H2O (6.2 Å cube), NumPy | energy + forces + stress (`auto` / `cg`, `1e-10`) | 11.0 ms / 12.0 ms |
| QEq NaCl, 1000 atoms, NumPy | Ewald (`dense`) / `auto` PME+`minres` / PME `cg` (warm) | 111.2 ms / 10.2 ms / 10.4 ms |
| Coulomb PME NaCl, 1000 atoms, NumPy | energy + forces, analytic | 14.9 ms |

### Multi-Thousand Atom Systems (2,000–4,096 atoms, NumPy)

Eager NumPy `energy_and_forces()` wall times (float64, Apple M2 CPU,
`builder="auto"` with `vesin`, warm Verlet cache):

| System | Atoms | Potential | Warm Time (ms) |
| --- | ---: | --- | ---: |
| Diamond Si (8×8×8 cubic) | 4,096 | `Tersoff` (`SiC.tersoff`) | 8.4 |
| FCC Cu (16×16×16) | 4,096 | `LennardJones` (`rc=6.0 Å`) | 8.4 |
| FCC Cu (16×16×16) | 4,096 | `EMT` | 11.5 |
| Diamond Si (8×8×8 cubic) | 4,096 | `StillingerWeber` (`Si.sw`) | 13.4 |
| Ethanol box (6×6×6) | 1,944 | `ReaxFF` (`ffield.reax.cho`, `auto` CSR-CG) | 15.3 |
| FCC Cu (16×16×16) | 4,096 | `EAM` (`AlCu.eam.alloy`) | 16.3 |
| FCC Ni (16×16×8) | 2,048 | `ADP` (`Ni.adp`) | 17.6 |
| FCC Cu (16×16×8) | 2,048 | `MEAM` (`library.meam` + `Cu.meam`) | 20.2 |
| Rocksalt NaCl (10×10×10) | 2,000 | `QEq` (`gaussian`, `auto` PME+`minres`, warm) | 20.3 |
| Rocksalt NaCl (10×10×10) | 2,000 | `Coulomb` (`pme`) | 27.8 |
| Bilayer graphene (32×16) | 2,048 | `KolmogorovCrespi` (`CC.KC`) | 37.2 |
| Bilayer graphene (32×16) | 2,048 | `ILP` (`BNCH.ILP`) | 50.4 |
| BCC Ta (10×10×10 cubic) | 2,000 | `SNAP` (`Ta06A`) | 85.5 |
| FCC Cu (16×16×8) | 2,048 | `DFTD3` (`pbe`, BJ) | 90.8 |
| BCC Nb (10×10×10 cubic) | 2,000 | `UF3` (`Nb.uf3`) | 112.4 |

*(Dense periodic ethanol `6×6×6` with `2.5 Å` vacuum runs in 31.3 ms under `auto`
CSR-CG; a perturbed `1e-4 Å` MD step of 2,000-atom NaCl QEq `auto` PME+`minres`
with `skin=0.5` runs in 91.1 ms.)*

Local Monte Carlo on a 2048-atom Cu cell (one step, NumPy): EMT 1.44 ms,
MEAM 2.02 ms, EAM 2.75 ms. Below about 500 atoms the moved cluster covers more
than half of the cell and a step evaluates the whole cell instead.

Parallel & MIC helpers (Apple M2 CPU): `ThreadExecutor` (4 workers, ref-counted
BLAS limit) dispatches 200 tasks in 0.79 ms; `ProcessExecutor.map_shared`
dispatches 200 tasks with a 2 MB read-only array in 1.21 ms;
`mic_self_pairs_within` finds all 12,807 pairs within 5 Å of 1,000-atom NaCl in
2.69 ms.

### Key Performance Optimizations

- **Automatic compiled backend (`backend="auto"`)**: defaults to JAX + `jit`
  (with 64-bit floats enabled) when available, falling back to PyTorch + `jit`
  or NumPy. All 20 auto-JIT models (including `EAM`, `ADP`, `MEAM`, and `SNAP`)
  compile cleanly under `jax.jit` without silent eager fallback (guarded by
  `src/tests/test_jit_all_models.py`). Pair-type models (including `SNAP`,
  `pads_pairs = True`) pad edge lists to bucketed lengths so Verlet rebuilds
  reuse compiled kernels.
- **Fast neighbour construction (`builder="auto"`)**: uses `vesin` when
  installed (including mixed-PBC 2D slabs / 1D wires via orthogonal vacuum
  padding, avoiding Python fallback) and falls back to
  `scipy.spatial.KDTree` otherwise. `NeighborCache` checks raw Euclidean
  displacement before invoking `ase.geometry.find_mic`, skipping Minkowski
  reduction on >99% of MD steps. `NeighborEdgeList.to_padded` and triplet
  grouping detect already-sorted edge lists (such as `vesin` output) to skip
  redundant `argsort` passes.
- **Core dispatch & scatter-gather**:
  - `do` calls with plain NumPy arrays, scalars and dtypes (including
    1-arg plain `ndarray` fast paths, `einsum`/`stack`/`concatenate`, and
    `like=ndarray` creation ops) skip `autoray` via a flat cached NumPy table;
    eager PyTorch uses `index_add_` for segment reductions and direct `torch.*`
    creation/reduction bindings;
  - `pair_view` caches sparse nonzero lattice shifts per neighbor table
    (invalidated on wrap fixes) and `half_edge_table` caches canonical
    undirected half-edge views for eager NumPy kernels;
  - `System.from_atoms` caches unique-species mappings across MD, MC, and
    optimisation steps, and stores a static Python boolean `System.has_pbc` so
    `pair_view` skips periodic shifts on non-periodic clusters with zero
    TorchDynamo graph breaks;
  - `lattice_shift` and single-graph `PairView.virial` use BLAS `matmul`
    instead of `einsum`;
  - `_numpy_segment_sum` uses single-pass C `np.add.reduceat` for sorted
    multi-column segment IDs (such as neighbor-list source indices),
    avoiding `(E, C)` transpose copies and per-column `bincount` loops;
  - centralized `active_indices` compacts active pairs, triplets, and
    quadruplets on both eager NumPy and eager PyTorch (while preserving static
    shapes under JAX/autograd/`torch.func`/`torch.compile` and keeping empty
    autograd graphs intact during training).
- **UF3 three-body kernel**:
  - zero-gather interior cubic B-spline fast path on eager NumPy (only
    boundary intervals gather from the transposed 5-case monomial table);
  - active-pair (`r < cutoff2`), active-triplet (`r < cutoff3`), and `r_jk`
    pre-filtering on non-padded eager paths, plus edge-basis and radial-derivative
    reuse when radial knots are shared;
  - pre-packed 1D `(R * s1 * s2 * s3, 16, 4)` cell table cached across calls
    on immutable `UF3` models, with cache-blocked (16k-triplet) fused
    contractions on large systems so blocks stay in L2/L3 cache.
- **Many-body & interlayer kernels (SW, Tersoff, Vashishta, MEAM, SNAP, ILP/KC, DFT-D3)**:
  - SW, Tersoff, Vashishta, SNAP, ILP/KC, DFT-D3, and ReaxFF compact active
    pairs/triplets on eager NumPy and eager PyTorch via `active_indices` before
    radial/angular math, eliminating Verlet-skin waste during both inference and
    `TorchModel` training; SW and Vashishta factor per-edge 3-body exponentials
    (`exp(g/(r-rc))`) onto edges, and Tersoff reuses `fc2/dfc2` and shares
    `cos(theta)` across symmetric triplet directions;
  - MEAM uses canonical half-pair screening (`S_ij = S_ji`) with
    multiplication-first ellipse pruning, packs all 20 angular-density channels
    into one `segment_sum` (deriving `trace2` and `linear3` algebraically),
    evaluates pair potentials on canonical half-edges, and hoists 2NN reference
    recursion;
  - SNAP uses magnetic-quantum-number bucketed `complex128` BLAS contractions,
    end-to-end SU(2) half-neighbor unitarity (`U(-r) = U(r)†`) on NumPy,
    SU(2) `compute_yi` adjoint contraction, zero-`cat` slice-based 4D
    hyperspherical `U` recursions on NumPy/PyTorch/JAX, and `pads_pairs=True`
    bucketed JIT shapes;
  - ILP and KC split the cached neighbor table into canonical half-edge
    interlayer pairs and vectorized intralayer normal triples (using SciPy
    `connected_components`), halving `pair_view` work;
  - DFT-D3 evaluates two-body dispersion on canonical half-edges with
    edge-compacted coordination numbers and flattens the optional ATM three-body
    term onto 1D active triangles with full NumPy/PyTorch/JAX parity.
- **Pairwise, EAM, ADP & EMT kernels**:
  - all short-range models (including `EAM` and `EMT`) default to
    `layout="edges"` while keeping `pads_pairs=True` for bucketed JIT shapes;
  - pairwise forms, `EAM`, and `EMT` run on canonical half-edge NumPy fast
    paths with cutoff compaction and single-species scalar short-circuits
    (halving `pair_view` and spline/exponential evaluations);
  - `ADP` compacts active edges and packs its 11 dipole/symmetric-quadrupole
    channels into a single `segment_sum`.
- **Electrostatics (Ewald, Smooth PME, Coulomb & PQEq)**:
  - Ewald uses half-space conjugate symmetry, BLAS `dsyrk` for the symmetric
    reciprocal Gram matrix, caches the reciprocal structure across energy and
    derivative passes, and skips k-space mesh construction in `pair_cutoff`;
  - `QEq` and `EEM` default to `solver_method="auto"` (dense Cholesky + Schur
    complement below `pme_threshold=512`, projected Jacobi-preconditioned
    `minres` + Smooth `PMESolver` at or above `512`), using zero-sort half-edge
    SciPy CSR SpMV on NumPy and `jax.lax.custom_linear_solve` on JAX;
  - fixed-charge `Coulomb(solver="pme")` uses a single 3D `rfftn`/`irfftn`
    pass (`fixed_charge_lattice`) and canonical half-edge real-space sums
    without building a CSR matrix;
  - PQEq uses N-site half-edge core–core assembly, canonical half-pair shell
    tables, cached Cholesky factorization (`solver_method="auto"`), fused
    half-edge force/virial evaluation, cached `_relaxed_energy` reuse, and
    default `ewald_accuracy=1e-10`.
- **ReaxFF**:
  - compacts active bond/angle/torsion/hydrogen-bond/VdW rows on eager NumPy
    and PyTorch, evaluates nonbonded terms on canonical half-edges using
    compact `B + H` sub-views (avoiding full-neighbor allocations), uses
    zero-sort upper-triangular CSR SpMV (`solver_method="auto"`, `N >= 1536`)
    and Cholesky factor reuse under `charge_response="relaxed"`, and batches
    `ReaxFFTorch` parameter scatters per section.
- **Parallel & MIC utilities (`arrayff.parallel`, `arrayff.neighbors`)**:
  - `ThreadExecutor` applies BLAS thread limits once per pool via a
    reference-counted guard rather than per-task `threadpoolctl` scanning;
  - `ProcessExecutor.map_shared` chunks shared-state payloads without pickling
    `fn` per item; `JoblibExecutor` shares `joblib`'s memmapping loky pool
    across `submit`/`map`/`iter_ordered_joblib`;
  - `MICKDTree` / `displacements_mic` cache Minkowski reductions with an
    orthorhombic fast path and chunked distance filtering.

For molecular dynamics, the default `backend="auto"` (JAX + `jit`, or PyTorch
+ `jit` on GPU) gives the best throughput; pass `backend="numpy"` for short
one-off scripts where compilation latency outweighs execution time.

## Parallel Execution & Slurm HPC Scaling

`arrayff.parallel` provides the unified concurrency and multi-node execution
layer shared across `ArrayFF`, `GraphAtoms`, `Adsorption`, and `RxNetGen`:

- **Stateless task executors (`ParallelExecutor`)**: `SerialExecutor`,
  `ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor` (built-in via hard
  dependencies), plus optional `RayExecutor`, `DaskExecutor`, and
  `MPIExecutor` (`MPISession` / `is_mpi_driver`), constructed through
  `get_executor(backend=...)` or `parallel_map(...)`. Adaptive chunking
  (`chunksize=None`) batches fine-grained workloads automatically across
  `ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`, `DaskExecutor`,
  `RayExecutor`, `executor_map`, and `parallel_map`.
- **Stateful persistent worker pools (`WorkerPoolProtocol`)**:
  - `SerialWorkerPool`: single-process reference pool.
  - `LocalWorkerPool`: OS-native `epoll`/`kqueue` (`selectors.DefaultSelector`)
    IPC, Pickle protocol-5 raw byte framing, parallel two-phase `/dev/shm`
    factory boot, zero-copy POSIX shared-memory broadcasting for both
    `np.ndarray` and `dict[str, np.ndarray]` (with untracked read-only worker
    opens preventing Python 3.12 `resource_tracker` races), O(1) cache-affinity
    routing, `submit_many`, automatic crash respawn, and two-phase parallel
    shutdown.
  - `MPIWorkerPool` / `MPIWorkerPoolSession`: zero-scheduler-rank SPMD
    persistent worker pool over native non-blocking `MPI_Isend` / MPI-3
    `Mprobe`/`Improbe`/`Message.Recv` raw byte framing, two-level node-aware
    hierarchical `MPI_Bcast` (`MPI.COMM_TYPE_SHARED` intra-node SHM +
    single-per-node inter-node RDMA leader broadcast), automatic large-send
    rendezvous backpressure, and automatic worker broadcast eviction on handle
    exit.
  - `DaskWorkerPool` (`DaskMPISession` / `bootstrap_dask_mpi()`): O(1)
    callback-driven completion queue, single-bundle factory scatter, optional
    `coalesce_ms` result batching, and optional `use_actors=True` direct 2-hop
    Client↔Worker RPCs (with per-actor broadcast staging and callback
    completion) bypassing the central Dask scheduler on the hot path.
  - `RayWorkerPool`: wraps `RayActorPool` under `WorkerPoolProtocol` with O(1)
    cache-affinity routing, `submit_many`, and Plasma ref cleanup.
- **HPC safety & resource awareness**: `detect_available_cpus()` inspects Linux
  cgroup/affinity masks (`os.sched_getaffinity`) and Slurm CPU variables
  (`SLURM_CPUS_PER_TASK`, `SLURM_CPUS_ON_NODE`) before falling back to
  `os.cpu_count()`; `limit_threads()` / `thread_limit_context()` pin
  OpenBLAS/OMP/MKL/Torch threads per worker; `in_worker_process()` prevents
  nested pool oversubscription; `isolate_ase_mpi()` (including
  `ASE_PARALLEL_WORLD_HOOK` for ASE >= 3.30) isolates ASE from `MPI.COMM_WORLD`.

### Backend Selection Guide

| Backend | Scope | Best For | Install Extra |
| --- | --- | --- | --- |
| `serial` | 1 process | Sub-second runs, debugging, inner loops inside outer parallelism | Built-in |
| `thread` | 1 node | GIL-releasing NumPy/SciPy/I/O batches (`ThreadExecutor`, chunked `map`) | Built-in |
| `joblib` | 1 node | Stateless CPU batches (`loky` memmapping, zero-copy SHM `scatter`) | Built-in |
| `multiprocessing` | 1 node | Stateful persistent workers (`LocalWorkerPool`, `epoll`/`kqueue` + SHM) | Built-in |
| `mpi` | Multi-node Slurm HPC | **Lowest-latency RDMA** persistent worker pools (`MPIWorkerPoolSession`) & SPMD maps (`MPISession`) | `arrayff[mpi]` |
| `dask-mpi` | Multi-node Slurm HPC | Dynamic multi-node Dask pools (`DaskWorkerPool(use_mpi=True, use_actors=True)`) | `arrayff[dask-mpi]` |
| `dask` | 1–N nodes | External Dask schedulers (`address` / `scheduler_file`) | `arrayff[dask]` |
| `ray` | 1–N nodes / GPU | Multi-GPU actors, heterogeneous dynamic workflows, persistent Ray clusters | `arrayff[ray]` |

### Measured Performance & Parallel Efficiency (Local & Slurm HPC)

Measured on Slurm HPC dual-socket 128-core NUMA compute nodes with high-speed
RDMA fabric (1 node × 64 cores, 2 nodes × 64 cores = 128 ranks, and 4 nodes ×
32 cores = 128 ranks; Python 3.12, OpenMPI 5 + UCX, `dask-mpi`, `mpi4py`,
`worker_threads=1`) and Apple Silicon local workstations:

#### 1. Multi-Node Persistent Worker Pool Scaling (`MPIWorkerPool` vs `DaskWorkerPool`)

| Backend & Topology | 1 ms Tasks (tasks/s · eff) | 10 ms Tasks (tasks/s · eff) | 100 ms Tasks (eff) | 500 ms Tasks (eff) | 20 MB Scatter + Cache Speedup | 80 MB Scatter Wall Time |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `LocalWorkerPool` (1n, 56w, `epoll`+SHM) | 42,010 · **77.0%** | 4,611 · 82.7% | **99.5%** | **99.8%** | **172.4×** (`9.3 ms` scatter) | **0.033 s** (**308.5×**) |
| `MPIWorkerPool` (1n, 63w, UCX) | 56,891 · **90.4%** | 6,217 · **98.7%** | 86.6% | **98.2%** | **24.7×** (`36.7 ms` scatter) | **0.155 s** (**23.3×**) |
| **`MPIWorkerPool` (2n, 127w, UCX RDMA)** | **75,331 · 59.6%** | **12,488 · 98.3%** | **98.3%** | **99.95%** | **44.8×** (`0.120 s` 2-level Bcast) | **0.264 s** (**91.2×** vs flat UCX) |
| **`MPIWorkerPool` (4n, 127w, UCX RDMA)** | **63,226 · 49.9%** | **12,373 · 97.4%** | **97.5%** | **99.8%** | **109.0×** (`0.043 s` 2-level Bcast) | **0.231 s** (**109.1×** vs flat UCX) |
| `DaskWorkerPool` `use_actors=True` (2n, 126w) | 2,200 · 1.8% | 1,649 · 13.1% | **83.7%** | 93.1% | — | — |
| `DaskWorkerPool` `use_actors=True` (4n, 126w) | 2,080 · 1.7% | 1,993 · 15.8% | 65.7% | **97.9%** | — | — |
| `DaskWorkerPool` `registry` (2n, 126w) | 875 · 0.7% | 927 · 7.5% | 59.7% | 94.4% | **7.7×** (`0.583 s` scatter) | 5.911 s |
| `DaskWorkerPool` `registry` (4n, 126w) | 826 · 0.7% | 903 · 7.3% | 58.1% | 92.3% | **7.8×** (`0.776 s` scatter) | 2.602 s |

#### 2. Real Physics Workload (256-Atom Cu `MEAM` `energy_and_forces`, NumPy, ~6.1 ms/frame serial)

- **Single-node `LocalWorkerPool` (1,024 frames)**: scales from `162.8 frames/s`
  serial to `2,153 frames/s` (16w, 82.6% eff), `3,916 frames/s` (32w, 75.2% eff),
  and **`5,993 frames/s`** (64w, `0.171 s` total, 36.8× speedup).
- **Multi-node 4n × 32c (4,064 frames)**: `DaskWorkerPool` `registry` reaches
  `720 frames/s`, `DaskWorkerPool(use_actors=True)` doubles throughput to
  **`1,462 frames/s` (2.03×)**, and **`MPIWorkerPool`** reaches up to
  **`4,078–4,201 frames/s` (5.66× faster than Dask registry, 2.79× faster than
  Dask Actors)** with identical bit-exact total energies.

#### 3. Key Bottleneck Findings & Optimization Takeaways

1. **RDMA vs IPoIB TCP vs Management Ethernet (up to >10×–30× gap)**:
   Inter-node verification proved that OpenMPI 5 + UCX engages native hardware
   RDMA (`rc_verbs`) at **`9.23 µs`** one-way latency (8 B) and **`5.78 GB/s`**
   bandwidth (64 MB), versus **`20.62 µs`** (2.23× slower) and **`0.555 GB/s`**
   (**10.4× slower**) over IPoIB TCP. Always bind Dask/Dask-MPI to the
   high-speed IPoIB/RoCE interface (`--interface <iface>`) rather than
   management 1GbE (which stalls >30× slower on multi-node 20 MB transfers).
2. **OpenMPI 5 transport selection (`OMPI_MCA_pml=ucx`) & two-level hierarchical
   `MPI_Bcast` (91×–109× faster broadcast)**: On OpenMPI 5 clusters where
   `mtl/ofi` (`verbs;ofi_rxm`) takes precedence over UCX, exporting
   `OMPI_MCA_pml=ucx` avoids upstream `ofi_rxm` large-message rendezvous stalls
   while pairing inter-node `rc_verbs` RDMA with intra-node `cma/posix` shared
   memory. `MPIWorkerPool` and `MPISession` split `MPI_Bcast` automatically into
   an inter-node leader broadcast (`MPI.COMM_TYPE_SHARED`) followed by parallel
   intra-node shared-memory broadcasts, cutting 80 MB 128-rank broadcast time
   from **`24.1–25.2 s` down to `0.23–0.26 s` (91×–109× speedup)**!
3. **Direct Worker RPCs (`DaskWorkerPool(use_actors=True)`)**: Bypassing the
   central Dask scheduler cuts 32w startup by **8.0×** (`16.5 s → 2.07 s`),
   lifts 1–10 ms multi-node throughput by **2.0×–2.5×**, raises 2n 100 ms
   efficiency from **59.7% → 83.7%**, and doubles 4n MEAM throughput (**2.03×**).
4. **Adaptive chunking & zero-copy POSIX SHM**: Auto-chunking speeds up
   fine-grained `ThreadExecutor.map` by **11.8×–25×** and `ProcessExecutor`
   `executor_map` (20 MB shared array) by **42.2×–122×**; zero-copy POSIX
   `SharedArrayBundle` accelerates 80 MB `LocalWorkerPool` broadcasts by
   **158×–309×** while `epoll`/`kqueue` pushes single-node throughput to
   **81,000+ tasks/s** (macOS 4w) and **42,000+ tasks/s** (Slurm HPC 56w).
5. **BLAS/OpenMP thread pinning (14.1× penalty if unpinned)** & **cgroup CPU
   detection**: Leaving `OPENBLAS_NUM_THREADS=8` on 64 workers degrades
   throughput **14.1×** via cross-NUMA lock contention. Always export
   `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, pass
   `worker_threads=1`, and rely on `detect_available_cpus()` (which correctly
   reads 64 allocated cores on a shared 128-core Slurm node).

### Generic Slurm HPC Launch Template (`MPIWorkerPool` / `dask-mpi`)

```bash
#!/bin/bash
#SBATCH -J arrayff-hpc
#SBATCH -p <partition>
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
#SBATCH -t 01:00:00

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 1. Native RDMA MPIWorkerPool (lowest latency & highest multi-node efficiency)
export OMPI_MCA_pml=ucx
mpirun -np "$SLURM_NTASKS" python my_mpi_pool_job.py

# 2. Or Dask-MPI with high-speed interface (<iface>, e.g. IPoIB/RoCE) & use_actors=True
# mpirun -np "$SLURM_NTASKS" python my_dask_mpi_job.py --interface <iface>
```

## Limitations

- **ReaxFF**: the triple-bond switch (an integer), masses, hydrogen-bond
types and which interactions exist stay as in the initial force field
during training. Each term computes its energy and its closed-form
derivative side by side; `test_analytic_terms_match_autodiff` catches a
change made to only one of them.
- **MEAM**: `ibar=3` is checked against autodiff only, not LAMMPS.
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
pytest -q -m "not slow"   # skip JAX compilation and live LAMMPS runs
pytest -q -m slow
pytest -s src/tests-benchmark/bench_potentials.py
pytest -s src/tests-benchmark/bench_derivatives.py
python src/tests-benchmark/bench_lammps_accuracy.py          # offline table
python src/tests-benchmark/bench_lammps_accuracy.py --live   # live LAMMPS
```

The `slow` marker (set in `src/tests/conftest.py`) covers every `[jax]`
parametrisation and the tests that invoke a live LAMMPS executable. CI runs the
fast set on Python 3.12 and 3.13, the slow set separately, a minimal job with
only the hard dependencies, `ruff` and `pyright`.

Reference data:

- Every potential test file with a LAMMPS counterpart (`test_lj.py`,
  `test_pairwise.py`, `test_buck_zbl.py`, `test_eam.py`, `test_eam_fs.py`,
  `test_adp.py`, `test_sw.py`, `test_tersoff.py`, `test_vashishta.py`,
  `test_meam.py`, `test_interlayer.py`, `test_snap.py`, `test_coulomb.py`,
  `test_qeq.py`, `test_uf3.py`, `test_reaxff.py`, plus `test_lj_kim.py`)
  stores a co-located offline reference archive with the same stem in
  `src/tests/` (`test_<name>.npz`, and `test_uf3.uf3` for the synthetic NbMo
  alloy UF3 table). These offline snapshot checks run in `-m "not slow"`
  without requiring LAMMPS.
- Live LAMMPS tests (`-m slow`) automatically detect an installed LAMMPS binary
  (`LAMMPS_COMMAND`, `ASE_LAMMPSRUN_COMMAND`, `lmp_serial`, `lmp`, `lmp_mpi`,
  `lmp_stable`, `lammps`) and its compiled styles via
  `src/tests/_lammps_snapshot.py`: they run automatically when LAMMPS is
  installed and skip cleanly when it (or an optional LAMMPS package) is absent.
- `python src/tests-benchmark/bench_lammps_accuracy.py --write-snapshots`
  regenerates the offline LAMMPS snapshots in `src/tests/`.

## Layout

| Package | Contents |
|---|---|
| `arrayff.core` | dispatch, autodiff, jit, `System` (one structure or a batch), B-splines, switching functions |
| `arrayff.data` | bundled potential parameter files (`adp/`, `dispersion/`, `eam/`, `interlayer/`, `meam/`, `reaxff/`, `snap/`, `sw/`, `tersoff/`, `uf3/`, `vashishta/`) and automatic lookup (`resolve_potential`, `list_potentials`) |
| `arrayff.neighbors` | neighbour lists, mixed-PBC `MICKDTree` / `displacements_mic`, triplets/quadruplets, Verlet cache |
| `arrayff.parallel` | unified parallel engine (`serial`, `thread`, `multiprocessing`, `joblib`, optional `ray`, `dask`, `dask-mpi`, `mpi`), `WorkerPoolProtocol`, `BroadcastHandle`/`scatter`, `MethodCacheSpec`, `isolate_ase_mpi`, thread pinning, `ReorderBuffer`, POSIX `SharedArrayBundle` |
| `arrayff.models` | potentials, charge models, external adapters (`NequIP`, `ExternalASEPotential`), registry, composites |
| `arrayff.engine` | derivative method, compilation, stress |
| `arrayff.io` | file formats (EAM/EAM-FS, ADP, SW, Tersoff, Vashishta, MEAM, KC/ILP, SNAP, UF2/UF3, ReaxFF; readers and writers) and `export` |
| `arrayff.interfaces` | `ArrayFFCalculator` (ASE), `TorchModel` (PyTorch) |
| `arrayff.train` | training engine (`Trainer`, EMA, LR schedulers, MSE/MAE/Huber & dynamic loss schedules, fine-tuning via `init_from`) |
| `arrayff.cli` | the `arrayff train` / `eval` / `export` / `mc` command line (TOML, YAML and JSON configs) |
| `arrayff.mc` | Monte Carlo samplers, moves, local energy updates |
| `arrayff.optimize` | ASE optimization, NEB and dimer helpers |
