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
uv pip install -e ".[reaxff]"    # NumPy autodiff for ReaxFF (autodiff only)
```

The hard dependencies are NumPy, SciPy (>= 1.6) and ASE. Without autograd
every NumPy feature works except `method="autodiff"`; torch/JAX arrays and
`jit=True` on those backends need autoray (pulled in by the `torch`/`jax`
extras). A missing optional dependency raises `MissingBackendError` with the
install command.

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

`build_potential` and `ArrayFFCalculator` take a name or a sum of names.
Options shared by every component (`backend`, `dtype`, `device`, `jit`,
`method`, `builder`, `skin`, `max_neighbors`) are passed directly; options of
one component go in a dict named after it:

```python
atoms.calc = ArrayFFCalculator(
    "lj+qeq",
    lj={"sigma": 3.405, "epsilon": 0.01032, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    backend="torch",
)
```

Several structures can be evaluated in one call.
`EMT().evaluate_batch([atoms_a, atoms_b])` returns `energy` with shape
`(B,)`, `forces` with shape `(N, 3)` and `stress` with shape `(B, 3, 3)`.

Backends are selected at construction:

```python
calc = EMT(backend="torch")  # or "jax"
calc = EMT(backend="jax", jit=True)
calc = EMT(backend="torch", dtype=torch.float32, device="cuda")
```

Neighbour tables are built with `scipy.spatial.KDTree` (`builder="scipy"`,
default). `sklearn` (scikit-learn `NearestNeighbors`, optional extra),
`vesin`, `matscipy`, `pymatgen` and `ase_kdtree` are alternatives.
They are built with `cutoff + skin` and reused until an atom has moved more
than `skin / 2`; the default `skin=0.5` Angstrom suits MD and relaxations, and
`skin=0.0` rebuilds whenever the positions change.

`LennardJones()` without arguments uses the OpenKIM universal shifted
parameters (118 elements, cutoff `4*sigma` per pair, Lorentz-Berthelot
mixing: arithmetic `r0`/cutoff and geometric `epsilon`). The neighbour
table only reaches the largest cutoff of the elements actually present.

Each potential exposes analytic and autodiff forces/stress:

```python
from arrayff.potentials import LennardJones

calc = LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032)
calc.energy_and_forces(atoms)  # method="auto": analytic when the model has it
calc.energy_and_forces(atoms, method="autodiff")
calc.stress(atoms, method="analytic")
```

`jit=True` compiles the array-level kernel with `autoray.autojit` (JAX and
PyTorch only; NumPy runs eagerly). See
[Backend and derivative support](#backend-and-derivative-support).

## Charge equilibration and composite potentials

```python
from arrayff.electrostatics import QEq

qeq = QEq(chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0}, shielding=1.0)
charges = qeq.charges(atoms)  # sum == total charge

# additive composite: energy/forces/stress add, charges come from QEq
composite = LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032) + qeq
energy, forces = composite.energy_and_forces(atoms)
```

QEq supports `charge_response="frozen"` (Hellmann-Feynman, default) and
`"relaxed"` (differentiate through the charge solve).

Two pair kernels are available: `kernel="shielded"` (default,
`1/sqrt(r^2 + lambda^2)`) and `kernel="gaussian"` (`erf(r/lambda)/r`,
Gaussian charge clouds). Fully periodic cells are summed with Ewald
(`ewald_accuracy`, `ewald_cutoff`). With the Gaussian kernel this is exact to
`ewald_accuracy`; the shielded kernel's `r^-3` remainder is truncated at
`shielded_cutoff`, which is approximate (QEq emits an `AccuracyWarning`), so
prefer `kernel="gaussian"` for periodic systems. The real-space sum uses a
neighbour list, so memory grows linearly with the number of atoms (the
`N x N` QEq matrix itself is dense). Mixed boundary conditions are not
supported.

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
trains them); components without them (ReaxFF) are differentiated with
respect to one positions leaf shared by the batch. All modules follow
`module.to(device, dtype)`.

UF2/UF3 coefficients can also be fitted in closed form:

```python
from arrayff.models.uf import UF3
from arrayff.models.uf.fit import ridge_fit, template

start = UF3(template(["Nb"], 0.001, 8.0, 24, r_cut_3b=4.0, n_intervals_3b=8))
model = ridge_fit(start, structures, energies, forces, stresses, alpha=1e-8)
```

## Tests and benchmarks

```bash
pytest -q
pytest -s src/tests-benchmark/bench_potentials.py
pytest -s src/tests-benchmark/bench_derivatives.py
```

The benchmark tables compare analytic vs autodiff forces/stress and
`jit=False/True` across backends.

## Layout

| Package | Contents |
|---|---|
| `arrayff.core` | dispatch, autodiff, jit, `System` (one structure or a batch) |
| `arrayff.neighbors` | neighbour lists, Verlet cache |
| `arrayff.models` | potentials and charge models |
| `arrayff.engine` | derivative method, compilation, stress |
| `arrayff.io` | file formats (EAM setfl, UF3 `.uf3`/JSON, ReaxFF `ffield`) |
| `arrayff.interfaces` | `ArrayFFCalculator` (ASE), `TorchModel` (PyTorch) |
| `arrayff.optimize` | ASE optimization, NEB and dimer helpers |

`arrayff.potentials`, `arrayff.electrostatics` and `arrayff.utils` still
import, and warn that they moved.

## Status

| Potential | State |
|---|---|
| Lennard-Jones (OpenKIM universal shifted), per-atom energies | implemented |
| Lennard-Jones 9-3, Morse, per-atom energies | implemented |
| EMT (matches `ase.calculators.emt`, including `asap_cutoff`), per-atom energies | implemented |
| EAM (setfl tables, cubic-spline interpolation as in `ase.calculators.eam`, continuous forces), per-atom energies | implemented |
| QEq / EEM (point, Gaussian, shielded or ReaxFF kernel; direct or Ewald solver; frozen/relaxed response) | implemented |
| UF2 / UF3 (LAMMPS `.uf3` files, matches `pair_style uf3`; ridge fitting) | implemented |
| ReaxFF (LAMMPS `ffield`, matches `pair_style reaxff` + `fix qeq/reaxff` term by term) | implemented |
| Additive composites (`"lj+qeq"`, `"reaxff+qeq"`, ...) | implemented |
| MEAM, PQEq | declared placeholders |

## Backend and derivative support

Every implemented model runs on all three backends and provides energy,
forces and (for fully periodic cells) stress through both derivative paths.
Each combination below was checked against the NumPy analytic result.

| Model | NumPy | PyTorch | JAX | Analytic forces/stress | Autodiff forces/stress | Trainable torch module |
|---|---|---|---|---|---|---|
| `LennardJones` (KIM or explicit sigma/epsilon) | yes | yes | yes | yes | yes | `LJTorch` |
| `LJ93` | yes | yes | yes | yes | yes | `LJ93Torch` |
| `Morse` | yes | yes | yes | yes | yes | `MorseTorch` |
| `EMT` | yes | yes | yes | yes | yes | `EMTTorch` |
| `EAM` | yes | yes | yes | yes | yes | `EAMTorch` |
| `QEq` / `EEM` (cluster / periodic) | yes | yes | yes | yes, envelope theorem | yes, frozen or relaxed charges | `QEqTorch` / `EEMTorch` |
| `UF2` / `UF3` | yes | yes | yes | yes | yes | `UF2Torch` / `UF3Torch` |
| `ReaxFF` | yes | yes | yes | - | yes | `ReaxFFTorch` |
| `CompositePotential` | yes | yes | yes | sum of components | sum of components | - |

- `method="auto"` (default) uses closed-form derivatives when the model
  provides them, and automatic differentiation otherwise. `method="analytic"`
  is the closed-form path and raises `ScopeError` when the model has none.
  For QEq, the
  analytic forces and stress equal the relaxed-charge result to solver
  accuracy, because the charge-response term vanishes at the QEq minimum.
- `method="autodiff"` uses autograd for NumPy (optional extra
  `arrayff[autograd]`), `torch.func` for PyTorch and
  `jax.grad` for JAX. Stress is the derivative with respect to a homogeneous
  strain.
- `method="finite-difference"` is a diagnostic: forces stay analytic and only
  the stress is obtained by central differences.
- `float32` and accelerators (`dtype=`, `device=`) are supported on PyTorch;
  CPU and Apple MPS are tested.

`jit=True` compiles the following paths; everything else runs eagerly and
gives the same numbers:

| Backend | Analytic | Autodiff energy+forces | Autodiff stress |
|---|---|---|---|
| NumPy | eager (`jit` is ignored silently) | eager | eager |
| PyTorch | compiled (`torch.jit.trace`) | compiled energy kernel, then `torch.autograd` | eager |
| JAX | compiled (`jax.jit`) | compiled `value_and_grad` | eager |

For QEq, `jit` applies to the analytic path only.
