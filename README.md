# ArrayFF

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![Pypi version](https://img.shields.io/pypi/v/arrayff)](https://pypi.org/project/arrayff/)
[![PyPI Downloads](https://static.pepy.tech/badge/arrayff)](https://pepy.tech/projects/arrayff)

The Force Field Library Based on Multiple Array Backends like NumPy, PyTorch
and JAX.

Kernels are written once with [`autoray`](https://github.com/jcmgray/autoray),
so the backend is chosen by the arrays you pass in. Structural I/O uses
`ase.Atoms` throughout.

The only required array backends are NumPy and
[`autograd`](https://github.com/HIPS/autograd) (for NumPy autodiff); PyTorch and
JAX are optional extras.

## Install

```bash
uv pip install -e .
uv pip install -e ".[torch]"     # optional PyTorch backend + nn wrappers
uv pip install -e ".[jax]"       # optional JAX backend
uv pip install -e ".[sklearn]"   # scikit-learn neighbour builder
uv pip install -e ".[builders]"  # sklearn / vesin / matscipy / pymatgen neighbours
```

The hard dependencies are NumPy, SciPy (>= 1.6), ASE, autoray and autograd.

## Quick start

```python
from ase.build import bulk
from arrayff.potentials import EMT, EMTCalculator

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

calc = EMT()  # numpy backend + autograd for forces
energy, forces = calc.energy_and_forces(atoms, method="analytic")

atoms.calc = EMTCalculator()  # ASE calculator interface
energy = atoms.get_potential_energy()
```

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
calc.energy_and_forces(atoms, method="analytic")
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
`shielded_cutoff`, which is approximate, so prefer `kernel="gaussian"` for
periodic systems. Mixed boundary conditions are not supported.

## Training (optional)

```python
from arrayff.potentials import LJTorch

model = LJTorch(species=[18])  # epsilon/sigma trainable
loss = (model(atoms) - target_energy) ** 2
loss.backward()
```

## Tests and benchmarks

```bash
pytest -q
pytest -s src/tests-benchmark/bench_potentials.py
pytest -s src/tests-benchmark/bench_derivatives.py
```

The benchmark tables compare analytic vs autodiff forces/stress and
`jit=False/True` across backends.

## Status

| Potential | State |
|---|---|
| Lennard-Jones (OpenKIM universal shifted) | implemented |
| Lennard-Jones 9-3, Morse | implemented |
| EMT (matches `ase.calculators.emt`, including `asap_cutoff`) | implemented |
| EAM (setfl tables, matches `ase.calculators.eam`) | implemented |
| QEq (shielded/Gaussian kernels, Ewald for periodic cells, frozen/relaxed response) | implemented |
| Additive composites (`LJ + QEq`, ...) | implemented |
| MEAM, UF3, EEM, PQEq | declared placeholders |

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
| `QEq` (shielded / Gaussian, cluster / periodic) | yes | yes | yes | yes, envelope theorem | yes, frozen or relaxed charges | - |
| `CompositePotential` | yes | yes | yes | sum of components | sum of components | - |

- `method="analytic"` (default) uses closed-form derivatives. For QEq, the
  analytic forces and stress equal the relaxed-charge result to solver
  accuracy, because the charge-response term vanishes at the QEq minimum.
- `method="autodiff"` uses autograd for NumPy, `torch.func` for PyTorch and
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
| NumPy | eager (autoray's lazy compiler lacks `logical_and`; falls back with a warning) | eager | eager |
| PyTorch | compiled (`torch.jit.trace`) | compiled energy kernel, then `torch.autograd` | eager |
| JAX | compiled (`jax.jit`) | compiled `value_and_grad` | eager |

For QEq, `jit` applies to the analytic path only.
