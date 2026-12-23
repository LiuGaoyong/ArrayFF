# Quick Start

This page walks through ArrayFF's core workflows: evaluating potentials across
array backends, running Monte Carlo simulations, relaxing structures with
`arrayff.optimize`, and scaling throughput with `arrayff.parallel`.

## 1. Evaluate a Potential (Direct API or ASE Calculator)

```python
from ase.build import bulk
from arrayff import ArrayFFCalculator, build_potential

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# backend="auto" prefers JAX+JIT > PyTorch+JIT > NumPy
pot = build_potential("emt")
energy, forces = pot.energy_and_forces(atoms)
per_atom = pot.energies(atoms)

# Drop-in ASE Calculator
atoms.calc = ArrayFFCalculator("emt", backend="numpy")
print("E (eV):", atoms.get_potential_energy())
print("Max |F| (eV/A):", abs(atoms.get_forces()).max())
```

## 2. Compose Additive Potentials

Combine short-range, dispersion, and charge-equilibration models with `+` or
string specs:

```python
from ase.build import molecule
from arrayff import build_potential

water = molecule("H2O")
water.center(vacuum=6.0)

calc = build_potential(
    "lj+qeq+d3",
    lj={"sigma": 3.16, "epsilon": 0.0067, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    dftd3={"functional": "pbe", "damping": "bj"},
    backend="numpy",
)
res = calc.evaluate(water, properties=("energy", "forces", "charges"))
print("E (eV):", res["energy"], "Charges:", res["charges"])
```

You can also compose models in Python directly using `+` (for example,
`LennardJones(...) + QEq(...)` or `ReaxFF(...) + DFTD3(functional="pbe")`).

## 3. Run Monte Carlo Sampling

`arrayff.mc` samplers follow the `ase.md` / `Dynamics` interface:

```python
from ase.build import bulk
from arrayff.mc import NVT

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
mc = NVT(atoms, "emt", temperature=300.0, max_step=0.05, rng=42)
result = mc.run(steps=2000, n_equil=500)
print(f"Mean E = {result.mean_energy:.4f} eV, acc = {result.acceptance}")
```

## 4. Relax Structures & Query Mixed-PBC Neighbors

```python
from ase.build import fcc111
from arrayff.neighbors import mic_self_pairs_within
from arrayff.optimize import call_optimization

slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
slab.rattle(stdev=0.05, seed=0)

opt = call_optimization(slab, "emt", method="LBFGS", fmax=0.01, logfile=None)
pairs = mic_self_pairs_within(
    opt.latest.positions, opt.latest.cell.array, opt.latest.pbc, cutoff=2.8
)
print(f"Converged={opt.converged}, nearest pairs={len(pairs[0])}")
```

See [Optimization & Mixed-PBC Geometry](../user-guide/optimization-and-neighbors.md)
for NEB, dimer saddle-point searches, vibrational frequencies, and `MICKDTree`.

## 5. Parallelize Across Cores or HPC Nodes

```python
from ase.build import bulk
from arrayff.parallel import LocalWorkerPool, iter_ordered_pool

class EMTWorker:
    def __init__(self, slot: int) -> None:
        from arrayff.models import EMT
        self._emt = EMT(backend="numpy")

    def eval_energy(self, positions, cell, numbers) -> float:
        from ase import Atoms
        atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
        return float(self._emt.energy(atoms))

cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
tasks = [(cu.positions.copy(), cu.cell.array.copy(), cu.numbers.copy()) for _ in range(64)]

with LocalWorkerPool(EMTWorker, size=4, worker_threads=1) as pool:
    energies = list(
        iter_ordered_pool(pool, "eval_energy", tasks, args_fn=lambda t: t)
    )
print(f"Evaluated {len(energies)} frames; E0 = {energies[0]:.4f} eV")
```

To scale the exact same worker class to hundreds of cores across Slurm HPC
nodes over native RDMA, swap `LocalWorkerPool` for `MPIWorkerPoolSession` or
`DaskWorkerPool(use_mpi=True)`. See [Parallel & Slurm HPC](../examples/parallel-hpc.md).
