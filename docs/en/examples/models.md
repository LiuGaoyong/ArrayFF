# Potential Models Examples

ArrayFF offers a single uniform interface across 26 registered classical,
reactive, interlayer, dispersion, electrostatic, tabulated/hybrid, and
machine-learned potentials.

## 1. Bundled Parameter Library & File-Based Potentials

File-based potentials automatically resolve bundled parameter files shipped
under `arrayff.data` (or accept any local file path):

```python
from ase.build import bulk
from arrayff.data import list_potentials, resolve_potential
from arrayff.models import MEAM, StillingerWeber, Tersoff

# List bundled parameter files for a family
print("MEAM files:", list_potentials("meam"))

cu = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))

# 1NN MEAM Cu (resolved from arrayff.data/meam/)
meam = MEAM(
    resolve_potential("library.meam", "meam"),
    resolve_potential("Cu.meam", "meam"),
    ("Cu",),
    backend="numpy",
)
res = meam.evaluate(cu, properties=("energy", "forces", "stress"))
print("MEAM Cu E (eV):", res["energy"])

# Stillinger-Weber & Tersoff Si
sw = StillingerWeber(resolve_potential("Si.sw", "sw"), backend="numpy")
tersoff = Tersoff(resolve_potential("SiC.tersoff", "tersoff"), backend="numpy")
print("SW Si E:", sw.energy(si), "Tersoff Si E:", tersoff.energy(si))
```

## 2. Switching Array Backends, JIT & Derivative Methods

```python
from ase.build import bulk
from arrayff.models import EMT, LennardJones

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# Explicit NumPy (zero compile overhead, ideal for one-off calls)
emt_np = EMT(backend="numpy")
e_np, f_np = emt_np.energy_and_forces(atoms)

# Compiled JAX+JIT (ideal for long MD / relaxations; requires arrayff[jax])
# emt_jax = EMT(backend="jax", jit=True)

# Analytic forces (or method="autodiff" with arrayff[autograd] / torch / jax)
lj = LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032, backend="numpy")
e_ana, f_ana = lj.energy_and_forces(atoms, method="analytic")
print(f"EMT E = {e_np:.4f} eV, LJ E = {e_ana:.4f} eV")
```

## 3. Additive Composites: Dispersion (`DFT-D3`) & Charge Equilibration (`QEq` / `PQEq`)

```python
from ase.build import molecule
from arrayff import ArrayFFCalculator
from arrayff.models import DFTD3, LennardJones
from arrayff.models.electrostatics import PQEq, QEq

water = molecule("H2O")
water.center(vacuum=6.0)

# Option A: Python operator composition
qeq = QEq(chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0}, shielding=1.0, backend="numpy")
d3 = DFTD3(functional="pbe", damping="bj", backend="numpy")
lj = LennardJones(cutoff=8.0, sigma=3.16, epsilon=0.0067, backend="numpy")
composite = lj + qeq + d3
res = composite.evaluate(water, properties=("energy", "forces", "charges"))
print("Composite E:", res["energy"], "Charges:", res["charges"])

# Option B: Spec string + ASE Calculator (accepts canonical names or aliases)
water.calc = ArrayFFCalculator(
    "lj+qeq+d3",
    lj={"sigma": 3.16, "epsilon": 0.0067, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    dftd3={"functional": "pbe", "damping": "bj"},
    backend="numpy",
)
print("ASE E:", water.get_potential_energy())

# Option C: Polarizable Charge Equilibration (PQEq) with 103-element universal preset
pqeq = PQEq(preset="universal", backend="numpy")
pq_res = pqeq.evaluate(
    water, properties=("energy", "forces", "charges", "shell_displacements")
)
print("PQEq E:", pq_res["energy"])
```

## 4. ReaxFF & `element_map`

```python
from ase.build import bulk, molecule
from arrayff.data import resolve_potential
from arrayff.models import EAM, ReaxFF

ethanol = molecule("CH3CH2OH")
ethanol.center(vacuum=6.0)

reax = ReaxFF(
    resolve_potential("ffield.reax.cho", "reaxff"),
    charges="qeq",
    backend="numpy",
)
e, f = reax.energy_and_forces(ethanol)
print(f"ReaxFF ethanol: E = {e:.4f} eV, max|F| = {abs(f).max():.4f} eV/A")

# Map a potential file's species ("Cu") onto another species in Atoms ("Ag")
ag = bulk("Ag", "fcc", a=4.09, cubic=True)
eam_mapped = EAM(
    resolve_potential("Cu_zhou.eam.alloy", "eam"),
    element_map={"Cu": "Ag"},
    backend="numpy",
)
print("Remapped EAM energy (eV):", eam_mapped.energy(ag))
```

## 5. Batched Evaluation, Closed-Form `ridge_fit` & Differentiable Training

```python
from ase.build import bulk
from arrayff.models import EMT

frames = [bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)) for _ in range(4)]
for idx, atoms in enumerate(frames):
    atoms.rattle(stdev=0.02, seed=idx)

batch_out = EMT(backend="numpy").evaluate_batch(
    frames, properties=("energy", "forces", "stress")
)
print("Energies shape:", batch_out["energy"].shape)   # (4,)
print("Forces shape:", batch_out["forces"].shape)     # (4 * 32, 3)
print("Stress shape:", batch_out["stress"].shape)     # (4, 3, 3)
```

End-to-end parameter fitting with `TorchModel` (requires `arrayff[torch]`):

```python
import torch
from ase.build import molecule
from arrayff import TorchModel

frames_h2o = []
for seed in range(4):
    w = molecule("H2O")
    w.center(vacuum=6.0)
    w.rattle(stdev=0.03, seed=seed)
    frames_h2o.append(w)

target_energies = torch.zeros(len(frames_h2o), dtype=torch.float64)

model = TorchModel(
    "lj+qeq",
    species=[8, 1],
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
out = model(frames_h2o)  # dict with differentiable energy & forces
loss = ((out["energy"] - target_energies) ** 2).mean()
loss.backward()
optimizer.step()

# Convert trained weights directly back to a standalone ASE calculator
calc = model.to_calculator()
```

See [Training & Parameter Export](../user-guide/training.md) for `UF3` / `SNAP`
closed-form `ridge_fit`, `torch.compile`, and LAMMPS parameter export.
