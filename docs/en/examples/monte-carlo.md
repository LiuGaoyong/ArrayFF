# Monte Carlo Workflows

All samplers in `arrayff.mc` subclass `ase.optimize.optimize.Dynamics`, so
`run()`, `irun()`, `attach()`, `trajectory=`, and `logfile=` behave identically
to `ase.md`.

## 1. Canonical NVT, NPT & NVE Sampling

```python
from ase.build import bulk
from arrayff.mc import NPT, NVE, NVT

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# Canonical NVT (automatically accelerates single-atom moves with LocalEnergy)
nvt = NVT(atoms.copy(), "emt", temperature=300.0, max_step=0.05, rng=0)
res_nvt = nvt.run(steps=2000, n_equil=500)
print(f"NVT <E> = {res_nvt.mean_energy:.4f} eV, acc = {res_nvt.acceptance}")

# Isothermal-isobaric NPT (displacement + isotropic volume moves)
npt = NPT(atoms.copy(), "emt", temperature=300.0, pressure=0.0, rng=1)
res_npt = npt.run(steps=2000, n_equil=500)
print(f"NPT <V> = {res_npt.volumes.mean():.2f} A^3")

# Microcanonical NVE (Creutz demon)
nve = NVE(atoms.copy(), "emt", demon_energy=0.1, rng=2)
res_nve = nve.run(steps=1000)
```

## 2. Alloy Chemical Ordering with `DisplacementMove` + `SwapMove`

Combine spherical displacements with composition-preserving species swaps (with
exact Hastings factors and optional `FixAtoms` protection):

```python
import numpy as np
from ase.build import bulk
from arrayff.mc import DisplacementMove, NVT, SwapMove

alloy = bulk("Cu", "fcc", a=3.65, cubic=True).repeat((2, 2, 2))
symbols = np.array(alloy.get_chemical_symbols())
symbols[::2] = "Ni"
alloy.set_chemical_symbols(symbols.tolist())

moves = [
    DisplacementMove(max_step=0.05, shape="sphere", weight=0.7),
    SwapMove(distinct_species=True, weight=0.3),
]
mc = NVT(alloy, "emt", temperature=600.0, moves=moves, rng=7)
res = mc.run(steps=3000, n_equil=500)
print("Acceptance:", res.acceptance)
```

## 3. Surface Grand Canonical Monte Carlo (GCMC)

Insert and delete adsorbates inside a restricted vertical exchange window
`z_bounds` while keeping substrate atoms frozen via `ase.constraints.FixAtoms`:

```python
from ase.build import fcc111
from ase.constraints import FixAtoms
from arrayff.mc import DisplacementMove, GrandCanonical, InsertDeleteMove

slab = fcc111("Cu", size=(3, 3, 4), vacuum=8.0)
z_top = slab.positions[:, 2].max()
# Protect bottom substrate layers from displacement or deletion
slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < z_top - 0.5))

gcmc = GrandCanonical(
    slab,
    "emt",
    temperature=500.0,
    chemical_potential=-3.2,
    elements=[29],
    moves=[
        DisplacementMove(max_step=0.08, weight=0.5),
        InsertDeleteMove(
            elements=[29],
            chemical_potential=-3.2,
            z_bounds=(z_top + 1.0, z_top + 5.0),
            weight=0.5,
        ),
    ],
    rng=12,
)
res = gcmc.run(steps=1000, n_equil=200)
print("Final atom count:", len(slab), "Mean N:", res.n_atoms.mean())
```

## 4. Force-Bias (fbMC) & Time-Stamped MC (tfMC)

Accelerate diffusive barriers with collective force-biased steps and track
physical elapsed time with Mees *et al.* (2012) `TimeStampedMove`:

```python
from ase import units
from ase.build import bulk
from arrayff.mc import ForceBiasMove, NVT, TimeStampedMove

cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# Uniform or Metropolis-corrected force-bias MC
fb = NVT(
    cu.copy(),
    "emt",
    temperature=600.0,
    moves=[ForceBiasMove(delta=0.06, lambda_=0.5, acceptance="metropolis")],
    rng=3,
).run(steps=500)

# Time-stamped force-bias MC (tfMC); tf.time is in ASE time units (~10.1805 fs)
tf = NVT(
    cu.copy(),
    "emt",
    temperature=600.0,
    moves=[TimeStampedMove(delta=0.06)],
    rng=4,
).run(steps=500)
time_ps = tf.time[-1] / (1000.0 * units.fs)
print(f"Simulated tfMC time = {time_ps:.4f} ps ({tf.time[-1]:.4f} ASE time units)")
```

## 5. Using Arbitrary External ASE Calculators

Any ASE `Calculator` passed to `NVT` / `NPT` / `GrandCanonical` is wrapped
automatically by `ExternalASEPotential` (keeping a detached work buffer so
internal calculator caches remain intact):

```python
from ase.calculators.emt import EMT as ASE_EMT
from arrayff.mc import NVT

mc = NVT(cu.copy(), ASE_EMT(), temperature=300.0, max_step=0.04, rng=0)
res = mc.run(steps=200)
```
