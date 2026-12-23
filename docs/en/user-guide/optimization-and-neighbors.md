# Optimization & Mixed-PBC Geometry

ArrayFF ships two tightly integrated utility layers built on top of ASE and
SciPy:

- **`arrayff.optimize`**: structured wrappers for geometry relaxation,
  Nudged Elastic Band (NEB) transition-state searches, dimer saddle-point
  optimization, and harmonic vibrational analysis.
- **`arrayff.neighbors`**: a unified mixed-PBC (0D, 1D, 2D slabs, 3D crystals)
  minimum-image geometry and spatial query layer (`MICKDTree`,
  `displacements_mic`, `mic_pairs_within`, `mic_self_pairs_within`,
  `aabb_mic_candidates`, `complete_cell`).

## 1. Geometry Relaxation, NEB, Dimer & Vibrations (`arrayff.optimize`)

Every helper accepts `calc: CalculatorLike | None` — an ASE `Calculator`, a
potential spec string (such as `"emt"` or `"lj+d3"`), a zero-argument
calculator factory, or `None` (using an already attached calculator).

### Structure Relaxation (`call_optimization`)

`call_optimization` drives any supported ASE optimizer (`LBFGS`, `BFGS`,
`FIRE`, `GPMin`, `MDMin`, etc.; broken `ODE12r` is excluded) through `irun`
and returns an `OptimizationResult(lst, converged)` with `.latest` pointing to
the final relaxed structure:

```python
from ase.build import bulk
from arrayff.optimize import call_optimization

cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
cu.rattle(stdev=0.04, seed=0)

# record_trajectory=False skips per-step Atoms.copy() when only .latest is needed
res = call_optimization(
    cu,
    "emt",
    method="LBFGS",
    fmax=0.01,
    max_steps=200,
    logfile=None,
    trajectory=None,
    record_trajectory=True,
)
print("Converged:", res.converged, "Steps recorded:", len(res.lst))
print("Final energy (eV):", res.latest.get_potential_energy())
```

### Transition-State Search (`call_neb`, `call_dimer`) & Vibrations (`call_vib`)

- **`call_neb(atoms, calc, final_atoms, ...)`**: interpolates images (`"idpp"`
  or `"linear"`), runs climbing-image NEB (`DyNEB` by default with
  `method4spring="improvedtangent"`, evaluating fixed endpoints cleanly), and
  returns `NEBResult(lst, converged, nimages)` where `.latest` returns the
  final band of images.
- **`call_dimer(atoms, calc, ...)`** / **`call_dimer_displace(...)`**:
  searches for first-order saddle points via ASE's dimer method using `irun`,
  automatically parsing `FixAtoms` constraints into the movable atom mask when
  `parse_mask_from_atoms=True` and returning `DimerResult`.
- **`call_vib(atoms, calc, ignore_fqmin=10.0)`**: computes harmonic vibrational
  frequencies (cm⁻¹) and normal modes inside an isolated temporary directory
  (leaving no stray `vib.*.pckl` files on disk).

```python
from ase.build import molecule
from arrayff.optimize import call_optimization, call_vib

h2 = molecule("H2")
h2.center(vacuum=5.0)
opt = call_optimization(h2, "emt", fmax=1e-4, logfile=None)
freqs_cm, modes = call_vib(opt.latest, "emt")
print("Frequencies (cm^-1):", freqs_cm)
```

## 2. Mixed-PBC Spatial Geometry (`arrayff.neighbors`)

Surface catalysis slabs (2D PBC `[True, True, False]`), nanowires (1D PBC),
clusters (0D PBC), and skewed triclinic crystals all work seamlessly through
`arrayff.neighbors`:

- **`complete_cell(cell, pbc)`**: completes degenerate or zero non-periodic
  cell vectors with orthonormal vectors so fractional coordinates and MIC
  reduction remain well-conditioned even on tilted mixed-PBC slabs.
- **`displacements_mic(vectors, cell, pbc)`**: exact minimum-image
  displacements using an orthorhombic fast path and cached Minkowski reduction
  for triclinic cells.
- **`MICKDTree` (`PeriodicImageTree`)**: builds a periodic-image `cKDTree`
  only along periodic axes, supporting exact cutoff radius queries
  (`query_points` for closest MIC pairs and `query_all_images` for all periodic
  image pairs within `cutoff`) under arbitrary mixed PBC.
- **`mic_pairs_within`** & **`mic_self_pairs_within`**: vectorized pair
  discovery within a cutoff (`mic_pairs_within(p1, p2, ...)` for cross-set
  queries including zero-distance overlaps, `mic_self_pairs_within(p, ...)` for
  same-set pairs with chunked memory control).
- **`aabb_mic_candidates`**: fast axis-aligned bounding-box pre-filter for
  candidate spatial overlaps across periodic boundaries.
- **`distance_pairs(quantities, p1, p2=None, cell=None, cutoff=...)`** &
  **`neighbor_list(quantities, a, cutoff)`**: array-level (`distance_pairs`)
  and `ase.Atoms`-level (`neighbor_list`) neighbor builders with native
  mixed-PBC support.

```python
import numpy as np
from ase.build import fcc111
from arrayff.neighbors import (
    MICKDTree,
    displacements_mic,
    mic_self_pairs_within,
)

slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)  # pbc = [True, True, False]
pos = slab.positions
cell = slab.cell.array
pbc = slab.pbc

# Exact pairwise MIC distances within 2.8 A on a 2D periodic slab
i, j, dists = mic_self_pairs_within(pos, cell, pbc, cutoff=2.8)
print(f"Found {len(i)} nearest-neighbor pairs; min d = {dists.min():.3f} A")

# Reusable MICKDTree for repeated spatial queries around adsorbate sites
tree = MICKDTree(pos, cell, pbc, cutoff=3.0)
probe = np.array([[pos[0, 0], pos[0, 1], pos[:, 2].max() + 1.8]])
q_idx, hit_idx, hit_dist = tree.query_points(probe, cutoff=3.0)
print("Neighbors near probe:", hit_idx, "distances:", np.round(hit_dist, 3))

# Minimum-image displacement vectors
raw_vec = pos[j[:5]] - pos[i[:5]]
mic_vec = displacements_mic(raw_vec, cell, pbc)
print("Max |MIC vec|:", np.linalg.norm(mic_vec, axis=1).max())
```

See [Optimization, Data & I/O API](../api/optimize-and-data.md) and
[Neighbors, Training & CLI API](../api/neighbors-and-train.md) for full
signatures.
