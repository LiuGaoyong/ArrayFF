# Architecture & Multi-Backend Dispatch

ArrayFF separates **physics**, **array execution**, **neighbor construction**,
and **parallel orchestration** into clean layers so every native potential
works identically across NumPy, PyTorch, and JAX.

```mermaid
flowchart TB
    A["ASE Atoms / Trajectories"] --> B["ArrayFFCalculator / Potential / TorchModel"]
    B --> C["Evaluator (method: auto | analytic | autodiff | fd, jit)"]
    C --> D["NeighborCache & Mixed-PBC MICKDTree (vesin / scipy / matscipy)"]
    C --> E["Array Kernel Dispatch (arrayff.core.do / autoray)"]
    E --> F1["NumPy (+ autograd)"]
    E --> F2["PyTorch (+ torch.compile / GPU)"]
    E --> F3["JAX (+ jax.jit XLA)"]
    B --> G["arrayff.parallel (Local / Joblib / MPI RDMA / Dask-MPI / Ray)"]
```

## Pure Array Kernels

Every `Potential` kernel implements `total_energy` (or `per_atom_energy`) and
optional closed-form `analytic` derivatives exclusively through `arrayff.core.do`
rather than hardcoding `np.*` or `torch.*` calls (verified automatically by
`src/tests/test_purity.py`):

- Plain NumPy arrays hit a flat cached dispatch table that bypasses `autoray`
  lookup overhead, while eager PyTorch uses direct `torch.*` and `index_add_`
  fast paths.
- PyTorch and JAX inputs route through `autoray`, enabling GPU/MPS execution
  (`device="cuda"` / `"mps"`), `torch.compile`, and `jax.jit`.
- Active-edge compaction (`active_indices`) drops Verlet-skin pairs before
  radial/angular math on eager NumPy and eager PyTorch while preserving static
  shapes under JAX, `autograd`, `torch.func`, and `torch.compile`.

## Default Backend Selection (`backend="auto"`)

| Installed Stack | Default `backend="auto"` Choice | Default `jit` |
| --- | --- | --- |
| `jax` + `autoray` | `jax` (float64 enabled) | `True` (for `_auto_jit=True` models) |
| `torch` + `autoray` (or `device="cuda"` / `"mps"`) | `torch` | `True` (for `_auto_jit=True` models) |
| Hard dependencies only (`numpy`) | `numpy` | `False` (eager) |

23 of 26 registered specs have `_auto_jit=True` (`PQEq`, `NequIP`, `hybrid`,
and `ExternalASEPotential` set `_auto_jit=False`). Pass `backend="numpy"`
explicitly for short scripts or worker pools evaluating heterogeneous
structures where JIT compilation latency outweighs execution time.

## Derivative Methods & `jit=True` Support

- **`method="auto"`** (default): uses closed-form analytic forces/stress when
  available and falls back to automatic differentiation otherwise.
- **`method="analytic"`**: enforces closed-form derivatives and raises
  `ScopeError` if unavailable.
- **`method="autodiff"`**: uses `autograd` on NumPy (`arrayff[autograd]`),
  `torch.func` on PyTorch, and `jax.grad` on JAX. When both forces and stress
  are requested, a single reverse pass over positions and homogeneous strain
  produces both.
- **`method="finite-difference"`**: diagnostic mode keeping analytic forces and
  evaluating stress by central differences.

| Backend | Analytic | Autodiff energy + forces | Autodiff stress |
| --- | --- | --- | --- |
| NumPy | eager (`jit` ignored) | eager | eager |
| PyTorch | compiled (`torch.jit.trace`) | compiled energy + `torch.autograd` | compiled with forces (one pass), eager alone |
| JAX | compiled (`jax.jit`) | compiled `value_and_grad` | compiled with forces (one pass), eager alone |

For `QEq`/`EEM` on JAX, `jit=True` supports both dense and Krylov
(`cg`/`minres`, via `jax.lax.custom_linear_solve`) solves; on PyTorch, `jit`
compiles analytic paths only.

### Bucketed Edge-List Padding (`pads_pairs=True`)

Compiled kernels are keyed on array shapes. Pair-bucketed models
(`pads_pairs=True`: `LennardJones`, `LJ93`, `Morse`, `Buckingham`, `ZBL`,
`TabulatedPair`, `EMT`, `EAM`, `ADP`, `SNAP`, `UF2`/`UF3` without 3-body terms,
and `DFTD3`)
pad edge lists to bucketed lengths with masked entries so Verlet rebuilds
typically reuse a single compiled kernel. Many-body triplet models (`MEAM`,
`ReaxFF`, 3-body `UF3`, `SW`, `Tersoff`, `Vashishta`) recompile when pair or
triplet counts change.

## Verlet `NeighborCache` Invariants

1. Neighbor tables are built with `builder="auto"` (`vesin` when installed,
   including mixed-PBC 2D/1D cells via orthogonal vacuum padding, falling back
   to `scipy.spatial.KDTree`; `sklearn`, `matscipy`, `pymatgen`, and
   `ase_kdtree` are also available) at radius `cutoff + skin` (default
   `skin=0.5` Å).
2. A table is reused while every atom's minimum-image displacement from the
   build or last wrap-fix positions stays `<= skin / 2` (checked via raw
   Euclidean distance first, skipping Minkowski reduction on >99% of MD steps).
3. Wrapping coordinates back into the periodic cell updates cached image shifts
   in place and increments `NeighborCache.version` without rebuilding the table.
   Derived caches (`PQEq` shell pairs, `CompositePotential` shared views) key
   directly on `version`.
4. Additive composites (`CompositePotential`) share one short-range table built
   at the largest component cutoff and reuse it within the smallest component
   skin; each component filters pairs to its own cutoff.
