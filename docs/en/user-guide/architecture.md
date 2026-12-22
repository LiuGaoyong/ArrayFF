# Architecture & Multi-Backend Dispatch

ArrayFF separates **physics**, **array execution**, **neighbor construction**,
and **parallel orchestration** into clean layers so every potential works
identically across NumPy, PyTorch, and JAX.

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
rather than hardcoding `np.*` or `torch.*` calls:

- Plain NumPy inputs hit a zero-overhead flat dispatch table (skipping `autoray`
  lookup overhead).
- PyTorch and JAX inputs route through `autoray`, enabling GPU acceleration
  (`device="cuda"` / `"mps"`), `torch.compile`, and `jax.jit`.
- Bucketed edge-list padding (`pads_pairs = True`) prevents repeated XLA
  recompilation when Verlet neighbor counts fluctuate across MD steps.

## Default Backend Selection (`backend="auto"`)

| Installed Stack | Default `backend="auto"` Choice | Default `jit` |
| --- | --- | --- |
| `jax` + `autoray` | `jax` (float64 enabled) | `True` (where traceable) |
| `torch` + `autoray` (or `device="cuda"`/`"mps"`) | `torch` | `True` (where traceable) |
| Hard dependencies only (`numpy`) | `numpy` | `False` (eager) |

Pass `backend="numpy"` explicitly for short scripts or worker pools evaluating
heterogeneous structures where JIT compile latency would outweigh eager NumPy
execution.

## Verlet `NeighborCache` Invariants

1. Neighbor tables are constructed with radius `cutoff + skin` (default
   `skin=0.5` Å) and reused while every atom's minimum-image displacement since
   the last build/wrap-fix remains `<= skin / 2`.
2. Wrapping coordinates back into the periodic cell updates cached image shifts
   in place and increments `NeighborCache.version` without rebuilding the table.
3. Additive composites (`CompositePotential`) share a single short-range table
   at the maximum cutoff while filtering each sub-model to its own cutoff.
