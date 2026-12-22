# API Reference

ArrayFF exposes a clean, lazy-loaded Python API organized into four major
functional areas:

- **[Potentials & ASE](models.md)** — `build_potential`, `CompositePotential`,
  short-range / many-body / electrostatic / dispersion models, and
  `ArrayFFCalculator`.
- **[Monte Carlo (`arrayff.mc`)](mc.md)** — `NVT`, `NPT`, `NVE`,
  `GrandCanonical`, trial moves (including force-bias `ForceBiasMove` and
  time-stamped `TimeStampedMove`), `LocalEnergy`, and `MCRunResult`.
- **[Parallel Engine (`arrayff.parallel`)](parallel.md)** — unified stateless
  executors (`ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`,
  `DaskExecutor`, `RayExecutor`, `MPIExecutor`), persistent worker pools
  (`LocalWorkerPool`, `MPIWorkerPool`, `DaskWorkerPool`, `RayWorkerPool`),
  broadcasting, caching, and ordered streaming.
- **[Neighbors, Training & CLI](neighbors-and-train.md)** — mixed-PBC
  `MICKDTree` / `displacements_mic`, `TorchModel`, `Trainer`, parameter export,
  and the `arrayff` command-line entrypoint.

!!! tip "Fast cold start via PEP 562 lazy loading"
    Top-level imports such as `from arrayff.parallel import LocalWorkerPool`
    do not eagerly import `torch`, `jax`, or heavy potential submodules.
