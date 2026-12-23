# API Reference

ArrayFF exposes a clean, lazy-loaded Python API organized into five functional
areas:

- **[Potentials & ASE](models.md)** — `build_potential`, `CompositePotential`,
  `load_lammps_hybrid`, all 26 registered potential specs (short-range &
  tabulated, many-body, 2D interlayer, basis/MLIP, reactive, dispersion,
  electrostatics), `ExternalASEPotential`, closed-form `ridge_fit`, and
  `ArrayFFCalculator`.
- **[Monte Carlo (`arrayff.mc`)](mc.md)** — `NVT`, `NPT`, `NVE`,
  `GrandCanonical`, trial moves (including force-bias `ForceBiasMove` and
  time-stamped `TimeStampedMove`), `LocalEnergy`, and `MCRunResult`.
- **[Parallel Engine (`arrayff.parallel`)](parallel.md)** — unified stateless
  executors (`ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`,
  `DaskExecutor`, `RayExecutor`, `MPIExecutor`), persistent worker pools
  (`LocalWorkerPool`, `MPIWorkerPool`, `DaskWorkerPool`, `RayWorkerPool`),
  broadcasting, caching, thread pinning, and ordered streaming.
- **[Neighbors, Training & CLI](neighbors-and-train.md)** — mixed-PBC
  `MICKDTree` / `displacements_mic`, `NeighborCache`, `TorchModel`, `Trainer`,
  parameter export (`export`, `read_emt_json`, `read_parameters_json`), and the
  `arrayff` CLI entrypoint.
- **[Optimization, Data & I/O](optimize-and-data.md)** — `arrayff.optimize`
  (`call_optimization`, `call_neb`, `call_dimer`, `call_vib`), bundled
  potential lookup (`arrayff.data`), and LAMMPS file readers/writers
  (`arrayff.io`).

!!! tip "Fast cold start via PEP 562 lazy loading"
    Top-level imports such as `from arrayff.parallel import LocalWorkerPool`
    do not eagerly import `torch`, `jax`, or heavy potential submodules.
