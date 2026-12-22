# Examples Overview

This section provides complete, runnable examples covering ArrayFF's three
headline workflows:

1. **[Potential Models](models.md)** — calling pairwise, many-body (`EMT`,
   `EAM`, `MEAM`, `Tersoff`, `ReaxFF`), dispersion (`DFT-D3`), electrostatic
   (`QEq`/`PQEq`), and additive composite potentials across NumPy, PyTorch,
   and JAX+JIT, plus batched inference and differentiable training.
2. **[Monte Carlo Workflows](monte-carlo.md)** — canonical `NVT`, isothermal–
   isobaric `NPT`, microcanonical `NVE`, surface `GrandCanonical` (GCMC) with
   `FixAtoms`, alloy `SwapMove`, force-bias (`ForceBiasMove`), and
   time-stamped (`TimeStampedMove`, tfMC) simulations.
3. **[Parallel & Slurm HPC](parallel-hpc.md)** — stateless `parallel_map` /
   `executor_map`, single-node persistent `LocalWorkerPool` with zero-copy
   POSIX shared memory, multi-node native RDMA `MPIWorkerPoolSession`,
   `DaskWorkerPool` (`dask-mpi` with `use_actors=True`), `RayWorkerPool`,
   cache-affinity routing, and generic Slurm HPC submission templates.
