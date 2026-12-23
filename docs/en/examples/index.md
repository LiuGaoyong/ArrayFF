# Examples Overview

This section provides complete, runnable examples covering ArrayFF's headline
workflows and links to full research tutorials:

1. **[Potential Models](models.md)** — calling pairwise, many-body (`EMT`,
   `EAM`, `MEAM`, `StillingerWeber`, `Tersoff`, `ReaxFF`), dispersion
   (`DFT-D3`), electrostatic (`QEq`/`PQEq`), and additive composite potentials
   across NumPy, PyTorch, and JAX+JIT, plus `element_map`, batched inference,
   closed-form `ridge_fit`, and differentiable `TorchModel` training.
2. **[Monte Carlo Workflows](monte-carlo.md)** — canonical `NVT`, isothermal–
   isobaric `NPT`, microcanonical `NVE`, surface `GrandCanonical` (GCMC) with
   `FixAtoms`, alloy `SwapMove`, force-bias (`ForceBiasMove`), time-stamped
   (`TimeStampedMove`, tfMC), and external ASE calculator integration.
3. **[Parallel & Slurm HPC](parallel-hpc.md)** — stateless `parallel_map` /
   `executor_map`, single-node persistent `LocalWorkerPool` with zero-copy
   POSIX shared memory, multi-node native RDMA `MPIWorkerPoolSession`,
   `DaskWorkerPool` (`dask-mpi` with `use_actors=True`), backend switching via
   `get_worker_pool`, cache-affinity routing, and generic Slurm HPC scripts.
4. **[Research Tutorials](tutorials.md)** — full end-to-end scientific studies
   under `tutorial/` (Cu(001) tfMC vs. MD diffusion, Silicon multi-model
   training, and Ni/Pd hybrid GCMC–MD surface adsorption).
