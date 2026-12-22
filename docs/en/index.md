# ArrayFF

**Multi-backend differentiable interatomic force fields (NumPy, PyTorch, JAX),
Monte Carlo sampling, and extreme-throughput HPC parallelism.**

ArrayFF is a pure-Python drop-in alternative to the LAMMPS potential engine —
reading standard LAMMPS parameter files directly — while providing end-to-end
differentiable parameter training (`TorchModel` and `arrayff train`),
composable potentials (`"lj+qeq"`, `"reaxff+d3"`, `"uf3+qeq+lj"`), ASE-native
Monte Carlo (`arrayff.mc`), and a unified single-node to multi-node Slurm HPC
parallel execution engine (`arrayff.parallel`).

<div class="grid cards" markdown>

-   :material-atom-variant:{ .lg .middle } **20+ Validated Potentials**

    ---

    Pairwise (`LJ`, `LJ93`, `Morse`, `Buckingham`, `ZBL`), many-body (`EMT`,
    `EAM/FS`, `ADP`, `SW`, `Tersoff`, `Vashishta`, `1NN/2NN MEAM`, `SNAP`,
    `UF2/UF3`), 2D interlayer (`KC`, `ILP`), reactive (`ReaxFF`), dispersion
    (`DFT-D3`), and charge equilibration (`Coulomb`, `QEq`, `EEM`, `PQEq`).

    [:octicons-arrow-right-24: Potential Examples](examples/models.md)

-   :material-dice-multiple:{ .lg .middle } **ASE-Native Monte Carlo**

    ---

    `NVT`, `NPT`, `NVE`, surface `GrandCanonical` (GCMC) with `FixAtoms`,
    chemical `SwapMove`, `ForceBiasMove` (fbMC), `TimeStampedMove` (tfMC), and
    `LocalEnergy` acceleration.

    [:octicons-arrow-right-24: Monte Carlo Workflows](examples/monte-carlo.md)

-   :material-server-network:{ .lg .middle } **Extreme HPC Parallelism**

    ---

    Unified `ParallelExecutor` & `WorkerPoolProtocol` spanning `LocalWorkerPool`
    (`epoll`/`kqueue` + zero-copy POSIX SHM), native RDMA `MPIWorkerPool`,
    `DaskWorkerPool` (`dask-mpi` & direct Actors), `JoblibExecutor`, and
    `RayWorkerPool`.

    [:octicons-arrow-right-24: Parallel & Slurm HPC](examples/parallel-hpc.md)

-   :material-chart-line:{ .lg .middle } **Differentiable Training & CLI**

    ---

    Train any potential or additive composite with `TorchModel` or `arrayff train`
    (TOML/YAML/JSON), EMA, LR schedulers, and export directly back to native
    LAMMPS potential files.

    [:octicons-arrow-right-24: Command Line (CLI)](getting-started/cli.md)

</div>

## Quick Install

```bash
pip install arrayff                  # Core: NumPy, SciPy, ASE, joblib, threadpoolctl
pip install "arrayff[torch,jax]"     # PyTorch training + JAX+JIT inference
pip install "arrayff[mpi,dask-mpi]"  # Multi-node Slurm HPC RDMA & Dask-MPI
```

## Ecosystem Role

ArrayFF forms the zero-internal-dependency foundation for the catalysis
simulation stack:

```mermaid
flowchart LR
    A["ArrayFF (Potentials · MC · Parallel Engine)"] --> B["GraphAtoms (Chemical Graphs · Persistence)"]
    B --> C["Adsorption (Configuration Enumeration · Relaxation)"]
    C --> D["RxNetGen (Reaction Network · OTF-KMC)"]
```
