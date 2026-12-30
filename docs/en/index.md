# ArrayFF

**Multi-backend differentiable interatomic force fields (NumPy, PyTorch, JAX),
ASE-native Monte Carlo sampling, geometry/transition-state optimization, and
extreme-throughput HPC parallelism.**

ArrayFF is a pure-Python drop-in alternative to the LAMMPS potential engine —
reading standard LAMMPS parameter files directly — while providing end-to-end
differentiable parameter training (`TorchModel` and `arrayff train`),
composable potentials (`"lj+qeq"`, `"reaxff+d3"`, `"uf3+qeq+lj"`), ASE-native
Monte Carlo (`arrayff.mc`), optimization & mixed-PBC geometry helpers
(`arrayff.optimize`, `arrayff.neighbors`), and a unified single-node to
multi-node Slurm HPC parallel execution engine (`arrayff.parallel`).

<div class="grid cards" markdown>

-   :material-atom-variant:{ .lg .middle } **29 Registered Potential Specs & 143 Data Files**

    ---

    Pairwise (`LJ`, `LJ93`, `Mie`, `PowerRepulsion`, `Morse`, `Buckingham`, `ZBL`, `TabulatedPair`), many-body (`EMT`,
    `EAM/FS`, `ADP`, `SW`, `Tersoff`/`mod`/`modc`/`zbl`, `Vashishta`, `1NN/2NN MEAM`,
    `SNAP`, `UF2/UF3`), 2D interlayer (`KC`, `ILP` graphene/hBN & TMD), reactive (`ReaxFF`),
    two-body dispersion (`DFT-D3`), charge equilibration (`Coulomb`, `QEq`,
    `EEM`, `PQEq`), LAMMPS `hybrid/overlay` loader, and external ASE / `NequIP` / `DeepMD` adapters.

    [:octicons-arrow-right-24: Potentials & Composites](user-guide/potentials.md) · [:octicons-arrow-right-24: LAMMPS Validation](user-guide/validation-and-data.md)

-   :material-dice-multiple:{ .lg .middle } **ASE-Native Monte Carlo & Optimization**

    ---

    `NVT`, `NPT`, `NVE`, surface `GrandCanonical` (GCMC) with `FixAtoms`,
    chemical `SwapMove`, `ForceBiasMove` (fbMC), `TimeStampedMove` (tfMC),
    `LocalEnergy` acceleration, plus `call_optimization`, `call_neb`,
    `call_dimer`, `call_vib`, and mixed-PBC `MICKDTree`.

    [:octicons-arrow-right-24: Monte Carlo Workflows](examples/monte-carlo.md) · [:octicons-arrow-right-24: Optimization & MIC](user-guide/optimization-and-neighbors.md)

-   :material-server-network:{ .lg .middle } **Extreme HPC Parallelism**

    ---

    Unified `ParallelExecutor` & `WorkerPoolProtocol` spanning `LocalWorkerPool`
    (`epoll`/`kqueue` + zero-copy POSIX SHM), native RDMA `MPIWorkerPool`
    (with two-level hierarchical `MPI_Bcast`), `DaskWorkerPool` (`dask-mpi` &
    direct Actors), `JoblibExecutor`, and `RayWorkerPool`.

    [:octicons-arrow-right-24: Parallel & Slurm HPC](examples/parallel-hpc.md) · [:octicons-arrow-right-24: Scaling Benchmarks](user-guide/performance.md)

-   :material-chart-line:{ .lg .middle } **Differentiable Training, Export & CLI**

    ---

    Train any potential or additive composite with `TorchModel`, closed-form
    `ridge_fit` (UF2/UF3 & SNAP), or `arrayff train` (TOML/YAML/JSON), run
    NumPy-only `arrayff mc`, and export trained parameters back to native
    LAMMPS files.

    [:octicons-arrow-right-24: Training & Export Guide](user-guide/training.md) · [:octicons-arrow-right-24: Command Line (CLI)](getting-started/cli.md)

</div>

## Quick Install

```bash
pip install arrayff                  # Core: NumPy, SciPy, ASE, joblib, threadpoolctl
pip install "arrayff[torch,jax]"     # PyTorch training + JAX+JIT inference
pip install "arrayff[builders]"      # vesin / matscipy / pymatgen / sklearn neighbors
pip install "arrayff[mpi,dask-mpi]"  # Multi-node Slurm HPC RDMA & Dask-MPI
```

## Ecosystem Role

ArrayFF forms the zero-internal-dependency foundation for the catalysis
simulation stack:

```mermaid
flowchart LR
    A["ArrayFF (Potentials · MC · Optimize · Parallel)"] --> B["GraphAtoms (Chemical Graphs · Persistence)"]
    B --> C["Adsorption (Configuration Enumeration · Relaxation)"]
    C --> D["RxNetGen (Reaction Network · OTF-KMC)"]
```

## Tutorials & Releases

- Follow end-to-end scientific workflows (Cu(001) tfMC vs. MD diffusion,
  Silicon multi-model training, and Ni/Pd hybrid GCMC–MD adsorption) in
  [Research Tutorials](examples/tutorials.md).
- Track release history and PyPI links in the
  [GitHub Changelog](https://github.com/LiuGaoyong/ArrayFF/blob/main/CHANGELOG.md).
