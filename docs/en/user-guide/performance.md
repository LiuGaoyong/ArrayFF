# Performance & Parallel Scaling

This page summarizes both single-process force-field evaluation speeds and
multi-node **Slurm HPC** parallel scaling measured for ArrayFF 0.4.0.

## Single-Process Evaluation & Local MC Highlights

- **Default compiled backend (`backend="auto"`)**: selects JAX + `jax.jit`
  (float64) when available, otherwise PyTorch + `jit`, otherwise eager NumPy.
- **Multi-thousand-atom eager NumPy `energy_and_forces` (Apple M2 CPU, warm
  Verlet cache, `vesin`)**:
  - 4,096-atom Diamond Si (`Tersoff`): **8.4 ms**
  - 4,096-atom FCC Cu (`LennardJones` / `EMT` / `EAM`): **8.4 / 11.5 / 16.3 ms**
  - 2,048-atom FCC Cu (`MEAM`): **20.2 ms**
  - 2,000-atom Rocksalt NaCl (`QEq`, `auto` PME + `minres`): **20.3 ms**
  - 1,944-atom Ethanol box (`ReaxFF`, `auto` CSR-CG): **15.3 ms**
- **Local Monte Carlo (2,048-atom Cu, NumPy)**: **1.44 ms** (EMT), **2.02 ms**
  (MEAM), **2.75 ms** (EAM) per trial step via `LocalEnergy`.

## Interconnect & RDMA Fabric Verification (Slurm HPC)

Measured between two dual-socket 128-core NUMA compute nodes on a Slurm HPC
cluster equipped with an InfiniBand / Omni-Path RDMA fabric (OpenMPI 5 + UCX):

| Inter-Node Transport | 8 B One-Way Latency | 64 MB Bandwidth | Relative Bandwidth |
| --- | ---: | ---: | ---: |
| **OpenMPI 5 + UCX Hardware RDMA (`rc_verbs`)** | **9.23 µs** | **5.776 GB/s** | **10.4×** |
| OpenMPI 5 + OFI (`verbs;ofi_rxm`) | 10.8 µs | 3.865 GB/s | 7.0× |
| IPoIB TCP (`btl=self,sm,tcp` over IPoIB) | 20.62 µs | 0.555 GB/s | 1.0× |

!!! warning "OpenMPI 5 Transport Selection & Hierarchical Broadcast"
    On OpenMPI 5 clusters where `mtl/ofi` (`verbs;ofi_rxm`) takes default
    precedence over UCX, export `OMPI_MCA_pml=ucx` to select UCX hardware RDMA
    (`rc_verbs` inter-node + `cma`/`posix` intra-node SHM) cleanly and avoid
    upstream `ofi_rxm` large-message rendezvous stalls.

    `MPIWorkerPool` and `MPISession` automatically construct a **two-level
    node-aware broadcast hierarchy** (`MPI.COMM_TYPE_SHARED` intra-node + one
    inter-node RDMA leader broadcast), cutting 80 MB 128-rank broadcast time
    from **24.1–25.2 s** (flat UCX `MPI_Bcast`) down to **0.23–0.26 s** — a
    **91×–109× speedup**.

## Multi-Node Worker Pool Throughput & Parallel Efficiency (Slurm HPC)

Measured across 1 node (64 cores), 2 nodes (128 cores), and 4 nodes (128 cores)
with `worker_threads=1` and pinned BLAS/OMP threads:

| Backend & Topology | 1 ms Tasks (tasks/s · eff) | 10 ms Tasks (tasks/s · eff) | 100 ms Tasks (eff) | 500 ms Tasks (eff) | 20 MB Scatter + Cache Speedup | 80 MB Scatter Time |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `LocalWorkerPool` (1n, 56w, `epoll`+SHM) | 42,010 · **77.0%** | 4,611 · 82.7% | **99.5%** | **99.8%** | **172.4×** (`9.3 ms` scatter) | **0.033 s** (**308.5×**) |
| `MPIWorkerPool` (1n, 63w, UCX) | 56,891 · **90.4%** | 6,217 · **98.7%** | 86.6% | **98.2%** | **24.7×** (`36.7 ms` scatter) | **0.155 s** (**23.3×**) |
| **`MPIWorkerPool` (2n, 127w, UCX RDMA)** | **75,331 · 59.6%** | **12,488 · 98.3%** | **98.3%** | **99.95%** | **44.8×** (`0.120 s` 2-level Bcast) | **0.264 s** (**91.2×**) |
| **`MPIWorkerPool` (4n, 127w, UCX RDMA)** | **63,226 · 49.9%** | **12,373 · 97.4%** | **97.5%** | **99.8%** | **109.0×** (`0.043 s` 2-level Bcast) | **0.231 s** (**109.1×**) |
| `DaskWorkerPool` `use_actors=True` (2n, 126w) | 2,200 · 1.8% | 1,649 · 13.1% | **83.7%** | 93.1% | — | — |
| `DaskWorkerPool` `use_actors=True` (4n, 126w) | 2,080 · 1.7% | 1,993 · 15.8% | 65.7% | **97.9%** | — | — |
| `DaskWorkerPool` `registry` (2n, 126w) | 875 · 0.7% | 927 · 7.5% | 59.7% | 94.4% | **7.7×** (`0.583 s`) | 5.911 s |
| `DaskWorkerPool` `registry` (4n, 126w) | 826 · 0.7% | 903 · 7.3% | 58.1% | 92.3% | **7.8×** (`0.776 s`) | 2.602 s |

## Real Physics Scaling: 256-Atom Cu `MEAM` Force Batches

Serial baseline on 1 Slurm HPC core: **162.8 frames/s** (~6.14 ms/frame).

| Setup | Frames | Wall Time | Throughput | Speedup vs Serial |
| --- | ---: | ---: | ---: | ---: |
| Serial (1 core) | 1,024 | 6.289 s | 162.8 frames/s | 1.0× |
| `LocalWorkerPool` (1n, 16w) | 1,024 | 0.476 s | 2,152.8 frames/s | 13.2× (82.6% eff) |
| `LocalWorkerPool` (1n, 32w) | 1,024 | 0.261 s | 3,916.2 frames/s | 24.1× (75.2% eff) |
| `LocalWorkerPool` (1n, 64w) | 1,024 | **0.171 s** | **5,992.7 frames/s** | **36.8×** |
| `DaskWorkerPool` `registry` (4n, 126w) | 4,032 | 5.600 s | 720.0 frames/s | 4.4× (scheduler bound) |
| `DaskWorkerPool` `use_actors=True` (4n, 126w) | 4,032 | 2.758 s | **1,462.1 frames/s** | **9.0× (2.03× vs registry)** |
| **`MPIWorkerPool` UCX RDMA (4n, 127w)** | 4,064 | **0.997 s** | **4,078.0 frames/s** | **25.0× (5.66× vs Dask)** |

## Stateless Chunking & Local Workstation Speedups

- **Adaptive chunked `ThreadExecutor.map`**: **11.8×** faster on Linux HPC
  (4,000 items: `50.2 → 4.27 ms`) and **24.2×** faster on Apple Silicon (2,000
  items: `8.91 → 0.37 ms`).
- **Adaptive chunked `ProcessExecutor` `executor_map` (2,000 items + 20 MB SHM)**:
  **42.2×** faster on Linux HPC (`1,435 → 34.0 ms`) and **122.4×** faster on
  Apple Silicon (`623.8 → 5.1 ms`).
- **Local `LocalWorkerPool` (`kqueue` + proto-5, 4 workers)**: **81,192 tasks/s**
  (12.3 µs/task), 400 × 20 MB zero-copy SHM tasks in **9.6 ms**.

## Five Rules for Peak Slurm HPC Parallel Efficiency

1. **Always pin BLAS/OMP threads**: export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
   and pass `worker_threads=1` (avoids up to **14.1×** cross-NUMA lock contention).
2. **Choose `MPIWorkerPoolSession` with `OMPI_MCA_pml=ucx` for <= 100 ms tasks**
   across nodes (achieves **97%–99.95%** efficiency down to 10 ms tasks and
   **>60,000 tasks/s** at 1 ms).
3. **Enable `use_actors=True` and `--interface <iface>` for `DaskWorkerPool`**
   when using `dask-mpi` (cuts overhead **2×–3.9×** and avoids management 1GbE
   >30× stalls).
4. **Broadcast large read-only state once with `pool.scatter(..., broadcast=True)`
   + `MethodCacheSpec`** (yields **25×–309×** speedups on 20–80 MB payloads).
5. **Respect cgroup/Slurm core allocations** via `detect_available_cpus()`
   instead of raw `os.cpu_count()`.
