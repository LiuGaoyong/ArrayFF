# Performance & Parallel Scaling

This page documents single-process force-field inference speeds across system
sizes (64 to 4,096 atoms), kernel-level optimization highlights, and multi-node
**Slurm HPC** parallel scaling measured for ArrayFF 0.4.0.

## 1. Inference Speed on Si Supercells (`ms/step`, CPU)

Median CPU wall times (`float64`, Apple M2 CPU, `backend="auto"` → JAX+JIT for
classical/composite potentials, `torch` for NequIP and compiled
`NequIP-OAM-*-0.1.nequip.pth` models, `builder="auto"` with `vesin`, 1 warm-up
step + `1e-3 Å` atomic jitter) on rattled 64-, 216-, 512-, and 1,000-atom
diamond-Si supercells (`tutorial/1-Training-Si/benchmark_speed.py`):

=== "Forces (`energy_and_forces()`, ms/step)"

    | Model | 64 atoms | 216 atoms | 512 atoms | 1,000 atoms |
    | --- | ---: | ---: | ---: | ---: |
    | `lj` | 0.62 | 1.25 | 2.54 | 4.46 |
    | `eam` | 0.43 | 0.97 | 1.45 | 2.86 |
    | `uf2` | 0.46 | 1.09 | 1.98 | 2.92 |
    | `uf3` | 3.04 | 6.87 | 13.96 | 25.21 |
    | `uf3+qeq` | 5.43 | 18.53 | 24.65 | 45.33 |
    | `uf3+qeq+lj` | 6.01 | 19.76 | 27.66 | 49.60 |
    | `reaxff` | 3.74 | 6.83 | 12.62 | 21.01 |
    | `nequip` (`layers=2, feat=16`) | 5.22 | 12.53 | 25.71 | 48.29 |
    | `NequIP-OAM-S-0.1` | 5.67 | 14.27 | 32.10 | 59.48 |
    | `NequIP-OAM-M-0.1` | 131.31 | 441.11 | 1035.71 | 2041.77 |
    | `NequIP-OAM-L-0.1` | 577.54 | 1970.54 | 5694.81 | 9545.54 |

=== "Energy (`energy()`, ms/step)"

    | Model | 64 atoms | 216 atoms | 512 atoms | 1,000 atoms |
    | --- | ---: | ---: | ---: | ---: |
    | `lj` | 0.49 | 1.03 | 2.06 | 3.61 |
    | `eam` | 0.41 | 0.73 | 1.16 | 2.21 |
    | `uf2` | 0.39 | 0.91 | 1.50 | 2.24 |
    | `uf3` | 1.98 | 4.76 | 9.28 | 15.74 |
    | `uf3+qeq` | 4.35 | 15.05 | 18.09 | 33.10 |
    | `uf3+qeq+lj` | 4.94 | 16.20 | 20.45 | 36.81 |
    | `reaxff` | 2.24 | 4.59 | 8.47 | 14.01 |
    | `nequip` (`layers=2, feat=16`) | 5.41 | 12.57 | 25.63 | 48.41 |
    | `NequIP-OAM-S-0.1` | 6.09 | 14.33 | 32.12 | 59.70 |
    | `NequIP-OAM-M-0.1` | 174.90 | 461.82 | 1075.57 | 2026.88 |
    | `NequIP-OAM-L-0.1` | 774.92 | 1969.52 | 5691.21 | 12597.62 |

## 2. Multi-Thousand-Atom Systems (2,000–4,096 Atoms, NumPy)

Eager NumPy `energy_and_forces()` wall times (`float64`, Apple M2 CPU,
`builder="auto"` with `vesin`, warm Verlet cache):

| System | Atoms | Potential | Warm Time (ms) |
| --- | ---: | --- | ---: |
| Diamond Si (8×8×8 cubic) | 4,096 | `Tersoff` (`SiC.tersoff`) | 8.4 |
| FCC Cu (16×16×16) | 4,096 | `LennardJones` (`rc=6.0 Å`) | 8.4 |
| FCC Cu (16×16×16) | 4,096 | `EMT` | 11.5 |
| Diamond Si (8×8×8 cubic) | 4,096 | `StillingerWeber` (`Si.sw`) | 13.4 |
| Ethanol box (6×6×6) | 1,944 | `ReaxFF` (`ffield.reax.cho`, `auto` CSR-CG) | 15.3 |
| FCC Cu (16×16×16) | 4,096 | `EAM` (`AlCu.eam.alloy`) | 16.3 |
| FCC Ni (16×16×8) | 2,048 | `ADP` (`Ni.adp`) | 17.6 |
| FCC Cu (16×16×8) | 2,048 | `MEAM` (`library.meam` + `Cu.meam`) | 20.2 |
| Rocksalt NaCl (10×10×10) | 2,000 | `QEq` (`gaussian`, `auto` PME+`minres`, warm) | 20.3 |
| Rocksalt NaCl (10×10×10) | 2,000 | `Coulomb` (`pme`) | 27.8 |
| Bilayer graphene (32×16) | 2,048 | `KolmogorovCrespi` (`CC.KC`) | 37.2 |
| Bilayer graphene (32×16) | 2,048 | `ILP` (`BNCH.ILP`) | 50.4 |
| BCC Ta (10×10×10 cubic) | 2,000 | `SNAP` (`Ta06A`) | 85.5 |
| FCC Cu (16×16×8) | 2,048 | `DFTD3` (`pbe`, BJ) | 90.8 |
| BCC Nb (10×10×10 cubic) | 2,000 | `UF3` (`Nb.uf3`) | 112.4 |

*(Dense periodic ethanol `6×6×6` with `2.5 Å` vacuum runs in 31.3 ms under
`auto` CSR-CG; a perturbed `1e-4 Å` MD step of 2,000-atom NaCl QEq `auto`
PME+`minres` with `skin=0.5` runs in 91.1 ms.)*

### Additional Single-System & Local MC Micro-Benchmarks (Apple M2 CPU)

| System | Path | Time |
| --- | --- | --- |
| ReaxFF ethanol, 9 / 243 atoms (NumPy) | energy + forces, analytic | 0.85 ms / 2.55 ms |
| ReaxFF ethanol, 9 / 243 atoms (PyTorch) | energy + forces, analytic | 1.95 ms / 3.89 ms |
| MEAM Cu, 256 atoms (NumPy `skin=0.0` / `0.5`) | energy + forces, analytic | 1.95 ms / 2.78 ms |
| MEAM Cu, 256 atoms (PyTorch / JAX+JIT, `skin=0.5`) | energy + forces, analytic | 4.67 ms / 2.98 ms |
| Stillinger-Weber Si, 216 atoms (NumPy `skin=0.0` / `0.5`) | energy + forces, analytic | 0.39 ms / 0.58 ms |
| Tersoff Si (216) / Vashishta SiC (64) (NumPy) | energy + forces, analytic | 0.63 ms / 1.58 ms |
| SNAP Ta, 128 atoms (NumPy / JAX+JIT) | energy + forces, analytic | 6.64 ms / 6.02 ms |
| DFT-D3(BJ) ethanol, 243 atoms (NumPy) | energy + forces, analytic | 1.46 ms |
| PQEq 12-atom periodic H2O (6.2 Å box, NumPy) | E + F + σ (`auto` / `cg`, `1e-10`) | 11.0 ms / 12.0 ms |
| QEq NaCl, 1,000 atoms (NumPy) | Ewald `dense` / `auto` PME+`minres` / PME `cg` | 111.2 ms / 10.2 ms / 10.4 ms |
| Coulomb PME NaCl, 1,000 atoms (NumPy) | energy + forces, analytic | 14.9 ms |
| Local MC (`LocalEnergy`), 2,048-atom Cu (NumPy) | EMT / MEAM / EAM single trial | 1.44 ms / 2.02 ms / 2.75 ms |
| `mic_self_pairs_within` (1,000-atom NaCl, `rc=5 Å`) | 12,807 MIC pairs | 2.69 ms |

### Key Kernel Optimization Highlights

- **Canonical half-edge fast paths & cutoff compaction**: `half_edge_table` and
  `active_indices` halve pair evaluations and eliminate Verlet-skin waste on
  eager NumPy/PyTorch across pairwise, `EAM`, `EMT`, `ADP`, `SW`, `Tersoff`,
  `Vashishta`, `MEAM`, `SNAP`, `ILP`/`KC`, `DFTD3`, and `ReaxFF`.
- **Single-pass C `np.add.reduceat` & BLAS contractions**: multi-column segment
  reductions avoid transpose copies; `ADP` packs 11 channels and `MEAM` packs
  20 angular channels into one reduction; `SNAP` uses m-bucketed `complex128`
  BLAS contractions with SU(2) half-neighbor unitarity; `UF3` uses zero-gather
  interior B-splines and cache-blocked (16k-triplet) contractions.
- **Sub-quadratic electrostatics & ReaxFF**: `QEq`/`EEM` (`N >= 512`) use
  Smooth PME + projected Jacobi-preconditioned MINRES on zero-sort CSR;
  `Coulomb(solver="pme")` uses single-FFT `fixed_charge_lattice`; `PQEq` uses
  N-site half-edge core–core assembly + cached Cholesky; `ReaxFF` (`N >= 1536`)
  uses upper-triangular CSR CG and compact `B + H` nonbonded sub-views.

## 3. Interconnect & RDMA Fabric Verification (Slurm HPC)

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

## 4. Multi-Node Worker Pool Throughput & Parallel Efficiency (Slurm HPC)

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

## 5. Real Physics Scaling: 256-Atom Cu `MEAM` Force Batches

Serial baseline on 1 Slurm HPC core: **162.8 frames/s** (~6.14 ms/frame).

| Setup | Frames | Wall Time | Throughput | Speedup vs Serial |
| --- | ---: | ---: | ---: | ---: |
| Serial (1 core) | 1,024 | 6.289 s | 162.8 frames/s | 1.0× |
| `LocalWorkerPool` (1n, 16w) | 1,024 | 0.476 s | 2,152.8 frames/s | 13.2× (82.6% eff) |
| `LocalWorkerPool` (1n, 32w) | 1,024 | 0.261 s | 3,916.2 frames/s | 24.1× (75.2% eff) |
| `LocalWorkerPool` (1n, 64w) | 1,024 | **0.171 s** | **5,992.7 frames/s** | **36.8×** |
| `DaskWorkerPool` `registry` (4n, 126w) | 4,032 | 5.600 s | 720.0 frames/s | 4.4× (scheduler bound) |
| `DaskWorkerPool` `use_actors=True` (4n, 126w) | 4,032 | 2.758 s | **1,462.1 frames/s** | **9.0× (2.03× vs registry)** |
| **`MPIWorkerPool` UCX RDMA (4n, 127w)** | 4,064 | **0.997 s** | **4,078.0 frames/s** *(peak 4,201)* | **25.0× (5.66× vs Dask)** |

## 6. Stateless Chunking & Local Workstation Speedups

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
