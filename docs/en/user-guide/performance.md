# Performance & Parallel Scaling

This page documents single-process force-field inference speeds across system
sizes (64 to 4,096 atoms), kernel-level optimization highlights, and multi-node
**Slurm HPC** parallel scaling measured for ArrayFF 0.4.3.

## 1. Inference Speed on Si Supercells (`ms/step`, 1-Core CPU)

Median single-core CPU wall times (Apple M2 CPU, `OMP_NUM_THREADS=1` /
`torch.set_num_threads(1)`, `TorchModel.to_potential()` `backend="torch"`
`float64` for trained Si models, compiled `.nequip.pth` for
`NequIP-OAM-*-0.1`, `.nequip.zip` for `NequIP-OAM-S-0.2`, `DeepMD` +
`vesin-torch` for `DPA4-Nano-OMat24`, `builder="auto"` with `vesin`, 1 warm-up
step + `1e-3 Å` atomic jitter) on rattled 64-, 216-, 512-, and 1,000-atom
diamond-Si supercells (`tutorial/1-Training-Si/benchmark_speed.py`):

=== "Forces (`energy_and_forces()`, ms/step)"

    | Model | 64 atoms | 216 atoms | 512 atoms | 1,000 atoms |
    | --- | ---: | ---: | ---: | ---: |
    | `lj` | 0.54 | 1.47 | 3.24 | 7.05 |
    | `eam` | 0.33 | 0.73 | 1.38 | 2.53 |
    | `uf2` | 0.42 | 0.93 | 2.02 | 3.87 |
    | `uf3` | 3.34 | 10.16 | 28.43 | 50.02 |
    | `uf3+qeq` | 6.61 | 25.53 | 51.90 | 106.35 |
    | `uf3+qeq+lj` | 7.25 | 26.50 | 54.54 | 114.22 |
    | `reaxff` | 3.78 | 9.01 | 18.63 | 36.23 |
    | `nequip` (`layers=2, feat=16`) | 8.08 | 22.94 | 53.05 | 100.46 |
    | `NequIP-OAM-S-0.1` | 7.91 | 21.83 | 48.14 | 94.30 |
    | `NequIP-OAM-S-0.2` | 8.24 | 22.39 | 52.49 | 96.03 |
    | `NequIP-OAM-M-0.1` | 218.90 | 739.65 | 1520.22 | 4170.16 |
    | `NequIP-OAM-L-0.1` | 872.92 | 3334.11 | 8104.74 | 22223.51 |
    | `DPA4-Nano-OMat24` | 65.21 | 292.95 | 397.02 | 780.21 |

=== "Energy (`energy()`, ms/step)"

    | Model | 64 atoms | 216 atoms | 512 atoms | 1,000 atoms |
    | --- | ---: | ---: | ---: | ---: |
    | `lj` | 0.48 | 1.25 | 2.78 | 5.59 |
    | `eam` | 0.28 | 0.58 | 1.19 | 2.07 |
    | `uf2` | 0.34 | 0.72 | 1.57 | 2.97 |
    | `uf3` | 2.18 | 6.32 | 14.53 | 30.58 |
    | `uf3+qeq` | 4.97 | 20.56 | 36.68 | 77.99 |
    | `uf3+qeq+lj` | 5.69 | 21.62 | 39.78 | 83.37 |
    | `reaxff` | 2.44 | 5.99 | 13.41 | 25.95 |
    | `nequip` (`layers=2, feat=16`) | 8.23 | 23.04 | 53.12 | 101.92 |
    | `NequIP-OAM-S-0.1` | 32.94 | 22.58 | 51.94 | 98.57 |
    | `NequIP-OAM-S-0.2` | 8.53 | 23.41 | 50.84 | 110.33 |
    | `NequIP-OAM-M-0.1` | 598.11 | 645.31 | 1658.69 | 3324.79 |
    | `NequIP-OAM-L-0.1` | 1366.51 | 3021.55 | 8682.43 | 20211.39 |
    | `DPA4-Nano-OMat24` | 55.66 | 172.88 | 446.04 | 802.70 |

## 2. All 29 Registered Specs: Single-Core Latency & 2/4/8-Core Parallel Efficiency

`energy_and_forces()` wall times and multi-core parallel efficiency across **all
29 registered potential specs** on an 8-core Apple M2 CPU (4 Performance +
4 Efficiency cores, 16 GB unified memory; `builder="auto"` with `vesin` /
`vesin-torch`, warm Verlet cache `skin=0.5` Å with `1e-4` Å step perturbation;
27 native/composite specs in `float64` NumPy, 2 foundation MLIPs on CPU
PyTorch). **1-Core** pins all BLAS/OMP/Torch threadpools to 1 thread
(`worker_threads=1`); **2-Core**, **4-Core**, and **8-Core** report batch
speedup $S_P = T_1 / T_P$ and parallel efficiency $\eta_P = S_P / P$ across
`LocalWorkerPool(size=P, worker_threads=1)` workers:

| System | Atoms | Potential | 1-Core (ms) | 2-Core (2w · eff) | 4-Core (4w · eff) | 8-Core (8w · eff) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| FCC He (16×16×16) | 4,096 | `TabulatedPair` (`table`, `He_He_JW2013`) | 5.70 | 1.91× · 95.6% | 3.15× · 78.7% | 4.37× · 54.6% |
| FCC Cu (16×16×16) | 4,096 | `LennardJones` (`rc=6.0 Å`) | 8.18 | 1.82× · 91.2% | 2.95× · 73.7% | 2.74× · 34.2% |
| Diamond Si (8×8×8 cubic) | 4,096 | `Tersoff` (`SiC.tersoff`) | 8.54 | 1.82× · 91.1% | 3.21× · 80.2% | 3.54× · 44.2% |
| Diamond Si (8×8×8 cubic) | 4,096 | `StillingerWeber` (`Si.sw`) | 8.78 | 1.86× · 92.9% | 3.22× · 80.6% | 3.56× · 44.5% |
| FCC Cu (16×16×16) | 4,096 | `Morse` (`morse`, `rc=6.0 Å`) | 8.80 | 1.88× · 94.2% | 2.82× · 70.5% | 3.40× · 42.4% |
| FCC Cu (16×16×16) | 4,096 | `LJ93` (`lj93`, `rc=6.0 Å`) | 9.21 | 1.97× · 98.7% | 3.16× · 79.0% | 3.30× · 41.2% |
| FCC Cu (16×16×16) | 4,096 | `Buckingham` (`buck`, `rc=6.0 Å`) | 9.24 | 1.84× · 92.2% | 2.87× · 71.7% | 3.23× · 40.4% |
| FCC Cu (16×16×16) | 4,096 | `PowerRepulsion` (`power_repulsion`) | 9.62 | 1.94× · 96.8% | 3.00× · 74.9% | 3.95× · 49.4% |
| FCC Cu (16×16×16) | 4,096 | `Mie` (`mie`, `10-5`) | 10.68 | 1.88× · 94.1% | 3.30× · 82.5% | 3.41× · 42.6% |
| FCC Cu (16×16×16) | 4,096 | `EMT` | 11.46 | 1.77× · 88.7% | 2.96× · 73.9% | 3.58× · 44.8% |
| FCC Cu (16×16×16) | 4,096 | `ZBL` (`zbl`, `rc=6.0 Å`) | 11.51 | 1.89× · 94.6% | 3.09× · 77.1% | 2.95× · 36.9% |
| FCC Cu (16×16×16) | 4,096 | `EAM` (`AlCu.eam.alloy`) | 16.23 | 1.82× · 91.0% | 2.95× · 73.8% | 2.89× · 36.1% |
| Ethanol box (6×6×6) | 1,944 | `ReaxFF` (`ffield.reax.cho`, `auto` CSR-CG) | 16.69 | 1.97× · 98.6% | 3.34× · 83.5% | 4.21× · 52.6% |
| FCC Ni (16×16×8) | 2,048 | `ADP` (`Ni.adp`) | 17.77 | 1.54× · 77.2% | 1.83× · 45.8% | 1.48× · 18.5% |
| FCC Cu (16×16×8) | 2,048 | `MEAM` (`library.meam` + `Cu.meam`) | 21.97 | 1.89× · 94.5% | 2.84× · 71.0% | 2.68× · 33.5% |
| BCC Nb (10×10×10 cubic) | 2,000 | `UF2` (`uf2`, `Nb.uf3`) | 27.22 | 1.56× · 77.9% | 2.28× · 57.0% | 2.26× · 28.2% |
| Bilayer graphene (32×16) | 2,048 | `KolmogorovCrespi` (`CC.KC`) | 37.52 | 1.78× · 89.0% | 2.51× · 62.8% | 2.46× · 30.8% |
| Rocksalt NaCl (10×10×10) | 2,000 | `Coulomb` (`pme`) | 39.24 | 1.80× · 89.8% | 2.68× · 67.0% | 3.16× · 39.4% |
| Bilayer graphene (32×16) | 2,048 | `ILP` (`BNCH.ILP`) | 53.43 | 1.83× · 91.6% | 2.84× · 71.0% | 2.60× · 32.4% |
| FCC Cu (16×16×8) | 2,048 | `DFTD3` (`pbe`, BJ) | 86.72 | 1.72× · 85.9% | 2.59× · 64.8% | 2.54× · 31.7% |
| BCC Ta (10×10×10 cubic) | 2,000 | `SNAP` (`Ta06A`) | 92.31 | 1.79× · 89.5% | 2.04× · 50.9% | 1.82× · 22.7% |
| Zincblende SiC (8×8×8 cubic) | 4,096 | `Vashishta` (`vashishta`, `SiC.vashishta`) | 93.28 | 1.83× · 91.3% | 2.66× · 66.4% | 2.88× · 36.1% |
| BCC Nb (10×10×10 cubic) | 2,000 | `UF3` (`Nb.uf3`) | 111.49 | 1.81× · 90.4% | 2.93× · 73.1% | 2.76× · 34.5% |
| Water box (4×4×4) | 192 | `PQEq` (`pqeq`, `universal`)\*\* | 201.51 | 1.66× · 83.0% | 2.32× · 58.1% | 3.56× · 44.5% |
| BCC W (10×10×10 cubic) | 2,000 | `load_lammps_hybrid` (`hybrid`, `W_He_SNAP`) | 240.92 | 1.56× · 77.9% | 1.62× · 40.5% | 1.41× · 17.6% |
| FCC Cu (16×16×8) | 2,048 | `NequIP` (`NequIP-OAM-S-0.2`, PyTorch CPU)\* | 359.99 | 1.38× · 69.1%\* | 1.51× · 37.8%\* | 1.73× · 21.7%\* |
| Rocksalt NaCl (10×10×10) | 2,000 | `QEq` (`gaussian`, `auto` PME+`minres`) | 1,494.55 | 1.72× · 86.0% | 2.60× · 65.1% | 4.27× · 53.4% |
| Rocksalt NaCl (10×10×10) | 2,000 | `EEM` (`eem`, `auto` PME+`minres`) | 1,609.98 | 1.90× · 95.2% | 2.73× · 68.3% | 4.37× · 54.6% |
| FCC Cu (16×16×8) | 2,048 | `DeepMD` (`DPA4-Nano-OMat24`, PyTorch CPU)\* | 2,530.09 | 1.03× · 51.6%\* | 1.03× · 25.6%\* | 1.11× · 13.8%\* |

- **Why `2w` > `4w` > `8w` efficiency on Apple M2 (`4P + 4E` big.LITTLE)**:
  Apple M2 pairs 4 high-clocked Performance cores (P-cores) with 4 lower-power
  Efficiency cores (E-cores) behind a shared 16 GB unified-memory bus, while the
  single-core baseline $T_1$ executes on a P-core. At **2 cores (`2w`)**, both
  workers run on P-cores with generous L2 cache and memory bandwidth per core,
  achieving **77%–99%** parallel efficiency across all 27 classical potentials
  (typically **89%–99%**). At **4 cores (`4w`)**, all 4 P-cores run
  concurrently and share P-cluster L2 cache and memory bandwidth, so
  compute-dense potentials stay at **65%–84%** efficiency while
  bandwidth-heavy multi-channel spline/bispectrum kernels (`ADP`, `SNAP`,
  `hybrid`) reflect memory-bus saturation. At **8 cores (`8w`)**, work spans
  all `4P + 4E` cores: because E-cores deliver ~30%–40% of a P-core's
  per-thread throughput (lower clock speed, narrower SIMD/execution units,
  smaller cache), normalizing $\eta_8 = S_8 / 8$ against a single P-core
  baseline imposes an inherent heterogeneous upper bound
  ($\eta_8^{\max} \approx (4 + 4 r_{E/P}) / 8 \approx 65\%\text{–}70\%$ before
  memory contention). Consequently, 8-core efficiency is *necessarily* lower on
  `4P + 4E` Apple Silicon even when full-chip throughput continues to climb (up
  to **4.37×** on `TabulatedPair` and `EEM`, **4.27×** on `QEq`, and
  **4.21×** on `ReaxFF`). On homogeneous server CPUs, `LocalWorkerPool` and
  `MPIWorkerPool` reach **97%–99.95%** efficiency (see Section 4 below).
- **\*Foundation MLIP rows (`NequIP-OAM-S-0.2`, 5.4 MiB `float32`;
  `DPA4-Nano-OMat24`, 1.9 MiB)**: At 2,048 atoms each worker holds 2.5–4.5 GB
  RSS during force autograd (exceeding 16 GB RAM under 4–8 separate processes),
  so the 2,048-atom `2-Core`/`4-Core`/`8-Core` columns report single-frame
  PyTorch intra-op threading (`torch.set_num_threads(2/4/8)`: `260.6 / 238.1 /
  207.7 ms` for `NequIP-OAM-S-0.2` and `2,453.4 / 2,468.1 / 2,286.4 ms` for
  `DPA4-Nano-OMat24`). For non-swapping multi-process batches (64-atom FCC Cu,
  `LocalWorkerPool` with `worker_threads=1`), `NequIP-OAM-S-0.2` runs in
  `13.5 ms` (`1c`) and scales to `1.76× · 87.9%` (`2w`), `1.50× · 37.6%` (`4w`),
  and `1.72× · 21.5%` (`8w`), while `DPA4-Nano-OMat24` runs in `76.5 ms` (`1c`)
  and scales to `1.84× · 92.2%` (`2w`), `2.71× · 67.6%` (`4w`), and
  `3.32× · 41.5%` (`8w`).
- **\*\*`PQEq` row**: `PQEq(preset="universal")` solves coupled $2N$-site
  core–shell L-BFGS + Ewald polarization (`tol=1e-8`) with shell warm-starting
  on a 192-atom (`4×4×4`) periodic water box (`384` core+shell sites).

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
