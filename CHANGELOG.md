# Changelog

All notable changes to **ArrayFF** are documented in this file.
Every released version is linked directly to its corresponding [PyPI](https://pypi.org/project/arrayff/) release and GitHub tag.

## Release Overview

| Version | Release Date | PyPI | GitHub Tag | Status |
| --- | --- | --- | --- | --- |
| `0.4.0` | 2026-12-22 | [arrayff 0.4.0](https://pypi.org/project/arrayff/0.4.0/) | [`v0.4.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.0) | Published |
| `0.3.0` | 2026-12-21 | [arrayff 0.3.0](https://pypi.org/project/arrayff/0.3.0/) | [`v0.3.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.3.0) | Published |
| `0.2.0` | 2026-12-05 | [arrayff 0.2.0](https://pypi.org/project/arrayff/0.2.0/) | [`v0.2.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.2.0) | Published |
| `0.1.0` | 2026-12-03 | [arrayff 0.1.0](https://pypi.org/project/arrayff/0.1.0/) | [`v0.1.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.1.0) | Published |
| `0.0.2` | 2026-11-03 | [arrayff 0.0.2](https://pypi.org/project/arrayff/0.0.2/) | [`v0.0.2`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.2) | Published |
| `0.0.1` | 2026-10-29 | [arrayff 0.0.1](https://pypi.org/project/arrayff/0.0.1/) | [`v0.0.1`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1) | Published |

---

## [Unreleased]

### Documentation
- Comprehensive documentation audit and bilingual (`docs/en/`, `docs/zh/`) expansion: fixed `DFTD3` two-body scope & 94-element (`Z=1–94`) preset listing, `TimeStampedMove` mass-scaling exponent & `MCRunResult.time` ASE time units, `tutorial/0-Diffusion-tfMC/tfMC.md` statistical-mechanics equations, `docs/zh/index.md` hero cards HTML, `PQEq(preset="universal")` coverage, export suffix tables, neighbor API descriptions, known limitations, broken tutorial links, and runnable examples; added dedicated guides and API references for training/export, optimization/MIC geometry, LAMMPS accuracy validation, bundled potentials, and tutorials; streamlined `README.md` and synchronized `CHANGELOG.md` with published PyPI releases.

---

## [0.4.0] - 2026-12-22

- **PyPI**: <https://pypi.org/project/arrayff/0.4.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.0>

### Added
- **Unified parallel engine & extreme-throughput multi-node HPC backends (`arrayff.parallel`)**:
  - Added protocol and capability contracts (`ParallelExecutor`, `WorkerPoolProtocol`, `BroadcastHandle` including `from_shm_dict` and `from_mpi_bcast`, `ExecutorCapabilities`, `MethodCacheSpec`, `WorkerCacheMixin`, `CACHE_SENTINEL`, `detect_available_cpus()`, `in_worker_process()`, `mark_worker_process()`).
  - Promoted `joblib>=1.3` and `threadpoolctl>=3.2` to hard dependencies (keeping `arrayff[parallel]` as a backward-compatible extra alias) and added optional extras `arrayff[ray]`, `arrayff[dask]`, `arrayff[dask-mpi]`, `arrayff[mpi]`, and `arrayff[docs]`.
  - Added **native RDMA `MPIWorkerPool` & `MPIWorkerPoolSession`** (routed via `get_worker_pool(..., backend="mpi")`): zero-scheduler-rank SPMD persistent worker pool using non-blocking `MPI_Isend` / MPI-3 matched `Mprobe`/`Improbe`/`Message.Recv` raw protocol-5 byte framing, **two-level node-aware hierarchical `MPI_Bcast`** (`MPI.COMM_TYPE_SHARED` intra-node SHM + single-per-node inter-node RDMA leader broadcast, cutting 80 MB 128-rank broadcast time by **91×–109×**), large-send rendezvous backpressure, automatic broadcast eviction on handle exit, and O(1) cache-affinity scheduling (reaching **75,331 tasks/s** at 1 ms and **97.4%–99.95%** efficiency at 10–500 ms across 2–4 Slurm HPC nodes).
  - Added persistent `LocalWorkerPool` (OS-native `epoll`/`kqueue` `selectors.DefaultSelector` event loop, Pickle protocol-5 raw byte framing, parallel two-phase `/dev/shm` factory boot, two-phase parallel shutdown, zero-copy POSIX `SharedArrayBundle` broadcasting for both `np.ndarray` and `dict[str, np.ndarray]`, O(1) `_SlotScheduler`, `submit_many`, and crash respawn) and `SerialWorkerPool`.
  - Added distributed `DaskExecutor`, `DaskWorkerPool` (O(1) callback-driven completion queue, bundled single-scatter initialization, O(1) `_SlotScheduler`, `submit_many`, optional `coalesce_ms` batching, and optional **`use_actors=True`** direct 2-hop Client↔Worker RPCs with direct actor broadcast staging and callback completion, bypassing the central scheduler for **2.0×–2.5×** multi-node throughput and **8×** faster startup), `DaskMPISession`, and `bootstrap_dask_mpi()` (defaulting spill directory to `/dev/shm` when writable and unregistering `dask_mpi`'s `atexit` hook on clean exit).
  - Added `MPIExecutor`, `MPISession` (using two-level node-aware hierarchical raw-byte `MPI_Bcast` for shared state), and `is_mpi_driver()`.
  - Added `RayWorkerPool` (wrapping `RayActorPool` under `WorkerPoolProtocol`, honouring explicit `size=N` allocations, O(1) `_SlotScheduler`, `submit_many`, and Plasma ref cleanup) and unified factories `get_executor()` / `get_worker_pool()`, generic ordered streaming helpers `iter_ordered()` / `iter_ordered_pool()` (with adaptive `batch_returns` scaling and `submit_many` refills), adaptive chunking across `ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`, `DaskExecutor`, `RayExecutor`, `executor_map`, and `parallel_map`, `state_factory` support, and `isolate_ase_mpi()` (including `ASE_PARALLEL_WORLD_HOOK` for ASE >= 3.30 subprocesses).
- **Bilingual MkDocs Material documentation & streamlined CI workflows**: Added `mkdocs.yml`, symmetric English (`docs/en/`) and Simplified Chinese (`docs/zh/`) user guides, runnable examples (potentials, Monte Carlo, and parallel/Slurm HPC), `mkdocstrings` API reference pages, and orthogonal GitHub Actions workflows (`.github/workflows/docs.yml` for PR strict build + `main`/`v*`/release Pages deployment, `pytest.yml` with `paths-ignore`, `concurrency`, `uv lock --check`, and `workflow_call` gating, and `publish.yml` with tag-version parity checks, `pytest.yml` gating, and PEP 440 pre-release handling).
- **Unified mixed-PBC spatial neighbour layer (`arrayff.neighbors`)**: Added `MICKDTree` (`PeriodicImageTree`), `complete_cell`, `lattice_shifts`, `cartesian_lattice_shifts`, `displacements_mic` (orthorhombic fast path + cached Minkowski reduction), `mic_pairs_within`, `mic_self_pairs_within`, `aabb_mic_candidates`, and native mixed-PBC support in `distance_pairs`.
- **Grimme DFT-D3 dispersion model (`arrayff.models.dispersion.DFTD3`, `DFTD3Torch`)**: Pure multi-backend two-body array-API implementation (`bj`, `bjm`, `zero`, `zerom` damping, 9 built-in functional presets, closed-form analytic forces/stress including coordination-number chain-rule terms, bundled 94-element `Z=1–94` `arrayff/data/dispersion/param_dftd3.npz`), registered as `"dftd3"` / `"d3"` for direct `CompositePotential` composition (`"reaxff+d3"`, `"nequip+d3"`, `"lj+d3"`).
- **103-element universal PQEq preset & extra catalysis ReaxFF files**: Added `PQEQ_UNIVERSAL_PARAMETERS` (`PQEq(preset="universal")`, H–Lr, `lam=0.462770`) and 9 validated ReaxFF parameter files (`AgZnO.ff`, `AuCSOH.ff`, `CuCHO.ff`, `CuSCHO.ff`, `PtO.ff`, `ffield.CHOSMoNiLiBFPN`, `ffield.CeO`, `ffield.reax.CH.ci`, `ffield.reax.NiYSZCHO`) under `arrayff/data/reaxff/` (ReaxFF-LG format `ffield.reax.lg` deferred pending LG parser support).
- **Monte Carlo & CLI enhancements**: Added `arrayff mc` CLI subcommand (NumPy-only, no PyTorch required), spherical `DisplacementMove(..., shape="sphere")`, enhanced `SwapMove` (`distinct_species`, `cutoff`, `bonded_only`, `FixAtoms` protection, exact Hastings `log_bias`), and automatic `ExternalASEPotential` wrapping for arbitrary ASE `Calculator`s passed to `MonteCarlo` samplers.

### Changed / Improved
- **Potential-kernel, electrostatics, and dispatch performance optimizations**:
  - Added canonical undirected half-edge fast paths (`half_edge_table`) and eager NumPy/PyTorch `active_indices` cutoff compaction across short-range, many-body, interlayer, dispersion, and ReaxFF kernels (`Pairwise`, `EAM`, `EMT`, `ADP`, `SW`, `Tersoff`, `Vashishta`, `MEAM`, `SNAP`, `ILP`/`KC`, `DFTD3`, `ReaxFF`), cutting Verlet-skin overhead across 2,000–4,096 atom systems while preserving static JIT shapes.
  - Upgraded `SNAP` with SU(2) half-neighbor unitarity (`U(-r) = U(r)†`), magnetic-quantum-number bucketed BLAS contractions, and `pads_pairs=True` bucketed JIT padding; upgraded `QEq`/`EEM` (`solver_method="auto"`, switching to Smooth PME + projected Jacobi-preconditioned MINRES at `N >= 512`), `Coulomb(solver="pme")` (`fixed_charge_lattice`), `PQEq` (N-site half-edge core–core assembly + cached Cholesky + `ewald_accuracy=1e-10`), and `ReaxFF` (upper-triangular CSR-CG at `N >= 1536`).
  - Added `System.has_pbc`, cached sparse nonzero `pair_view` lattice shifts, and C `np.add.reduceat` multi-column `_numpy_segment_sum` fast paths.
- Converted top-level `arrayff/__init__.py` and compatibility parallel facades (`arrayff.parallel.actor_pool`, `arrayff.parallel.executors`, `arrayff.parallel.runtime`) to PEP 562 lazy `__getattr__` loading so lightweight imports never eagerly pull in potential models or heavy optional dependencies.
- Replaced $O(W)$ linear worker scans across `LocalWorkerPool`, `MPIWorkerPool`, `DaskWorkerPool`, and `RayWorkerPool` with an O(1) `_SlotScheduler` (load buckets + inverted `(slot_name, key) -> set[slot]` cache-affinity index), `idle_capacity` reporting, and single-pass `precomputed_keys` resolution.
- Removed hardcoded mirror index from `pyproject.toml` and pinned `uv.lock` to official PyPI (`https://pypi.org/simple`).
- Upgraded `arrayff.optimize.call_optimization` to use `optimizer.irun` with configurable `logfile`, `trajectory`, `append_trajectory`, and `record_trajectory=False` (avoiding per-step `Atoms.copy()`).

### Fixed
- Fixed driver-side worker cache-mirror divergence (`KeyError: Worker latest/LRU cache miss`) across all worker pools (`SerialWorkerPool`, `LocalWorkerPool`, `MPIWorkerPool`, `DaskWorkerPool`, `RayWorkerPool`) when a task raises an exception after mutating worker cache slots (including LRU read-hit rotations) or when keys rotate / complete out of order under pipelined execution (`max_inflight_per_worker >= 2`), and fixed `RayActorPool.submit()` passing auto-derived `_cache_keys`.
- Fixed `LocalWorkerPool.submit()` to preserve previously queued in-flight tasks in `_buffered` when a worker crashes before send (preventing lost tasks and `iter_ordered_pool` stalls).
- Fixed `get_worker_pool(..., backend="auto")` leaking `prefer_ray_in_auto` into `DaskWorkerPool` when `client` or `scheduler_file` is provided.
- Fixed `iter_ordered_pool()` batch refills to respect `pool.idle_capacity` (preventing oversubmission onto busy slots when `max_inflight_per_worker=1` and filling full multi-slot pipelines on wave 1 when `max_inflight_per_worker>=2`).
- Fixed `DaskWorkerPool(use_actors=True)` broadcast handling (`BroadcastHandle.from_dask_actor` with per-actor `put_broadcast`/`evict_broadcast`, respawn inheritance, and safe external `dask` handle materialization) and inner `_future` completion callback attachment (eliminating fixed 500 µs polling sleeps).
- Fixed chunked `executor_map(..., chunksize > 1)` on distributed backends (`DaskExecutor`, `RayExecutor`) to flatten `BroadcastHandle` arguments to top-level positional args so native `Future`/`ObjectRef` unwrapping works reliably.
- Fixed `LocalWorkerPool.wait_batch()` on POSIX `epoll`/`kqueue` selectors so an idle-slot crash respawns quietly and continues waiting instead of returning `[]` prematurely while tasks remain pending.
- Fixed Python 3.12 POSIX `SharedMemory` `resource_tracker` double-unregister `KeyError` when read-only workers open driver-owned `SharedArrayBundle` segments by introducing untracked read-only POSIX `_posixshmem.shm_open(O_RDONLY)` + `mmap.ACCESS_READ` handles (`track=False` on Python 3.13+).
- Fixed mixed-PBC minimum-image wrapping and spatial search across `arrayff.neighbors` (`_mic.py`, `_list.py`, `pairs.py`, `cache.py`): orthonormalized non-periodic cell rows for tilted mixed-PBC slabs, re-wrapped `MICKDTree(wrapped=True)` into reduced cells, fixed `cutoff == k * L` image-expansion bounds and zero-distance cross-set pairs (`same_set=False`), replaced aggregate-sum heuristics in `half_edge_table()` with an exact multiset bijection check (fixing self-image half-edge mismatches on small primitive cells), and fixed `System.has_pbc` recomputation under `dataclasses.replace` as well as `do()` / `active_indices()` under HIPS `autograd` and 2D PyTorch masks.
- Fixed Monte Carlo, optimization, and CLI correctness (`arrayff.mc`, `arrayff.optimize`, `arrayff.cli`): fixed `LocalEnergy` minimum-image region queries, disabled incremental updates for composition-dependent `EMT(asap_cutoff=True)`, preserved pre-move neighbor topology across rejected Verlet rebuilds, preserved `FixAtoms`, `masses`, `initial_charges`, custom per-atom arrays, exact atom order, tilted `z_bounds` exchange volumes, and total-cell `min_n`/`max_n` invariants across `SwapMove`, `VolumeMove`, and `InsertDeleteMove`, rolled back `ensemble.time` on rejected Metropolis `TimeStampedMove` trials, required 3D PBC for `NPT`, excluded broken `ODE12r`, evaluated fixed endpoints in `aseneb`, switched `call_dimer` to `irun`, kept step 0 with `append_trajectory=True`, and handled `null`/`None` CLI overrides and `arrayff mc` defaults cleanly.
- Fixed electrostatics and PQEq physics & numerical stability (`arrayff.models.electrostatics`): removed spurious intra-atom core–shell Coulomb coupling in `PQEq` (matching Naserifar 2017 `preset="universal"` atomic polarizabilities) and fixed multi-atom external-field relaxation, tracked `NeighborCache._drift` in `PQEq._shell_pairs`, enforced `ReciprocalLattice.cutoff` in `EwaldSolver`/`PMESolver` and `_routing.py` for exact `skin > 0` invariance, added rank-1 shifts in dense/CG periodic solvers for near-singular periodic Hessians, guarded NumPy Krylov fast paths against HIPS `autograd` tracing, prevented `sqrt(0)` NaN gradients and stale warm-start graph reuse in PyTorch MINRES/CG, preserved `CoulombTorch.as_potential()` Ewald/PME settings, and handled empty / empty-periodic `Atoms()` across `QEq`, `PQEq`, `PQEqTorch`, and zero-pair half-edge assembly safely.
- Fixed MEAM, Tersoff, interlayer, ReaxFF, and interface correctness (`arrayff.models`, `arrayff.io`, `arrayff.interfaces`, `arrayff.train`): implemented LAMMPS `delta(i, j)`, exact 1NN/2NN $L1_2$ ($A_3B$) reference pair potentials, exact `ialloy=1` angular-moment weighting, `bkgd_dyn`, and `emb_lin_neg` in `MEAM`/`MEAMTorch` (matching live LAMMPS to $<10^{-9}$ eV); guarded `D = 0` (`SiC_1990.tersoff`), added 21-token `tersoff/mod/c` (`Si.tersoff.modc`) with `c0`, `alpha^m`, `beta` bond-order factor, and `.mod`/`.modc`/`+tersoff.mod` auto-detection, and preserved variant suffixes in `export()`; fixed `ILP`/`KC` zero-pair stress shapes and `mol-id`/`layer`/species cache invalidation; fixed `ReaxFF` skin-only QEq `bincount` dtype and `ReaxFFTorch` `element_map`; fixed isolated/skin-only PyTorch autograd across `Evaluator`, `TorchModel`, `SW`, `Tersoff`, `Vashishta`, `UF3`, `ADP`, and `MEAM`; fixed `TorchModel` under `torch.no_grad()`, `CompositePotential.capabilities`, `ArrayFFCalculator` `free_energy`/`reset()`, `ExternalASEPotential` detached copies preserving arrays/info, and `NequIP` `ForceOutput`/`GradientOutput` `eval()`-mode stress fallback + `evaluate_model` energy-only metrics.

---

## [0.3.0] - 2026-12-21

- **PyPI**: <https://pypi.org/project/arrayff/0.3.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.3.0>

### Added
- **New potentials**: Buckingham, ZBL, EAM/FS (`eam.fs`), Stillinger–Weber (SW), Tersoff, ADP, Vashishta, 2NN-MEAM, 2D interlayer potentials (ILP & Kolmogorov–Crespi), SNAP, and external NequIP adapter (`NequIP` / `NequIPTorch`).
- **Built-in potential data library**: Packaged standard EAM, MEAM, ReaxFF, UF3, SW, Tersoff, ADP, Vashishta, ILP/KC, and SNAP parameter files under `arrayff.data` with automatic name resolution.
- **Unified `element_map` parameter**: Supported across `Potential` and tabulated/library models (`EAM`, `MEAM`, `UF3`, `ReaxFF`, and their `Torch` wrappers) to map potential file indices/labels onto real atomic numbers.
- **Monte Carlo enhancements**:
  - Aligned `TimeStampedMove` (tfMC) with Mees et al. (*Phys. Rev. B* 85, 134301, 2012) Eqs. (11), (23)–(26) and added ASE `FixAtoms` constraint support.
  - Enhanced `GrandCanonical`, `InsertDeleteMove`, and `DisplacementMove` for surface/subsurface GCMC (`FixAtoms` substrate protection, `z_bounds` exchange region, per-move `chemical_potential` / `de_broglie` for multi-species exchange) and added `thermal_de_broglie`.
- **Tutorials**: Added `tutorial/0-Diffusion-tfMC/` (Cu(001) tfMC vs MD), `tutorial/1-Training-Si/` (multi-model training), and `tutorial/2-Adsorption-GCMC-MD/` (Hybrid GCMC–MD on Ni(111)+H and Pd(111)+C+H).

### Changed / Improved
- Significant performance, neighbor-list, and JIT compilation improvements across models and backends.
- Charge equilibration model fixes and comprehensive test coverage.

---

## [0.2.0] - 2026-12-05

- **PyPI**: <https://pypi.org/project/arrayff/0.2.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.2.0>

### Changed
- Major architecture refactor (`Evaluator`, unified `Potential` kernel interface, `CompositePotential`, `NeighborCache`, `TorchModel` / `arrayff.train`, and `arrayff` CLI).
- Added ReaxFF, MEAM, UF3/UF2, QEq/EEM/PQEq, and Monte Carlo samplers (`NVT`, `NPT`, `NVE`, `GrandCanonical`, force-bias/tfMC).
- Compatibility updates for PyTorch 2.13 on Linux and CI hardening.

---

## [0.1.0] - 2026-12-03

- **PyPI**: <https://pypi.org/project/arrayff/0.1.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.1.0>

### Changed
- Compatibility updates for ASE 3.30, expanded optimization tests, dependency updates, and code-quality improvements.

---

## [0.0.2] - 2026-11-03

- **PyPI**: <https://pypi.org/project/arrayff/0.0.2/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.2>

### Added
- ASE helper utilities, expanded unit tests, and updated README documentation.

---

## [0.0.1] - 2026-10-29

- **PyPI**: <https://pypi.org/project/arrayff/0.0.1/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1>

### Added
- Initial multi-backend (`NumPy`, `autograd`, `PyTorch`, `JAX`) force-field framework with pairwise potentials, stress tensor calculation, Verlet neighbor skin, and GitHub Actions CI.

[Unreleased]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.0.2...v0.1.0
[0.0.2]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1
