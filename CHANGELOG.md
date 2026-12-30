# Changelog

All notable changes to **ArrayFF** are documented in this file.
Every released version is linked directly to its corresponding [PyPI](https://pypi.org/project/arrayff/) release and GitHub tag.

## Release Overview

| Version | Release Date | PyPI | GitHub Tag | Status |
| --- | --- | --- | --- | --- |
| `0.4.3` | 2026-12-30 | [arrayff 0.4.3](https://pypi.org/project/arrayff/0.4.3/) | [`v0.4.3`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.3) | Published |
| `0.4.2` | 2026-12-24 | [arrayff 0.4.2](https://pypi.org/project/arrayff/0.4.2/) | [`v0.4.2`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.2) | Published |
| `0.4.1` | 2026-12-23 | [arrayff 0.4.1](https://pypi.org/project/arrayff/0.4.1/) | [`v0.4.1`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.1) | Published |
| `0.4.0` | 2026-12-22 | [arrayff 0.4.0](https://pypi.org/project/arrayff/0.4.0/) | [`v0.4.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.0) | Published |
| `0.3.0` | 2026-12-21 | [arrayff 0.3.0](https://pypi.org/project/arrayff/0.3.0/) | [`v0.3.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.3.0) | Published |
| `0.2.0` | 2026-12-05 | [arrayff 0.2.0](https://pypi.org/project/arrayff/0.2.0/) | [`v0.2.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.2.0) | Published |
| `0.1.0` | 2026-12-03 | [arrayff 0.1.0](https://pypi.org/project/arrayff/0.1.0/) | [`v0.1.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.1.0) | Published |
| `0.0.2` | 2026-11-03 | [arrayff 0.0.2](https://pypi.org/project/arrayff/0.0.2/) | [`v0.0.2`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.2) | Published |
| `0.0.1` | 2026-10-29 | [arrayff 0.0.1](https://pypi.org/project/arrayff/0.0.1/) | [`v0.0.1`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1) | Published |

---

## [0.4.3] - 2026-12-30

- **PyPI**: <https://pypi.org/project/arrayff/0.4.3/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.3>

### Added
- **`Capabilities.exact_second_derivatives` & `clear_cache(keep_compiled=...)`**:
  - Added `exact_second_derivatives` on `Capabilities` (marked `False` for `PQEq` and frozen-charge `Electrostatics`/`ReaxFF`), `keep_compiled` keyword forwarding on `clear_cache` across `Electrostatics`, `PQEq`, `PQEqTorch`, `DFTD3`, `DFTD3Torch`, and `MEAM`, `data.weight_key` in CLI default configuration, and `prefer_mpi_in_auto` forwarding in `parallel_map()`.

### Changed
- **External model type-map priority (`DeepMD`, `NequIP`)**: Explicit `type_map` / `type_names` / `chemical_symbol_to_type` takes highest priority, followed by model-inferred mappings, with `species` used only as a fallback (dataset `species` no longer overwrites pretrained model type maps); `DeepMDTorch` and `NequIPTorch` now register the underlying network once as `net`.
- **`arrayff[deepmd]` neighbor extra**: Added `vesin-torch>=0.6` (except `darwin/x86_64`) to the `deepmd` optional dependency extra so `DPA4` / `pt_expt` models use $O(N)$ cell-list neighbor search instead of dense $O(N^2)$ search.
- **Grand-canonical `de_broglie` default (`MoleculeInsertDeleteMove`, `GrandCanonical`)**: `MoleculeInsertDeleteMove` now uses the physical thermal de Broglie wavelength unless `GrandCanonical(de_broglie=...)` is explicitly specified (while keeping `1.0` for atomic `InsertDeleteMove`).
- **Pairwise coincident-atom semantics (`arrayff.models.pairwise`)**: Pairs with `r == 0` inside the cutoff now return `+inf` energy for diverging forms (`GeneralizedLJ`, `Buckingham`, `ZBL`, `PowerRepulsionForm`) and finite `e(0)` (computed on the `(S, S)` grid in the kernel path) for non-diverging forms such as `Morse`, with zero force instead of `0/0` `NaN` forces.
- **Autodiff second-derivative guards (`arrayff.optimize`)**: `compute_vibrations(..., method="autodiff")` and `LanczosSaddleSearch(..., hvp_method="autodiff")` now raise `ScopeError` on potentials with `exact_second_derivatives=False` (frozen-charge `QEq`/`ReaxFF` and `PQEq`), and `hvp_method="auto"` falls back to finite differences.
- **Worker-pool error handling & caching contracts (`arrayff.parallel`)**: Configuring `method_cache_specs` for a worker that does not inherit `WorkerCacheMixin` now raises `TypeError` instead of silently skipping caching; `RayWorkerPool` and `RayActorPool` cancel and respawn actors on task timeout.
- **Resumable downloads (`fetch_potential`)**: Downloads now use per-process/thread `.part.<pid>.<tid>` staging files, fail over across mirrors on checksum mismatch (deleting corrupt files), and hand off incomplete `.part` files to the shared `<filename>.part` path for HTTP `Range` resume on subsequent calls.

### Fixed
- **Numerical stability, physics invariants & external MLIP loading**:
  - Added pure-PyTorch `deepmd.pt.cxx_op` fallback (`_ensure_deepmd_pt_importable`) in `DeepMD` when prebuilt `deepmd-kit` wheels lack `mpich` metadata or hit PyTorch C++ ABI/version mismatches on `libdeepmd_op_pt.so`.
  - Fixed `NequIP` loading of `.nequip.zip` packages via `nequip.model.ModelFromPackage` (unwrap the returned `torch.nn.ModuleDict`) so `r_max`, `type_names`, and `model_dtype` come from the packaged `GraphModel` metadata instead of falling back to `5.0` Å / `float64`.
  - Added backward-compatible `_load_from_state_dict` remapping of legacy `_module.*` keys to `net.*` on `NequIPTorch` and `DeepMDTorch` so pre-0.4.3 checkpoints load cleanly.
  - Stabilized ReaxFF `f1` over-coordination term against `float32` `exp` overflow in forward and backward passes.
  - Fixed `BatchedDimer._rotate` to use the exact Fourier curvature fit and guard stationary eigenmodes while evaluating the base frame once per rotation call.
  - Fixed `BatchedNEB` lazy endpoint initialization and `_trajectory_record` to store cached `energies`/`real_forces` when using a shared calculator.
  - Fixed `harmonic_tst_rate` and quasi-RRHO vibrational entropy against `expm1`/`exp` overflow at low temperature.
  - Fixed `MICKDTree` adaptive `k_probe` doubling for dense periodic cells, exact cutoff boundary inclusion (`<=`), and tilted mixed-PBC `_cell_matches_work` checks.
  - Fixed `adsorbate_strain_energy` to unwrap molecules across periodic boundaries via Prim MST before isolating them, `MoleculeInsertDeleteMove` `z_bounds`/paired-proposal/`FixCartesian` handling, and `ForceBiasMove` triclinic partial-`FixCartesian` wrap teleportation while preserving non-Cartesian constraints in non-Metropolis mode.
  - Fixed Krylov solvers to warn with `AccuracyWarning` and fall back to quadratic energy evaluation when unconverged, propagated averaged `charges` in `CommitteePotential.evaluate_batch`, and added `PQEq` shell warm-starting with cached core-core neighbor tables and a NumPy pair-kernel fast path.
  - Fixed `SharedArrayBundle` mutable cache isolation (`readonly=False` returns copies), `LocalWorkerPool`/`MPIWorkerPool` `cancel_pending()` draining and `iter_*_pool` progress checks, `DaskMPISession` thread pinning to skip the driver rank, `DaskWorkerPool` per-task timeout expiry, `MPIWorkerPool` deferred broadcast evictions, `_APPLIED_TPCTL_BUDGET` synchronization, and `JoblibExecutor` single-chunk in-process fallback leaking worker state onto the driver process.

### Documentation
- Refreshed `README.md` and bilingual performance guides (`docs/en/user-guide/performance.md`, `docs/zh/user-guide/performance.md`) with pinned 1-core latencies and 2/4/8-core parallel efficiencies across all **29 registered potential specs** (including `Mie`, `PowerRepulsion`, `Vashishta`, `PQEq`, `EEM`, `hybrid`, `NequIP-OAM-S-0.2`, and `DPA4-Nano-OMat24`), added a `4P + 4E` big.LITTLE scaling analysis, refreshed the 1-core Si supercell benchmark table (`64–1,000` atoms, 13 models), synchronized registered spec counts (`29`) across `README.md` and `docs/{en,zh}/index.md`, and documented pairwise coincident-atom behavior in `README.md` Limitations.

---

## [0.4.2] - 2026-12-24

- **PyPI**: <https://pypi.org/project/arrayff/0.4.2/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.2>

### Added
- **Pairwise Mie & soft-core `PowerRepulsion` potentials (`arrayff.models.pairwise`)**:
  - Added multi-backend `Mie` / `MieTorch` (`"mie"`, generalized `(m, n)` exponents, shifted/unshifted cutoffs, analytic forces/stress, `batched=True`) and `PowerRepulsion` / `PowerRepulsionTorch` (`"power_repulsion"`, soft-core steric repulsion for fast adsorbate/coadsorbate screening, `batched=True`).
- **DeePMD-kit MLIP interface, `CommitteePotential` & unified pretrained model hub (`arrayff.models.external.deepmd`, `arrayff.models.committee`, `arrayff.data.remote`, `arrayff fetch` CLI)**:
  - Added `DeepMD` / `DeepMDTorch` (`"deepmd"`, supporting `.pb`/`.pth`/`.pt2` models and optional `deepmd` extra, bringing the registry to 29 registered specs) and `CommitteePotential` for ensemble energy/force uncertainty quantification.
  - Added `arrayff.data.remote` (`REMOTE_POTENTIALS`, `fetch_potential`, `list_remote_potentials` across 18 curated foundation MLIP entries spanning `NequIP-OAM-0.1`/`0.2` (`CC-BY-4.0`) and `DPA4-OMat24`/`OMol25` (`CC-BY-NC-4.0` license notice); CN mirror routing `ARRAYFF_MIRROR`, offline cache search `ARRAYFF_MODEL_DIRS`, SHA-256 verification, and `arrayff fetch` CLI subcommand).
- **Batched NEB, Dimer & Lanczos saddle search (`arrayff.optimize`)**:
  - Added `BatchedNEB`, `BatchedDimer`, `LanczosSaddleSearch`, `compute_vibrations`, and `harmonic_tst_rate`, plus keyword-only `nsteps` metadata on `OptimizationResult` (100% backward-compatible).
- **Zero-`MPI_Init` auto-MPI detection (`arrayff.parallel`)**:
  - Added `mpi_world_size_hint()` inspecting standard MPI launcher environment variables (`OMPI_COMM_WORLD_SIZE`, `PMI_SIZE`, `PMIX_SIZE`, `SLURM_NTASKS`, `MV2_COMM_WORLD_SIZE`, `MPI_LOCALNRANKS`) without triggering `MPI_Init()`, and `prefer_mpi_in_auto` in `resolve_engine()` / `get_worker_pool()`.

---

## [0.4.1] - 2026-12-23

- **PyPI**: <https://pypi.org/project/arrayff/0.4.1/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.4.1>

### Added
- **LAMMPS tabulated pair potentials & `hybrid/overlay` loader (`TabulatedPair`, `load_lammps_hybrid`)**:
  - Added `arrayff.io.table` (`TableSection`, `read_table`, `write_table`) supporting LAMMPS `pair_style table` (`R` and `RSQ` grids, `LINEAR` and `SPLINE` interpolation, `N`/`R`/`RSQ`/`FPRIME` header keywords).
  - Added multi-backend `TabulatedPair` (registered as `"table"` / `"tabulated"`, `pads_pairs=True`, analytic forces/stress, per-atom energies, batched evaluation) and `ZBL(pairs=...)` pair-scoped switching.
  - Added `load_lammps_hybrid` (registered as `"hybrid"`) to load LAMMPS `pair_style hybrid/overlay` scripts combining `zbl`, `snap`, `table`, and pairwise terms; bundled `He_He_JW2013.table` and `W_He_JW2013.table` under `arrayff/data/snap/` (bringing the bundled library to 143 files across 11 families) so `W_2940_2017_2_He_JW2013.snap` matches live LAMMPS to `<1e-9` eV.
- **Full tri-layer `ILP` (`ilp/tmd`) support**: Added automatic 3D sublayer inference and 6-neighbor cyclic sublayer normal construction in `arrayff.models.interlayer` (`ILP(style="auto"|"graphene"|"tmd", sublayers=...)`), supporting `MoS2.ILP` and `TMD.ILP` (validated against live LAMMPS `ilp/tmd` to `<1e-10` eV and eV/Å) with full `ILPTorch` compatibility.
- **MEAM short-range `zbl(i,j)` blending & `erose_form=1`**: Implemented LAMMPS short-range ZBL screening blend and `erose_form=1` universal EOS in `MEAM` and `MEAMTorch` (validated against live LAMMPS to `<1e-10` eV).
- **MPI >2 GiB transparent chunking (`arrayff.parallel.backends.mpi`)**: Added automatic 1 GiB chunked framing for point-to-point sends/receives and broadcasts (`_mpi_bcast_bytes`, `_mpi_bcast_bytes_hier`, `_mpi_isend_bytes`, `_mpi_send_bytes`, `_mpi_recv_bytes_*`) exceeding 32-bit MPI counts, with zero framing overhead on messages `<= 1 GiB`.
- **Registry alias routing (`canonical_name`)**: `build_potential`, `ArrayFFCalculator`, `TorchModel`, and `export_targets` now accept registered aliases (e.g. `d3={...}`, `buckingham={...}`, `coulomb={...}`) as well as canonical names and raise `ValueError` on conflicting canonical + alias kwargs.

### Fixed
- **Crash, `SIGSEGV`, deadlock, and empty-system safety**:
  - Fixed read-only POSIX shared memory lifetime (`SharedArrayBundle` keeps its underlying `mmap` alive while views reference it, preventing `SIGSEGV` after close/GC); added `BroadcastHandle.released` property.
  - Fixed `LocalWorkerPool` spawn/respawn deadlock on large payloads (non-blocking `selectors` send/receive loop, bounded respawn draining, `_spawn_worker` leak cleanup, explicit `WorkerLostError` propagation).
  - Hardened empty-system (`len(atoms) == 0`) handling across `EwaldSolver`, `PMESolver`, `DFTD3`, `EAM`, `ADP`, `EMT`, and spline interpolation (`interp.py`).
- **Physics, math, statistics, and `NaN` correctness**:
  - Fixed `EAMTorch` / `ADPTorch` cubic-spline boundary derivatives (`not-a-knot`) and parameter-gradient stability.
  - Fixed `MonteCarlo` (`SwapMove` Hastings ratio for `bonded_only=True`, `InsertDeleteMove` cross-boundary periodic `z_bounds` wrapping and tilted `cell[2]` validation, `NPT` `VolumeMove` fractional coordinate scaling, `TimeStampedMove` `FixAtoms` zero-displacement protection, `GrandCanonical` zero-temperature/empty-species edge cases).
  - Fixed `ReaxFF` angle & torsion division-by-zero / `acos(±1)` `NaN` gradients at linear/coplanar geometries, and `DFTD3` `r=0` / zero-pair damping guards.
  - Enabled JAX `jax_enable_x64` reliably on backend initialization and guarded `MEAM` 2NN empty-triplet and symmetry handling.
  - Fixed `Tersoff/ZBL` to use LAMMPS Devanathan-1998 ZBL constants (improving `SiC.tersoff.zbl` live LAMMPS Energy MAE from `1.14e-08` to `5.33e-15` eV/atom and Force RMSE from `1.56e-07` to `1.10e-13` eV/Å) and added sparse-triple support (`SiCGe.tersoff`) in `TersoffTorch`.
  - Fixed `SNAP` `r <= rmin0` clamping and LAMMPS `sgn(sin(theta0))` sign convention (improving `InP_JCPA2020` live LAMMPS Force RMSE from `1.00e-10` to `4.35e-15` eV/Å) and added `SNAP(ignore_missing=True)` plus `.snap` script `pair_coeff` parsing.
  - Fixed `Vashishta` empty 2-body pairs skipping 3-body terms and `EMT` `_cutoff_for`/`_derived` honoring explicit `cutoff`.
- **Differentiable training, electrostatics, interfaces, optimization, and I/O**:
  - Fixed `ReaxFF`, `QEq`, and `EEM` `"frozen"` charge response to detach geometry only (preserving Hellmann-Feynman / LAMMPS forces while keeping exact parameter gradients in `ReaxFFTorch`, `QEqTorch`, and `EEMTorch`), fixed multi-`Z` same-symbol `ReaxFFTorch` mapping, forwarded `QEqTorch`/`EEMTorch` solver/PME kwargs, fixed `PQEqTorch` double `element_map` application & eval-mode implicit solve skip, added `allow_unused=True` in `TorchPotential.forces_tensor`, positive-value validation in `PairwiseTorch`, `UF` `ridge_fit` `*Torch` and non-periodic cluster support, `CompositePotential.capabilities.batched = False`, and `Evaluator._autodiff` key trimming (`want`).
  - Fixed `PQEq` constrained iterative solver (`_numpy_projected_pcg` -> `_numpy_projected_pminres` -> dense fallback), unified warm starts, and explicit `NotImplementedError` on mixed PBC; fixed `PMESolver` monotonic accuracy scaling (`h_alpha`), `256**3` grid-cap warning, and NumPy `float32` precision preservation across `PMESolver` and `QEq`/`EEM` Krylov solvers.
  - Fixed `ArrayFFCalculator.check_state` tracking of `("mol-id", "mol_id", "layer", "sublayer")`, `ExternalASEPotential` calculator reset on geometry changes, and `NequIP` `type_names` inference, `skin > 0` edge filtering, and missing-`"energies"` `ScopeError`.
  - Fixed `call_optimization` / `call_dimer` trajectory recording at exact `R0` (including forces on frame 0), `evaluate_model` unlabeled batch `NaN` prevention, and `Trainer` `LossCoeffScheduler` CSV logging & early-stopping reset on stage transitions.
  - Fixed I/O round-trip fidelity across `export`, `eam_setfl` (reject `is_fs=True`), `reaxff_ffield` (warn on duplicate symbols), `uf3` (warn on nonzero `onebody`), `Tersoff` variant suffix checks, explicit `LJ` cutoffs, `MorseTorch`/`LJ93Torch`/`BuckinghamTorch`/`QEq`/`EEM` JSON metadata preservation, `.snap` export pairs, and full `repr(float(v))` precision across text writers.
- **Parallel backends, core dispatch, and neighbor caches**:
  - Hardened `RayWorkerPool` (released handle checks, hosted-mode `max_concurrency=1`, init failure cleanup, `_close_worker` before `ray.kill`, `BaseException` handling in `run_one`), `DaskWorkerPool` (`_SlotUninitializedError` recovery, actor locking, `_attach_cb=False` for `run_one`, callback dedup, queue cleanup, `BroadcastHandle` unwrap in `DaskExecutor.map(chunksize=1)`), and `JoblibExecutor` / `dispatch` (caller-owned handle preservation, `resolve_broadcast`, pending-future cancellation on `BaseException`, init-cache cap).
  - Fixed `do("arange", ...)` integer dtype preservation on torch/numpy, `BSpline.is_uniform` `stop > start` guard, `_edge_codes` `int64` overflow fallback, and `NeighborCache` `_memo_get` (`mol_id`/`sublayer` hashing) & `_absorb_wrap` table deduplication.

### Documentation
- Comprehensive documentation audit and bilingual (`docs/en/`, `docs/zh/`) expansion: fixed `DFTD3` two-body scope & 94-element (`Z=1–94`) preset listing, `TimeStampedMove` mass-scaling exponent & `MCRunResult.time` ASE time units, `tutorial/0-Diffusion-tfMC/tfMC.md` statistical-mechanics equations, `docs/zh/index.md` hero cards HTML, `mkdocs.yml` `pymdownx.emoji` Material SVG icon rendering (plus a strict post-build HTML check in `.github/workflows/docs.yml`), `PQEq(preset="universal")` coverage, export suffix tables, neighbor API descriptions, known limitations, broken tutorial links, and runnable examples; added dedicated guides and API references for training/export, optimization/MIC geometry, LAMMPS accuracy validation, bundled potentials, and tutorials; updated counts and capabilities for `0.4.1` (26 registered specs, 143 bundled files, `TabulatedPair`, `load_lammps_hybrid`, `ILP` `ilp/tmd`, `MEAM` `zbl`/`erose_form=1`, MPI >2 GiB chunking, updated live LAMMPS accuracy table); streamlined `README.md` and synchronized `CHANGELOG.md` with published PyPI releases.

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
