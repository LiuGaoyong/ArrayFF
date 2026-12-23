# Parallel & HPC Engine (`arrayff.parallel`)

`arrayff.parallel` unifies single-node and multi-node execution behind two
orthogonal protocols so downstream scientific codes write scheduling logic once
and switch backends without code changes.

## Two-Layer Architecture

1. **Stateless Task Executors (`ParallelExecutor`)**:
   - Built-in via hard dependencies: `SerialExecutor`, `ThreadExecutor`,
     `ProcessExecutor`, `JoblibExecutor` (with optional `state_factory` per
     worker).
   - Optional distributed backends: `DaskExecutor` (`DaskSession`),
     `RayExecutor` (`RaySession`), `MPIExecutor` / `MPISession` (using
     two-level node-aware hierarchical raw-byte `MPI_Bcast` for shared state).
   - Unified factory & helpers: `get_executor(backend=...)`, `parallel_map()`,
     `executor_map()`, `iter_ordered()`, `ReorderBuffer`.
   - Adaptive chunking (`chunksize=None`) batches sub-millisecond items
     automatically across `ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`,
     `DaskExecutor`, `RayExecutor`, `executor_map`, and `parallel_map`, cutting
     IPC/future overhead by **25×–120×**.
2. **Stateful Persistent Worker Pools (`WorkerPoolProtocol`)**:
   - Constructed directly or via `get_worker_pool(factory, backend=...)`.
   - `SerialWorkerPool`: single-process drop-in reference pool.
   - `LocalWorkerPool`: OS-native `epoll`/`kqueue` (`selectors.DefaultSelector`)
     IPC, Pickle protocol-5 raw byte framing, parallel two-phase `/dev/shm`
     factory boot, zero-copy POSIX shared-memory broadcasting
     (`SharedArrayBundle` with untracked read-only worker opens preventing
     Python 3.12 `resource_tracker` races), $O(1)$ cache-affinity scheduling,
     `submit_many`, automatic crash respawn, and two-phase parallel shutdown.
   - `MPIWorkerPool` / `MPIWorkerPoolSession`: zero-scheduler-rank SPMD pool
     communicating directly over non-blocking `MPI_Isend` and MPI-3 matched
     `Mprobe`/`Improbe`/`Message.Recv` raw protocol-5 byte frames, **two-level
     node-aware hierarchical `MPI_Bcast`** (`MPI.COMM_TYPE_SHARED` intra-node
     SHM + single-per-node inter-node RDMA leader broadcast, cutting 80 MB
     128-rank broadcast time by **91×–109×**), transparent 1 GiB chunking for
     serialized messages exceeding 2 GiB (with zero framing overhead for normal
     messages $\le 1$ GiB), large-send rendezvous backpressure, and automatic
     worker broadcast eviction on handle exit.
   - `DaskWorkerPool` / `DaskMPISession` (`bootstrap_dask_mpi()`): $O(1)$
     callback-driven completion queue, single-bundle factory scatter, optional
     `coalesce_ms` batching, and optional `use_actors=True` direct 2-hop
     Client↔Worker RPCs (with per-actor broadcast staging and callback
     completion) bypassing the central scheduler on the hot path.
   - `RayWorkerPool`: wraps `RayActorPool` under `WorkerPoolProtocol` with
     $O(1)$ cache-affinity routing, `submit_many`, and Plasma ref cleanup.

## Key Abstractions

### $O(1)$ Cache-Affinity Scheduling (`MethodCacheSpec` + `WorkerCacheMixin`)

Declare large read-only arguments (such as force-field parameters, slab
templates, or MLIP weights) with `MethodCacheSpec` and `BroadcastHandle`:

- The driver computes cache keys once per submission (`precomputed_keys`),
  routes the call in $O(1)$ time to an idle worker that already holds that
  key via an inverted `(slot_name, key) -> set[slot]` index (`_SlotScheduler`),
  and replaces the argument on the wire with the tiny `CACHE_SENTINEL` marker.
- `pool.scatter(value, broadcast=True)` automatically selects the fastest
  transport per backend: zero-copy POSIX shared memory for `LocalWorkerPool` /
  `ProcessExecutor` / `JoblibExecutor` (both `np.ndarray` and
  `dict[str, np.ndarray]`), two-level node-aware `MPI_Bcast` for
  `MPIWorkerPool`, Plasma for `RayWorkerPool`, per-actor broadcast staging for
  `DaskWorkerPool(use_actors=True)`, and `client.scatter(..., broadcast=True)`
  for standard `DaskWorkerPool`.

### HPC Safety Guards

- **`detect_available_cpus()`**: inspects Linux `os.sched_getaffinity(0)` and
  `SLURM_CPUS_PER_TASK` / `SLURM_CPUS_ON_NODE` rather than blind
  `os.cpu_count()`, preventing severe oversubscription in cgroup-pinned Slurm
  allocations.
- **`limit_threads(n)` / `thread_limit_context(n)` / `apply_thread_budget()`**:
  pins `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`, and PyTorch threads per worker.
- **`isolate_ase_mpi()`**: prevents ASE from binding `MPI.COMM_WORLD` inside
  task-parallel `mpi4py` or `dask-mpi` workers (including ASE >= 3.30
  `ASE_PARALLEL_WORLD_HOOK`).
- **`in_worker_process()`**: allows nested libraries to fall back safely to
  serial execution inside outer worker pools.

## Choosing the Right Backend

| Workload Pattern | Single Node | Multi-Node Slurm HPC |
| --- | --- | --- |
| Stateless NumPy / I/O batch (releases GIL) | `ThreadExecutor` (`thread`) | — |
| Stateless CPU batch, large read-only arrays | `ProcessExecutor` / `JoblibExecutor` | `MPISession` / `MPIExecutor` |
| Stateful warm workers (potentials, caches, OTF-KMC, relaxations) | `LocalWorkerPool` (`multiprocessing`) | **`MPIWorkerPoolSession`** (lowest latency, native RDMA) or `DaskWorkerPool(use_mpi=True, use_actors=True)` |
| Multi-GPU / heterogeneous dynamic clusters | `RayWorkerPool` | `RayWorkerPool` / `DaskWorkerPool` |

See [Parallel & Slurm HPC Examples](../examples/parallel-hpc.md) and
[Performance & Scaling](performance.md) for runnable code and benchmark data.
