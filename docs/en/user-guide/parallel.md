# Parallel & HPC Engine (`arrayff.parallel`)

`arrayff.parallel` unifies single-node and multi-node execution behind two
orthogonal protocols so downstream scientific codes write scheduling logic once
and switch backends without code changes.

## Two-Layer Architecture

1. **Stateless Task Executors (`ParallelExecutor`)**:
   - `SerialExecutor`, `ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`
     (always available via hard dependencies).
   - `DaskExecutor`, `RayExecutor`, `MPIExecutor` / `MPISession` (optional extras).
   - High-level helpers: `parallel_map()`, `executor_map()`,
     `iter_ordered()`.
   - Adaptive chunking (`chunksize=None`) batches sub-millisecond items
     automatically, cutting IPC/future overhead by **25×–120×**.
2. **Stateful Persistent Worker Pools (`WorkerPoolProtocol`)**:
   - `SerialWorkerPool`: single-process drop-in reference pool.
   - `LocalWorkerPool`: OS-native `epoll`/`kqueue` (`selectors.DefaultSelector`)
     IPC, protocol-5 raw byte framing, parallel two-phase `/dev/shm` factory
     boot, zero-copy POSIX shared-memory broadcasting (`SharedArrayBundle` with
     untracked read-only worker opens), O(1) cache-affinity scheduling,
     automatic crash respawn, and two-phase parallel shutdown.
   - `MPIWorkerPool` / `MPIWorkerPoolSession`: zero-scheduler-rank SPMD pool
     communicating directly over non-blocking `MPI_Isend` / `MPI_Iprobe` /
     `MPI_Recv` raw byte frames with hardware-tree `MPI_Bcast` startup and
     `scatter(broadcast=True)` over InfiniBand / Omni-Path / RoCE RDMA fabrics.
   - `DaskWorkerPool` / `DaskMPISession`: O(1) callback-driven completion queue,
     optional `coalesce_ms` batching, and optional `use_actors=True` direct
     2-hop Client↔Worker RPCs (with direct actor broadcast staging and callback
     completion) bypassing the central scheduler on the hot path.
   - `RayWorkerPool`: wraps `RayActorPool` under the identical
     `WorkerPoolProtocol` with O(1) cache-affinity routing and Plasma ref
     cleanup.

## Key Abstractions

### O(1) Cache-Affinity Scheduling (`MethodCacheSpec` + `WorkerCacheMixin`)

Declare large read-only arguments (such as force-field parameters, slab
templates, or MLIP weights) with `MethodCacheSpec` and `BroadcastHandle`:

- The driver computes cache keys once per submission (`precomputed_keys`),
  routes the call in $O(1)$ time to an idle worker that already holds that
  key via an inverted `(slot_name, key) -> set[slot]` index, and replaces the
  argument on the wire with the tiny `CACHE_SENTINEL` marker.
- `pool.scatter(arr, broadcast=True)` automatically selects the fastest
  transport per backend: zero-copy POSIX shared memory for `LocalWorkerPool` /
  `ProcessExecutor` / `JoblibExecutor` (both `np.ndarray` and
  `dict[str, np.ndarray]`), hardware `MPI_Bcast` for `MPIWorkerPool`, Plasma
  for `RayWorkerPool`, and single-object `client.scatter(..., broadcast=True)`
  for `DaskWorkerPool`.

### HPC Safety Guards

- **`detect_available_cpus()`**: inspects Linux `os.sched_getaffinity(0)` and
  `SLURM_CPUS_PER_TASK` / `SLURM_CPUS_ON_NODE` rather than blind
  `os.cpu_count()`, preventing severe oversubscription in cgroup-pinned Slurm
  allocations.
- **`limit_threads(n)` / `thread_limit_context(n)`**: pins `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and
  PyTorch threads per worker.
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
| Stateful warm workers (potentials, caches, OTF-KMC, relaxations) | `LocalWorkerPool` (`multiprocessing`) | **`MPIWorkerPoolSession`** (lowest latency, native RDMA) or `DaskWorkerPool(use_mpi=True)` |
| Multi-GPU / heterogeneous dynamic clusters | `RayWorkerPool` | `RayWorkerPool` / `DaskWorkerPool` |

See [Parallel & Slurm HPC Examples](../examples/parallel-hpc.md) and
[Performance & Scaling](performance.md) for runnable code and benchmark data.
