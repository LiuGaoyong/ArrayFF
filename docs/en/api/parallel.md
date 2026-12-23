# Parallel Engine (`arrayff.parallel`)

## Factories & Environment Detection

::: arrayff.parallel.registry
    options:
      members:
        - detect_available_cpus
        - compute_worker_slots
        - get_executor
        - get_worker_pool
        - in_worker_process
        - mark_worker_process

## High-Level Dispatch & Ordered Streaming

::: arrayff.parallel.dispatch
    options:
      members:
        - parallel_map
        - executor_map

::: arrayff.parallel.streaming
    options:
      members:
        - iter_ordered
        - iter_ordered_pool
        - iter_ordered_joblib
        - iter_ordered_ray_pool

## Protocols, Broadcasting & Caching

::: arrayff.parallel.protocol
    options:
      members:
        - ExecutorCapabilities
        - BroadcastHandle
        - MethodCacheSpec
        - WorkerCacheMixin
        - ParallelExecutor
        - WorkerPoolProtocol
        - resolve_broadcast
        - clear_broadcast_cache

## Local & Joblib Backends

::: arrayff.parallel.backends.local
    options:
      members:
        - SerialExecutor
        - ThreadExecutor
        - ProcessExecutor
        - SerialWorkerPool
        - LocalWorkerPool

::: arrayff.parallel.backends.joblib.JoblibExecutor

## Distributed Backends (MPI, Dask, Ray)

::: arrayff.parallel.backends.mpi
    options:
      members:
        - MPIExecutor
        - MPISession
        - MPIWorkerPool
        - MPIWorkerPoolSession
        - is_mpi_driver

::: arrayff.parallel.backends.dask
    options:
      members:
        - DaskExecutor
        - DaskSession
        - DaskWorkerPool
        - DaskMPISession
        - bootstrap_dask_mpi

::: arrayff.parallel.backends.ray
    options:
      members:
        - RayExecutor
        - RaySession
        - RayActorPool
        - RayWorkerPool
        - StatelessRayPool

## Thread Control, Shared Memory & Reordering

::: arrayff.parallel.threads
    options:
      members:
        - limit_threads
        - thread_limit_context
        - apply_thread_budget
        - get_thread_budget
        - isolate_ase_mpi

::: arrayff.parallel.shm
    options:
      members:
        - SharedArrayBundle
        - SharedArrayRef
        - resolve_shared_arrays
        - clear_shared_array_cache

::: arrayff.parallel.streaming.ReorderBuffer
