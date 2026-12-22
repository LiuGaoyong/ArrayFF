# Parallel Engine (`arrayff.parallel`)

## Factories & Environment Detection

::: arrayff.parallel.registry
    options:
      members:
        - detect_available_cpus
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
        - parallel_starmap
        - parallel_map_unordered

::: arrayff.parallel.streaming
    options:
      members:
        - iter_ordered
        - iter_ordered_pool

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
        - DaskWorkerPool
        - DaskMPISession
        - bootstrap_dask_mpi

::: arrayff.parallel.backends.ray
    options:
      members:
        - RayExecutor
        - RayActorPool
        - RayWorkerPool

## Thread Control, Shared Memory & Reordering

::: arrayff.parallel.threads
    options:
      members:
        - limit_threads
        - thread_limit_context
        - isolate_ase_mpi

::: arrayff.parallel.shm
    options:
      members:
        - SharedArrayBundle
        - SharedArrayRef
        - resolve_shared_arrays

::: arrayff.parallel.streaming.ReorderBuffer
