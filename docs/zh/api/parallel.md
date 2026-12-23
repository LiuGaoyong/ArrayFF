# 并行引擎（`arrayff.parallel`）

## 工厂函数与运行环境探测

::: arrayff.parallel.registry
    options:
      members:
        - detect_available_cpus
        - compute_worker_slots
        - get_executor
        - get_worker_pool
        - in_worker_process
        - mark_worker_process

## 高层分发与有界保序流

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

## 抽象协议、广播句柄与缓存亲和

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

## 单机本地与 Joblib 后端

::: arrayff.parallel.backends.local
    options:
      members:
        - SerialExecutor
        - ThreadExecutor
        - ProcessExecutor
        - SerialWorkerPool
        - LocalWorkerPool

::: arrayff.parallel.backends.joblib.JoblibExecutor

## 分布式多节点后端（MPI、Dask、Ray）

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

## 线程固定、共享内存与保序缓冲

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
