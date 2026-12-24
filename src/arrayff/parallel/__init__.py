"""Unified parallel execution layer for ArrayFF and downstream packages.

Lazily re-exports thread pinning, runtime detection, Future executors
(``serial``, ``thread``, ``multiprocessing``, ``joblib``, optional ``ray``,
``dask``, ``dask-mpi``, ``mpi``), read-only broadcast handles, bounded
streaming reorderers, persistent stateful worker pools, and POSIX shared
memory array transport.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.parallel.backends.dask import (
        DaskExecutor,
        DaskMPISession,
        DaskSession,
        DaskWorkerPool,
        bootstrap_dask_mpi,
    )
    from arrayff.parallel.backends.joblib import JoblibExecutor
    from arrayff.parallel.backends.local import (
        LocalWorkerPool,
        ProcessExecutor,
        SerialExecutor,
        SerialWorkerPool,
        ThreadExecutor,
        get_worker_state,
    )
    from arrayff.parallel.backends.mpi import (
        MPIExecutor,
        MPISession,
        MPIWorkerPool,
        MPIWorkerPoolSession,
        is_mpi_driver,
    )
    from arrayff.parallel.backends.ray import (
        RayActorPool,
        RayExecutor,
        RaySession,
        RayWorkerPool,
        StatelessRayPool,
        create_local_actor,
        ensure_ray_initialized,
        ray_wait_ready,
    )
    from arrayff.parallel.dispatch import executor_map, parallel_map
    from arrayff.parallel.protocol import (
        CACHE_SENTINEL,
        ActorPoolProtocol,
        BroadcastHandle,
        ExecutorCapabilities,
        MethodCacheSpec,
        ParallelExecutor,
        WorkerCacheMixin,
        WorkerPoolProtocol,
        clear_broadcast_cache,
        resolve_broadcast,
    )
    from arrayff.parallel.registry import (
        EXECUTOR_BACKENDS,
        WORKER_ENV_VAR,
        WORKER_POOL_BACKENDS,
        compute_worker_slots,
        dask_available,
        dask_mpi_available,
        detect_available_cpus,
        get_executor,
        get_worker_pool,
        in_worker_process,
        joblib_available,
        mark_worker_process,
        mpi_available,
        mpi_world_size_hint,
        normalize_backend,
        ray_available,
        require_dask,
        require_dask_mpi,
        require_joblib,
        require_mpi,
        require_ray,
        resolve_engine,
    )
    from arrayff.parallel.shm import (
        SharedArrayBundle,
        SharedArrayRef,
        clear_shared_array_cache,
        resolve_shared_arrays,
    )
    from arrayff.parallel.streaming import (
        ReorderBuffer,
        iter_ordered,
        iter_ordered_joblib,
        iter_ordered_pool,
        iter_ordered_ray_pool,
        iter_unordered,
        iter_unordered_pool,
    )
    from arrayff.parallel.threads import (
        ASE_PARALLEL_WORLD_HOOK,
        DEFAULT_THREAD_ENV,
        apply_thread_budget,
        get_thread_budget,
        isolate_ase_mpi,
        limit_threads,
        thread_limit_context,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    # threads
    "ASE_PARALLEL_WORLD_HOOK": (
        "arrayff.parallel.threads",
        "ASE_PARALLEL_WORLD_HOOK",
    ),
    "DEFAULT_THREAD_ENV": ("arrayff.parallel.threads", "DEFAULT_THREAD_ENV"),
    "apply_thread_budget": ("arrayff.parallel.threads", "apply_thread_budget"),
    "get_thread_budget": ("arrayff.parallel.threads", "get_thread_budget"),
    "isolate_ase_mpi": ("arrayff.parallel.threads", "isolate_ase_mpi"),
    "limit_threads": ("arrayff.parallel.threads", "limit_threads"),
    "thread_limit_context": (
        "arrayff.parallel.threads",
        "thread_limit_context",
    ),
    # protocol
    "ActorPoolProtocol": ("arrayff.parallel.protocol", "ActorPoolProtocol"),
    "BroadcastHandle": ("arrayff.parallel.protocol", "BroadcastHandle"),
    "CACHE_SENTINEL": ("arrayff.parallel.protocol", "CACHE_SENTINEL"),
    "ExecutorCapabilities": (
        "arrayff.parallel.protocol",
        "ExecutorCapabilities",
    ),
    "MethodCacheSpec": ("arrayff.parallel.protocol", "MethodCacheSpec"),
    "ParallelExecutor": ("arrayff.parallel.protocol", "ParallelExecutor"),
    "WorkerCacheMixin": ("arrayff.parallel.protocol", "WorkerCacheMixin"),
    "WorkerPoolProtocol": ("arrayff.parallel.protocol", "WorkerPoolProtocol"),
    "clear_broadcast_cache": (
        "arrayff.parallel.protocol",
        "clear_broadcast_cache",
    ),
    "resolve_broadcast": ("arrayff.parallel.protocol", "resolve_broadcast"),
    # registry
    "EXECUTOR_BACKENDS": ("arrayff.parallel.registry", "EXECUTOR_BACKENDS"),
    "WORKER_ENV_VAR": ("arrayff.parallel.registry", "WORKER_ENV_VAR"),
    "WORKER_POOL_BACKENDS": (
        "arrayff.parallel.registry",
        "WORKER_POOL_BACKENDS",
    ),
    "compute_worker_slots": (
        "arrayff.parallel.registry",
        "compute_worker_slots",
    ),
    "dask_available": ("arrayff.parallel.registry", "dask_available"),
    "dask_mpi_available": ("arrayff.parallel.registry", "dask_mpi_available"),
    "detect_available_cpus": (
        "arrayff.parallel.registry",
        "detect_available_cpus",
    ),
    "get_executor": ("arrayff.parallel.registry", "get_executor"),
    "get_worker_pool": ("arrayff.parallel.registry", "get_worker_pool"),
    "in_worker_process": ("arrayff.parallel.registry", "in_worker_process"),
    "joblib_available": ("arrayff.parallel.registry", "joblib_available"),
    "mark_worker_process": (
        "arrayff.parallel.registry",
        "mark_worker_process",
    ),
    "mpi_available": ("arrayff.parallel.registry", "mpi_available"),
    "mpi_world_size_hint": (
        "arrayff.parallel.registry",
        "mpi_world_size_hint",
    ),
    "normalize_backend": ("arrayff.parallel.registry", "normalize_backend"),
    "ray_available": ("arrayff.parallel.registry", "ray_available"),
    "require_dask": ("arrayff.parallel.registry", "require_dask"),
    "require_dask_mpi": ("arrayff.parallel.registry", "require_dask_mpi"),
    "require_joblib": ("arrayff.parallel.registry", "require_joblib"),
    "require_mpi": ("arrayff.parallel.registry", "require_mpi"),
    "require_ray": ("arrayff.parallel.registry", "require_ray"),
    "resolve_engine": ("arrayff.parallel.registry", "resolve_engine"),
    # dispatch
    "executor_map": ("arrayff.parallel.dispatch", "executor_map"),
    "parallel_map": ("arrayff.parallel.dispatch", "parallel_map"),
    # local backend
    "LocalWorkerPool": ("arrayff.parallel.backends.local", "LocalWorkerPool"),
    "ProcessExecutor": ("arrayff.parallel.backends.local", "ProcessExecutor"),
    "SerialExecutor": ("arrayff.parallel.backends.local", "SerialExecutor"),
    "SerialWorkerPool": (
        "arrayff.parallel.backends.local",
        "SerialWorkerPool",
    ),
    "ThreadExecutor": ("arrayff.parallel.backends.local", "ThreadExecutor"),
    "get_worker_state": (
        "arrayff.parallel.backends.local",
        "get_worker_state",
    ),
    # joblib backend
    "JoblibExecutor": ("arrayff.parallel.backends.joblib", "JoblibExecutor"),
    # ray backend
    "RayActorPool": ("arrayff.parallel.backends.ray", "RayActorPool"),
    "RayExecutor": ("arrayff.parallel.backends.ray", "RayExecutor"),
    "RaySession": ("arrayff.parallel.backends.ray", "RaySession"),
    "RayWorkerPool": ("arrayff.parallel.backends.ray", "RayWorkerPool"),
    "StatelessRayPool": ("arrayff.parallel.backends.ray", "StatelessRayPool"),
    "create_local_actor": (
        "arrayff.parallel.backends.ray",
        "create_local_actor",
    ),
    "ensure_ray_initialized": (
        "arrayff.parallel.backends.ray",
        "ensure_ray_initialized",
    ),
    "ray_wait_ready": ("arrayff.parallel.backends.ray", "ray_wait_ready"),
    # dask & dask-mpi backends
    "DaskExecutor": ("arrayff.parallel.backends.dask", "DaskExecutor"),
    "DaskMPISession": ("arrayff.parallel.backends.dask", "DaskMPISession"),
    "DaskSession": ("arrayff.parallel.backends.dask", "DaskSession"),
    "DaskWorkerPool": ("arrayff.parallel.backends.dask", "DaskWorkerPool"),
    "bootstrap_dask_mpi": (
        "arrayff.parallel.backends.dask",
        "bootstrap_dask_mpi",
    ),
    # mpi backend
    "MPIExecutor": ("arrayff.parallel.backends.mpi", "MPIExecutor"),
    "MPISession": ("arrayff.parallel.backends.mpi", "MPISession"),
    "MPIWorkerPool": ("arrayff.parallel.backends.mpi", "MPIWorkerPool"),
    "MPIWorkerPoolSession": (
        "arrayff.parallel.backends.mpi",
        "MPIWorkerPoolSession",
    ),
    "is_mpi_driver": ("arrayff.parallel.backends.mpi", "is_mpi_driver"),
    # streaming
    "ReorderBuffer": ("arrayff.parallel.streaming", "ReorderBuffer"),
    "iter_ordered": ("arrayff.parallel.streaming", "iter_ordered"),
    "iter_ordered_joblib": (
        "arrayff.parallel.streaming",
        "iter_ordered_joblib",
    ),
    "iter_ordered_pool": ("arrayff.parallel.streaming", "iter_ordered_pool"),
    "iter_ordered_ray_pool": (
        "arrayff.parallel.streaming",
        "iter_ordered_ray_pool",
    ),
    "iter_unordered": ("arrayff.parallel.streaming", "iter_unordered"),
    "iter_unordered_pool": (
        "arrayff.parallel.streaming",
        "iter_unordered_pool",
    ),
    # shm
    "SharedArrayBundle": ("arrayff.parallel.shm", "SharedArrayBundle"),
    "SharedArrayRef": ("arrayff.parallel.shm", "SharedArrayRef"),
    "clear_shared_array_cache": (
        "arrayff.parallel.shm",
        "clear_shared_array_cache",
    ),
    "resolve_shared_arrays": ("arrayff.parallel.shm", "resolve_shared_arrays"),
}

__all__ = [
    "ASE_PARALLEL_WORLD_HOOK",
    "ActorPoolProtocol",
    "BroadcastHandle",
    "CACHE_SENTINEL",
    "DEFAULT_THREAD_ENV",
    "DaskExecutor",
    "DaskMPISession",
    "DaskSession",
    "DaskWorkerPool",
    "EXECUTOR_BACKENDS",
    "ExecutorCapabilities",
    "JoblibExecutor",
    "LocalWorkerPool",
    "MPIExecutor",
    "MPISession",
    "MPIWorkerPool",
    "MPIWorkerPoolSession",
    "MethodCacheSpec",
    "ParallelExecutor",
    "ProcessExecutor",
    "RayActorPool",
    "RayExecutor",
    "RaySession",
    "RayWorkerPool",
    "ReorderBuffer",
    "SerialExecutor",
    "SerialWorkerPool",
    "SharedArrayBundle",
    "SharedArrayRef",
    "StatelessRayPool",
    "ThreadExecutor",
    "WORKER_ENV_VAR",
    "WORKER_POOL_BACKENDS",
    "WorkerCacheMixin",
    "WorkerPoolProtocol",
    "apply_thread_budget",
    "bootstrap_dask_mpi",
    "clear_broadcast_cache",
    "clear_shared_array_cache",
    "compute_worker_slots",
    "create_local_actor",
    "dask_available",
    "dask_mpi_available",
    "detect_available_cpus",
    "ensure_ray_initialized",
    "executor_map",
    "get_executor",
    "get_thread_budget",
    "get_worker_pool",
    "get_worker_state",
    "in_worker_process",
    "is_mpi_driver",
    "isolate_ase_mpi",
    "iter_ordered",
    "iter_ordered_joblib",
    "iter_ordered_pool",
    "iter_ordered_ray_pool",
    "iter_unordered",
    "iter_unordered_pool",
    "joblib_available",
    "limit_threads",
    "mark_worker_process",
    "mpi_available",
    "mpi_world_size_hint",
    "normalize_backend",
    "parallel_map",
    "ray_available",
    "ray_wait_ready",
    "require_dask",
    "require_dask_mpi",
    "require_joblib",
    "require_mpi",
    "require_ray",
    "resolve_broadcast",
    "resolve_engine",
    "resolve_shared_arrays",
    "thread_limit_context",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
