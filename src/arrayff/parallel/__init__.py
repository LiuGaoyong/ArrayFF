"""Unified parallel execution layer for ArrayFF and downstream packages.

Lazily re-exports thread pinning, runtime detection, Future executors
(``serial``, ``thread``, ``multiprocessing``, ``joblib``, optional ``ray``),
bounded streaming reorderers, persistent Ray actor pools, and POSIX shared
memory array transport.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.parallel.actor_pool import (
        CACHE_SENTINEL,
        ActorPoolProtocol,
        MethodCacheSpec,
        RayActorPool,
        StatelessRayPool,
        WorkerCacheMixin,
    )
    from arrayff.parallel.executors import (
        EXECUTOR_BACKENDS,
        JoblibExecutor,
        ParallelExecutor,
        ProcessExecutor,
        RayExecutor,
        SerialExecutor,
        ThreadExecutor,
        executor_map,
        get_executor,
        get_worker_state,
        parallel_map,
    )
    from arrayff.parallel.runtime import (
        RaySession,
        compute_worker_slots,
        create_local_actor,
        ensure_ray_initialized,
        joblib_available,
        ray_available,
        ray_wait_ready,
        require_joblib,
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
        iter_ordered_joblib,
        iter_ordered_ray_pool,
    )
    from arrayff.parallel.threads import (
        DEFAULT_THREAD_ENV,
        apply_thread_budget,
        get_thread_budget,
        limit_threads,
        thread_limit_context,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    # threads
    "DEFAULT_THREAD_ENV": ("arrayff.parallel.threads", "DEFAULT_THREAD_ENV"),
    "apply_thread_budget": ("arrayff.parallel.threads", "apply_thread_budget"),
    "get_thread_budget": ("arrayff.parallel.threads", "get_thread_budget"),
    "limit_threads": ("arrayff.parallel.threads", "limit_threads"),
    "thread_limit_context": (
        "arrayff.parallel.threads",
        "thread_limit_context",
    ),
    # runtime
    "RaySession": ("arrayff.parallel.runtime", "RaySession"),
    "compute_worker_slots": (
        "arrayff.parallel.runtime",
        "compute_worker_slots",
    ),
    "create_local_actor": ("arrayff.parallel.runtime", "create_local_actor"),
    "ensure_ray_initialized": (
        "arrayff.parallel.runtime",
        "ensure_ray_initialized",
    ),
    "joblib_available": ("arrayff.parallel.runtime", "joblib_available"),
    "ray_available": ("arrayff.parallel.runtime", "ray_available"),
    "ray_wait_ready": ("arrayff.parallel.runtime", "ray_wait_ready"),
    "require_joblib": ("arrayff.parallel.runtime", "require_joblib"),
    "require_ray": ("arrayff.parallel.runtime", "require_ray"),
    "resolve_engine": ("arrayff.parallel.runtime", "resolve_engine"),
    # executors
    "EXECUTOR_BACKENDS": ("arrayff.parallel.executors", "EXECUTOR_BACKENDS"),
    "JoblibExecutor": ("arrayff.parallel.executors", "JoblibExecutor"),
    "ParallelExecutor": ("arrayff.parallel.executors", "ParallelExecutor"),
    "ProcessExecutor": ("arrayff.parallel.executors", "ProcessExecutor"),
    "RayExecutor": ("arrayff.parallel.executors", "RayExecutor"),
    "SerialExecutor": ("arrayff.parallel.executors", "SerialExecutor"),
    "ThreadExecutor": ("arrayff.parallel.executors", "ThreadExecutor"),
    "executor_map": ("arrayff.parallel.executors", "executor_map"),
    "get_executor": ("arrayff.parallel.executors", "get_executor"),
    "get_worker_state": ("arrayff.parallel.executors", "get_worker_state"),
    "parallel_map": ("arrayff.parallel.executors", "parallel_map"),
    # streaming
    "ReorderBuffer": ("arrayff.parallel.streaming", "ReorderBuffer"),
    "iter_ordered_joblib": (
        "arrayff.parallel.streaming",
        "iter_ordered_joblib",
    ),
    "iter_ordered_ray_pool": (
        "arrayff.parallel.streaming",
        "iter_ordered_ray_pool",
    ),
    # actor_pool
    "ActorPoolProtocol": ("arrayff.parallel.actor_pool", "ActorPoolProtocol"),
    "CACHE_SENTINEL": ("arrayff.parallel.actor_pool", "CACHE_SENTINEL"),
    "MethodCacheSpec": ("arrayff.parallel.actor_pool", "MethodCacheSpec"),
    "RayActorPool": ("arrayff.parallel.actor_pool", "RayActorPool"),
    "StatelessRayPool": ("arrayff.parallel.actor_pool", "StatelessRayPool"),
    "WorkerCacheMixin": ("arrayff.parallel.actor_pool", "WorkerCacheMixin"),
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
    "ActorPoolProtocol",
    "CACHE_SENTINEL",
    "DEFAULT_THREAD_ENV",
    "EXECUTOR_BACKENDS",
    "JoblibExecutor",
    "MethodCacheSpec",
    "ParallelExecutor",
    "ProcessExecutor",
    "RayActorPool",
    "RayExecutor",
    "RaySession",
    "ReorderBuffer",
    "SerialExecutor",
    "SharedArrayBundle",
    "SharedArrayRef",
    "StatelessRayPool",
    "ThreadExecutor",
    "WorkerCacheMixin",
    "apply_thread_budget",
    "clear_shared_array_cache",
    "compute_worker_slots",
    "create_local_actor",
    "ensure_ray_initialized",
    "executor_map",
    "get_executor",
    "get_thread_budget",
    "get_worker_state",
    "iter_ordered_joblib",
    "iter_ordered_ray_pool",
    "joblib_available",
    "limit_threads",
    "parallel_map",
    "ray_available",
    "ray_wait_ready",
    "require_joblib",
    "require_ray",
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
