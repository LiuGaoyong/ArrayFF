"""Lazy compatibility facade re-exporting worker pools and cache protocols."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.parallel.backends.dask import DaskWorkerPool
    from arrayff.parallel.backends.local import (
        LocalWorkerPool,
        SerialWorkerPool,
    )
    from arrayff.parallel.backends.mpi import MPIWorkerPool
    from arrayff.parallel.backends.ray import (
        RayActorPool,
        RayWorkerPool,
        StatelessRayPool,
    )
    from arrayff.parallel.protocol import (
        CACHE_SENTINEL,
        ActorPoolProtocol,
        MethodCacheSpec,
        WorkerCacheMixin,
        WorkerPoolProtocol,
    )
    from arrayff.parallel.registry import get_worker_pool

_EXPORTS: dict[str, tuple[str, str]] = {
    "ActorPoolProtocol": ("arrayff.parallel.protocol", "ActorPoolProtocol"),
    "CACHE_SENTINEL": ("arrayff.parallel.protocol", "CACHE_SENTINEL"),
    "DaskWorkerPool": ("arrayff.parallel.backends.dask", "DaskWorkerPool"),
    "LocalWorkerPool": ("arrayff.parallel.backends.local", "LocalWorkerPool"),
    "MPIWorkerPool": ("arrayff.parallel.backends.mpi", "MPIWorkerPool"),
    "MethodCacheSpec": ("arrayff.parallel.protocol", "MethodCacheSpec"),
    "RayActorPool": ("arrayff.parallel.backends.ray", "RayActorPool"),
    "RayWorkerPool": ("arrayff.parallel.backends.ray", "RayWorkerPool"),
    "SerialWorkerPool": (
        "arrayff.parallel.backends.local",
        "SerialWorkerPool",
    ),
    "StatelessRayPool": ("arrayff.parallel.backends.ray", "StatelessRayPool"),
    "WorkerCacheMixin": ("arrayff.parallel.protocol", "WorkerCacheMixin"),
    "WorkerPoolProtocol": ("arrayff.parallel.protocol", "WorkerPoolProtocol"),
    "get_worker_pool": ("arrayff.parallel.registry", "get_worker_pool"),
}

__all__ = [
    "ActorPoolProtocol",
    "CACHE_SENTINEL",
    "DaskWorkerPool",
    "LocalWorkerPool",
    "MPIWorkerPool",
    "MethodCacheSpec",
    "RayActorPool",
    "RayWorkerPool",
    "SerialWorkerPool",
    "StatelessRayPool",
    "WorkerCacheMixin",
    "WorkerPoolProtocol",
    "get_worker_pool",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
