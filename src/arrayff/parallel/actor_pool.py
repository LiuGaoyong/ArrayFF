"""Compatibility facade re-exporting worker pools and cache protocols."""

from __future__ import annotations

from arrayff.parallel.backends.dask import DaskWorkerPool
from arrayff.parallel.backends.local import LocalWorkerPool, SerialWorkerPool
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

__all__ = [
    "ActorPoolProtocol",
    "CACHE_SENTINEL",
    "DaskWorkerPool",
    "LocalWorkerPool",
    "MethodCacheSpec",
    "RayActorPool",
    "RayWorkerPool",
    "SerialWorkerPool",
    "StatelessRayPool",
    "WorkerCacheMixin",
    "WorkerPoolProtocol",
    "get_worker_pool",
]
