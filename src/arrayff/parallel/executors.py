"""Lazy compatibility facade re-exporting executors and dispatch helpers."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.parallel.backends.dask import DaskExecutor
    from arrayff.parallel.backends.joblib import JoblibExecutor
    from arrayff.parallel.backends.local import (
        ProcessExecutor,
        SerialExecutor,
        ThreadExecutor,
        _SerialFuture,
        get_worker_state,
    )
    from arrayff.parallel.backends.mpi import MPIExecutor
    from arrayff.parallel.backends.ray import RayExecutor
    from arrayff.parallel.dispatch import executor_map, parallel_map
    from arrayff.parallel.protocol import (
        BroadcastHandle,
        ExecutorCapabilities,
        ParallelExecutor,
        resolve_broadcast,
    )
    from arrayff.parallel.registry import EXECUTOR_BACKENDS, get_executor

_EXPORTS: dict[str, tuple[str, str]] = {
    "BroadcastHandle": ("arrayff.parallel.protocol", "BroadcastHandle"),
    "DaskExecutor": ("arrayff.parallel.backends.dask", "DaskExecutor"),
    "EXECUTOR_BACKENDS": ("arrayff.parallel.registry", "EXECUTOR_BACKENDS"),
    "ExecutorCapabilities": (
        "arrayff.parallel.protocol",
        "ExecutorCapabilities",
    ),
    "JoblibExecutor": ("arrayff.parallel.backends.joblib", "JoblibExecutor"),
    "MPIExecutor": ("arrayff.parallel.backends.mpi", "MPIExecutor"),
    "ParallelExecutor": ("arrayff.parallel.protocol", "ParallelExecutor"),
    "ProcessExecutor": ("arrayff.parallel.backends.local", "ProcessExecutor"),
    "RayExecutor": ("arrayff.parallel.backends.ray", "RayExecutor"),
    "SerialExecutor": ("arrayff.parallel.backends.local", "SerialExecutor"),
    "ThreadExecutor": ("arrayff.parallel.backends.local", "ThreadExecutor"),
    "_SerialFuture": ("arrayff.parallel.backends.local", "_SerialFuture"),
    "executor_map": ("arrayff.parallel.dispatch", "executor_map"),
    "get_executor": ("arrayff.parallel.registry", "get_executor"),
    "get_worker_state": (
        "arrayff.parallel.backends.local",
        "get_worker_state",
    ),
    "parallel_map": ("arrayff.parallel.dispatch", "parallel_map"),
    "resolve_broadcast": ("arrayff.parallel.protocol", "resolve_broadcast"),
}

__all__ = [
    "BroadcastHandle",
    "DaskExecutor",
    "EXECUTOR_BACKENDS",
    "ExecutorCapabilities",
    "JoblibExecutor",
    "MPIExecutor",
    "ParallelExecutor",
    "ProcessExecutor",
    "RayExecutor",
    "SerialExecutor",
    "ThreadExecutor",
    "_SerialFuture",
    "executor_map",
    "get_executor",
    "get_worker_state",
    "parallel_map",
    "resolve_broadcast",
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
