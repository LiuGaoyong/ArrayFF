"""Compatibility facade re-exporting executors and dispatch helpers."""

from __future__ import annotations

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
