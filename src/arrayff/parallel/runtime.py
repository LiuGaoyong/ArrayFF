"""Compatibility facade re-exporting runtime detection and session helpers."""

from __future__ import annotations

from arrayff.parallel.backends.dask import DaskMPISession, DaskSession
from arrayff.parallel.backends.mpi import MPISession, is_mpi_driver
from arrayff.parallel.backends.ray import (
    RaySession,
    create_local_actor,
    ensure_ray_initialized,
    ray_wait_ready,
)
from arrayff.parallel.registry import (
    WORKER_ENV_VAR,
    compute_worker_slots,
    dask_available,
    dask_mpi_available,
    in_worker_process,
    joblib_available,
    mark_worker_process,
    mpi_available,
    normalize_backend,
    ray_available,
    require_dask,
    require_dask_mpi,
    require_joblib,
    require_mpi,
    require_ray,
    resolve_engine,
)

__all__ = [
    "DaskMPISession",
    "DaskSession",
    "MPISession",
    "RaySession",
    "WORKER_ENV_VAR",
    "compute_worker_slots",
    "create_local_actor",
    "dask_available",
    "dask_mpi_available",
    "ensure_ray_initialized",
    "in_worker_process",
    "is_mpi_driver",
    "joblib_available",
    "mark_worker_process",
    "mpi_available",
    "normalize_backend",
    "ray_available",
    "ray_wait_ready",
    "require_dask",
    "require_dask_mpi",
    "require_joblib",
    "require_mpi",
    "require_ray",
    "resolve_engine",
]
