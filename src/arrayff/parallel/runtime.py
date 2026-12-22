"""Lazy compatibility facade re-exporting runtime detection and sessions."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.parallel.backends.dask import (
        DaskMPISession,
        DaskSession,
        bootstrap_dask_mpi,
    )
    from arrayff.parallel.backends.mpi import (
        MPISession,
        MPIWorkerPoolSession,
        is_mpi_driver,
    )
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
        detect_available_cpus,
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
    from arrayff.parallel.threads import isolate_ase_mpi

_EXPORTS: dict[str, tuple[str, str]] = {
    "DaskMPISession": ("arrayff.parallel.backends.dask", "DaskMPISession"),
    "DaskSession": ("arrayff.parallel.backends.dask", "DaskSession"),
    "MPISession": ("arrayff.parallel.backends.mpi", "MPISession"),
    "MPIWorkerPoolSession": (
        "arrayff.parallel.backends.mpi",
        "MPIWorkerPoolSession",
    ),
    "RaySession": ("arrayff.parallel.backends.ray", "RaySession"),
    "WORKER_ENV_VAR": ("arrayff.parallel.registry", "WORKER_ENV_VAR"),
    "bootstrap_dask_mpi": (
        "arrayff.parallel.backends.dask",
        "bootstrap_dask_mpi",
    ),
    "compute_worker_slots": (
        "arrayff.parallel.registry",
        "compute_worker_slots",
    ),
    "create_local_actor": (
        "arrayff.parallel.backends.ray",
        "create_local_actor",
    ),
    "dask_available": ("arrayff.parallel.registry", "dask_available"),
    "dask_mpi_available": ("arrayff.parallel.registry", "dask_mpi_available"),
    "detect_available_cpus": (
        "arrayff.parallel.registry",
        "detect_available_cpus",
    ),
    "ensure_ray_initialized": (
        "arrayff.parallel.backends.ray",
        "ensure_ray_initialized",
    ),
    "in_worker_process": ("arrayff.parallel.registry", "in_worker_process"),
    "is_mpi_driver": ("arrayff.parallel.backends.mpi", "is_mpi_driver"),
    "isolate_ase_mpi": ("arrayff.parallel.threads", "isolate_ase_mpi"),
    "joblib_available": ("arrayff.parallel.registry", "joblib_available"),
    "mark_worker_process": (
        "arrayff.parallel.registry",
        "mark_worker_process",
    ),
    "mpi_available": ("arrayff.parallel.registry", "mpi_available"),
    "normalize_backend": ("arrayff.parallel.registry", "normalize_backend"),
    "ray_available": ("arrayff.parallel.registry", "ray_available"),
    "ray_wait_ready": ("arrayff.parallel.backends.ray", "ray_wait_ready"),
    "require_dask": ("arrayff.parallel.registry", "require_dask"),
    "require_dask_mpi": ("arrayff.parallel.registry", "require_dask_mpi"),
    "require_joblib": ("arrayff.parallel.registry", "require_joblib"),
    "require_mpi": ("arrayff.parallel.registry", "require_mpi"),
    "require_ray": ("arrayff.parallel.registry", "require_ray"),
    "resolve_engine": ("arrayff.parallel.registry", "resolve_engine"),
}

__all__ = [
    "DaskMPISession",
    "DaskSession",
    "MPISession",
    "MPIWorkerPoolSession",
    "RaySession",
    "WORKER_ENV_VAR",
    "bootstrap_dask_mpi",
    "compute_worker_slots",
    "create_local_actor",
    "dask_available",
    "dask_mpi_available",
    "detect_available_cpus",
    "ensure_ray_initialized",
    "in_worker_process",
    "is_mpi_driver",
    "isolate_ase_mpi",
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
