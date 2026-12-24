"""Backend discovery, engine resolution, slot budgeting and factory registry.

All backend modules are imported lazily on demand so importing this module
never loads optional distributed frameworks or heavy numerical libraries.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from arrayff.parallel.protocol import ParallelExecutor, WorkerPoolProtocol

__all__ = [
    "EXECUTOR_BACKENDS",
    "WORKER_ENV_VAR",
    "WORKER_POOL_BACKENDS",
    "compute_worker_slots",
    "dask_available",
    "dask_mpi_available",
    "detect_available_cpus",
    "get_executor",
    "get_worker_pool",
    "in_worker_process",
    "joblib_available",
    "mark_worker_process",
    "mpi_available",
    "mpi_world_size_hint",
    "normalize_backend",
    "ray_available",
    "require_dask",
    "require_dask_mpi",
    "require_joblib",
    "require_mpi",
    "require_ray",
    "resolve_engine",
]

EXECUTOR_BACKENDS: tuple[str, ...] = (
    "serial",
    "thread",
    "multiprocessing",
    "joblib",
    "ray",
    "dask",
    "dask-mpi",
    "mpi",
)

WORKER_POOL_BACKENDS: tuple[str, ...] = (
    "serial",
    "multiprocessing",
    "ray",
    "dask",
    "dask-mpi",
    "mpi",
)

_DEFAULT_ENGINES: tuple[str, ...] = ("auto", *EXECUTOR_BACKENDS)

_BACKEND_ALIASES: dict[str, str] = {
    "process": "multiprocessing",
    "mp": "multiprocessing",
    "dask_mpi": "dask-mpi",
    "dask.distributed": "dask",
    "distributed": "dask",
    "mpi4py": "mpi",
}

_DISTRIBUTED_BACKENDS = frozenset({"ray", "dask", "dask-mpi", "mpi"})

WORKER_ENV_VAR = "ARRAYFF_PARALLEL_WORKER"
_IN_WORKER_PROCESS = False


def mark_worker_process(active: bool = True) -> None:
    """Mark the current process as an active parallel worker."""
    global _IN_WORKER_PROCESS
    _IN_WORKER_PROCESS = bool(active)
    if active:
        os.environ[WORKER_ENV_VAR] = "1"
    else:
        os.environ.pop(WORKER_ENV_VAR, None)


def in_worker_process() -> bool:
    """Return True when executing inside an ``arrayff.parallel`` worker."""
    return _IN_WORKER_PROCESS or os.environ.get(WORKER_ENV_VAR) == "1"


def detect_available_cpus() -> int:
    """Return usable CPU count respecting Linux cgroup/cpuset and Slurm.

    Checks ``os.sched_getaffinity(0)`` (when available on Linux) and narrows by
    ``SLURM_CPUS_PER_TASK`` / ``SLURM_CPUS_ON_NODE`` when present so shared
    Slurm HPC nodes never oversubscribe workers beyond the job's allocation.
    """
    avail: int | None = None
    getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(getaffinity):
        try:
            n_aff = len(getaffinity(0))
            if n_aff > 0:
                avail = n_aff
        except OSError:
            pass
    if avail is None:
        avail = os.cpu_count() or 1
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        raw = os.environ.get(var)
        if not raw:
            continue
        try:
            token = raw.split("(", 1)[0].split(",", 1)[0].strip()
            parsed = int(token)
            if parsed > 0:
                avail = min(avail, parsed)
                break
        except ValueError:
            pass
    return max(1, int(avail))


def normalize_backend(name: str) -> str:
    """Normalize a backend name and resolve common aliases."""
    raw = str(name).strip().lower()
    return _BACKEND_ALIASES.get(raw, raw)


def _is_available(module: str) -> bool:
    """Return True when ``module`` is importable without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _missing_backend_error(message: str) -> ImportError:
    from arrayff.core.exceptions import MissingBackendError

    return MissingBackendError(message)


def joblib_available() -> bool:
    """Return True when ``joblib`` is importable without importing it."""
    return _is_available("joblib")


def ray_available() -> bool:
    """Return True when ``ray`` is importable without importing it."""
    return _is_available("ray")


def dask_available() -> bool:
    """Return True when ``dask.distributed`` is importable without import."""
    return _is_available("dask") and _is_available("distributed")


def mpi_available() -> bool:
    """Return True when ``mpi4py`` is importable without importing it."""
    return _is_available("mpi4py")


_MPI_SIZE_ENV_VARS: tuple[str, ...] = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "MPI_LOCALNRANKS",
    "SLURM_STEP_NUM_TASKS",
    "SLURM_NTASKS",
)


def mpi_world_size_hint() -> int:
    """Estimate active MPI world size without calling ``MPI_Init()`` locally.

    Returns:
        * ``0`` if ``mpi4py`` is not installed;
        * ``COMM_WORLD.Get_size()`` if ``mpi4py.MPI`` is already imported, or
          if standard MPI/Slurm multi-rank launch environment variables report
          size ``>= 2`` (in which case ``mpi4py.MPI`` is safely verified);
        * ``1`` if ``mpi4py`` is installed but the process was NOT launched
          under a multi-rank MPI runner (avoiding triggering ``MPI_Init()``
          before ``multiprocessing`` ``fork()``).
    """
    if not mpi_available():
        return 0
    mpi_mod = sys.modules.get("mpi4py.MPI")
    if mpi_mod is not None:
        try:
            return int(mpi_mod.COMM_WORLD.Get_size())
        except Exception:
            return 1
    env_size = 1
    for var in _MPI_SIZE_ENV_VARS:
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        try:
            val = int(raw.split("(", 1)[0].split(",", 1)[0].strip())
            if val > env_size:
                env_size = val
        except ValueError:
            continue
    if env_size < 2:
        return 1
    try:
        from mpi4py import MPI  # type: ignore[import]

        return int(MPI.COMM_WORLD.Get_size())
    except Exception:
        return env_size


def dask_mpi_available() -> bool:
    """Return True when ``dask_mpi``, ``distributed`` and ``mpi4py`` exist."""
    return _is_available("dask_mpi") and dask_available() and mpi_available()


def require_joblib(
    install_hint: str = "pip install 'arrayff[parallel]'",
) -> Any:
    """Import and return ``joblib``, raising :class:`MissingBackendError`."""
    try:
        import joblib  # type: ignore[import]
    except ImportError as exc:
        raise _missing_backend_error(
            f"joblib is required for this parallel backend; install with: "
            f"{install_hint}"
        ) from exc
    return joblib


def require_ray(install_hint: str = "pip install 'arrayff[ray]'") -> Any:
    """Import and return ``ray``, raising :class:`MissingBackendError`."""
    try:
        import ray  # type: ignore[import]
    except ImportError as exc:
        raise _missing_backend_error(
            f"Ray is required for this parallel backend; install with: "
            f"{install_hint}"
        ) from exc
    return ray


def require_dask(
    install_hint: str = "pip install 'arrayff[dask]'",
) -> Any:
    """Import and return ``dask.distributed``."""
    try:
        import distributed  # type: ignore[import]
    except ImportError as exc:
        raise _missing_backend_error(
            f"dask.distributed is required for this parallel backend; "
            f"install with: {install_hint}"
        ) from exc
    return distributed


def require_dask_mpi(
    install_hint: str = "pip install 'arrayff[dask-mpi]'",
) -> tuple[Any, Any, Any]:
    """Import and return ``(dask_mpi, distributed, mpi4py.MPI)``."""
    try:
        import dask_mpi  # type: ignore[import]
        import distributed  # type: ignore[import]
        from mpi4py import MPI  # type: ignore[import]
    except ImportError as exc:
        raise _missing_backend_error(
            f"dask-mpi, distributed and mpi4py are required for the "
            f"'dask-mpi' backend; install with: {install_hint}"
        ) from exc
    return dask_mpi, distributed, MPI


def require_mpi(
    install_hint: str = "pip install 'arrayff[mpi]'",
) -> tuple[Any, Any]:
    """Import and return ``(mpi4py.MPI, mpi4py.futures)``."""
    try:
        import mpi4py.futures as mpi_futures  # type: ignore[import]
        from mpi4py import MPI  # type: ignore[import]
    except ImportError as exc:
        raise _missing_backend_error(
            f"mpi4py is required for the 'mpi' backend; install with: "
            f"{install_hint}"
        ) from exc
    return MPI, mpi_futures


def resolve_engine(
    requested: str,
    workers: int,
    *,
    default_backend: str = "multiprocessing",
    engines: Sequence[str] = _DEFAULT_ENGINES,
    is_ray_available: Callable[[], bool] | None = None,
    is_joblib_available: Callable[[], bool] | None = None,
    is_dask_available: Callable[[], bool] | None = None,
    is_dask_mpi_available: Callable[[], bool] | None = None,
    is_mpi_available: Callable[[], bool] | None = None,
    ray_install_hint: str = "pip install 'arrayff[ray]'",
    dask_install_hint: str = "pip install 'arrayff[dask]'",
    dask_mpi_install_hint: str = "pip install 'arrayff[dask-mpi]'",
    mpi_install_hint: str = "pip install 'arrayff[mpi]'",
    prefer_ray_in_auto: bool = False,
    prefer_mpi_in_auto: bool = False,
    mpi_world_size_fn: Callable[[], int] | None = None,
    nested_policy: str = "allow",
) -> str:
    """Resolve an execution engine name from user request and worker count.

    Args:
        requested: Engine name (e.g. ``"auto"``, ``"serial"``,
            ``"multiprocessing"`` / ``"process"``, ``"joblib"``, ``"ray"``,
            ``"dask"``, ``"dask-mpi"``, ``"mpi"``).
        workers: Requested worker count (``<= 0`` means auto/all CPUs).
        default_backend: Preferred parallel backend when ``requested="auto"``
            and Ray is not preferred/available.
        engines: Allowed engine names.
        is_ray_available: Optional availability predicate override.
        is_joblib_available: Optional availability predicate override.
        is_dask_available: Optional availability predicate override.
        is_dask_mpi_available: Optional availability predicate override.
        is_mpi_available: Optional availability predicate override.
        ray_install_hint: Install hint for missing Ray.
        dask_install_hint: Install hint for missing Dask.
        dask_mpi_install_hint: Install hint for missing dask-mpi.
        mpi_install_hint: Install hint for missing mpi4py.
        prefer_ray_in_auto: When True, ``"auto"`` prefers ``"ray"`` when
            installed.
        nested_policy: ``"allow"`` (default) or ``"serial"`` (downgrade to
            ``"serial"`` when :func:`in_worker_process` is True).

    Returns:
        str: Resolved concrete engine name.
    """
    raw_choice = str(requested).strip().lower()
    raw_allowed = tuple(str(e).strip().lower() for e in engines)
    norm_allowed = tuple(normalize_backend(e) for e in engines)
    choice = normalize_backend(raw_choice)
    if raw_choice not in raw_allowed and choice not in norm_allowed:
        raise ValueError(
            f"Unknown parallel engine {requested!r}; expected one of "
            f"{raw_allowed}."
        )

    if nested_policy == "serial" and in_worker_process():
        return "serial" if "serial" in norm_allowed else choice

    check_ray = ray_available if is_ray_available is None else is_ray_available
    check_joblib = (
        joblib_available
        if is_joblib_available is None
        else is_joblib_available
    )
    check_dask = (
        dask_available if is_dask_available is None else is_dask_available
    )
    check_dask_mpi = (
        dask_mpi_available
        if is_dask_mpi_available is None
        else is_dask_mpi_available
    )
    check_mpi = mpi_available if is_mpi_available is None else is_mpi_available

    if choice == "serial":
        return "serial"
    if choice == "ray":
        if not check_ray():
            raise _missing_backend_error(
                f"Engine 'ray' requested but Ray is not installed; "
                f"install with: {ray_install_hint}"
            )
        return "ray"
    if choice == "dask":
        if not check_dask():
            raise _missing_backend_error(
                f"Engine 'dask' requested but dask.distributed is not "
                f"installed; install with: {dask_install_hint}"
            )
        return "dask"
    if choice == "dask-mpi":
        if not check_dask_mpi():
            raise _missing_backend_error(
                f"Engine 'dask-mpi' requested but dask-mpi/mpi4py is not "
                f"installed; install with: {dask_mpi_install_hint}"
            )
        return "dask-mpi"
    if choice == "mpi":
        if not check_mpi():
            raise _missing_backend_error(
                f"Engine 'mpi' requested but mpi4py is not installed; "
                f"install with: {mpi_install_hint}"
            )
        return "mpi"
    if workers == 1 and "serial" in norm_allowed:
        return "serial"
    if choice == "auto":
        if prefer_mpi_in_auto and "mpi" in norm_allowed and check_mpi():
            size_fn = (
                mpi_world_size_hint
                if mpi_world_size_fn is None
                else mpi_world_size_fn
            )
            if int(size_fn()) >= 2:
                return "mpi"
        if prefer_ray_in_auto and "ray" in norm_allowed and check_ray():
            return "ray"
        fallback = normalize_backend(default_backend)
        if fallback == "joblib" and not check_joblib():
            return (
                "multiprocessing"
                if "multiprocessing" in norm_allowed
                else "serial"
            )
        if fallback == "ray" and not check_ray():
            return (
                "multiprocessing"
                if "multiprocessing" in norm_allowed
                else "serial"
            )
        if fallback == "dask" and not check_dask():
            return (
                "multiprocessing"
                if "multiprocessing" in norm_allowed
                else "serial"
            )
        return fallback
    if choice == "joblib" and not check_joblib():
        raise _missing_backend_error(
            "Engine 'joblib' requested but joblib is not installed; "
            "install with: pip install 'arrayff[parallel]'"
        )
    return choice


def compute_worker_slots(
    total_cpus: int,
    *,
    total_gpus: float = 0.0,
    requested_workers: int | None = None,
    cpus_per_worker: int = 1,
    gpus_per_worker: float = 0.0,
    reserve_driver_cpus: int = -1,
) -> int:
    """Compute bounded worker slot count from CPU/GPU resources.

    Args:
        total_cpus: Total CPUs available.
        total_gpus: Total GPUs available.
        requested_workers: Explicit cap (``None`` or ``<= 0`` means auto).
        cpus_per_worker: CPUs assigned per worker.
        gpus_per_worker: GPUs assigned per worker (may be fractional).
        reserve_driver_cpus: CPUs reserved for the driver/coordinator. A
            negative value reserves 1 CPU when ``total_cpus >= 4`` else 0.

    Returns:
        int: Number of worker slots (at least 1).
    """
    cpus = max(1, int(total_cpus))
    per_cpu = max(1, int(cpus_per_worker))
    if reserve_driver_cpus < 0:
        reserved = 1 if cpus >= 4 else 0
    else:
        reserved = max(0, int(reserve_driver_cpus))
    usable_cpus = max(1, cpus - reserved)
    slots = max(1, usable_cpus // per_cpu)

    per_gpu = float(gpus_per_worker)
    if per_gpu > 0.0:
        gpus = float(total_gpus)
        if gpus <= 0.0:
            raise ValueError(
                f"gpus_per_worker={per_gpu} exceeds available "
                f"total_gpus={gpus}."
            )
        gpu_slots = int(math.floor(gpus / per_gpu + 1e-9))
        if gpu_slots < 1:
            raise ValueError(
                f"gpus_per_worker={per_gpu} exceeds available "
                f"total_gpus={gpus}."
            )
        slots = min(slots, gpu_slots)

    if requested_workers is not None and int(requested_workers) > 0:
        slots = min(slots, int(requested_workers))
    return max(1, slots)


def get_executor(
    backend: str = "multiprocessing",
    *,
    nworkers: int | None = None,
    **kwargs: Any,
) -> ParallelExecutor:
    """Instantiate a :class:`ParallelExecutor` for ``backend``.

    Args:
        backend: One of ``"auto"``, ``"serial"``, ``"thread"``,
            ``"multiprocessing"`` (alias ``"process"``), ``"joblib"``,
            ``"ray"``, ``"dask"``, ``"dask-mpi"`` (alias ``"dask_mpi"``),
            ``"mpi"`` (alias ``"mpi4py"``).
        nworkers: Worker count (``None`` or ``<= 0`` uses available CPUs;
            ``1`` returns :class:`SerialExecutor` for local backends).
        **kwargs: Forwarded to the concrete executor constructor.
    """
    choice = normalize_backend(backend)
    prefer_ray = bool(kwargs.pop("prefer_ray_in_auto", False))
    prefer_mpi = bool(kwargs.pop("prefer_mpi_in_auto", False))
    if choice == "auto":
        eff_w = 0 if nworkers is None else int(nworkers)
        choice = resolve_engine(
            "auto",
            eff_w,
            default_backend="multiprocessing",
            prefer_ray_in_auto=prefer_ray,
            prefer_mpi_in_auto=prefer_mpi,
        )
    if choice not in EXECUTOR_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of "
            f"{('auto', *EXECUTOR_BACKENDS)}."
        )
    if choice == "serial" or (
        nworkers == 1 and choice not in _DISTRIBUTED_BACKENDS
    ):
        from arrayff.parallel.backends.local import SerialExecutor

        return SerialExecutor()
    if choice == "thread":
        from arrayff.parallel.backends.local import ThreadExecutor

        return ThreadExecutor(nworkers=nworkers, **kwargs)
    if choice == "multiprocessing":
        from arrayff.parallel.backends.local import ProcessExecutor

        return ProcessExecutor(nworkers=nworkers, **kwargs)
    if choice == "joblib":
        from arrayff.parallel.backends.joblib import JoblibExecutor

        return JoblibExecutor(nworkers=nworkers, **kwargs)
    if choice == "ray":
        from arrayff.parallel.backends.ray import RayExecutor

        return RayExecutor(nworkers=nworkers, **kwargs)
    if choice in ("dask", "dask-mpi"):
        from arrayff.parallel.backends.dask import DaskExecutor

        return DaskExecutor(
            nworkers=nworkers,
            use_mpi=(choice == "dask-mpi"),
            **kwargs,
        )
    from arrayff.parallel.backends.mpi import MPIExecutor

    return MPIExecutor(nworkers=nworkers, **kwargs)


def get_worker_pool(
    worker_factory: Callable[[int], Any],
    *,
    backend: str = "auto",
    size: int | None = None,
    **kwargs: Any,
) -> WorkerPoolProtocol:
    """Instantiate a persistent :class:`WorkerPoolProtocol` for ``backend``.

    Args:
        worker_factory: Picklable callable ``worker_factory(slot: int) -> obj``
            creating one persistent worker instance per slot.
        backend: One of ``"auto"``, ``"serial"``, ``"multiprocessing"``
            (alias ``"process"``), ``"ray"``, ``"dask"``, ``"dask-mpi"``.
        size: Number of persistent worker slots (``None`` or ``<= 0`` sizes
            from available cluster/host resources).
        **kwargs: Forwarded to the concrete worker pool constructor.
    """
    choice = normalize_backend(backend)
    prefer_ray = bool(kwargs.pop("prefer_ray_in_auto", False))
    prefer_mpi = bool(kwargs.pop("prefer_mpi_in_auto", False))
    if choice == "auto":
        if kwargs.get("client") is not None or kwargs.get("scheduler_file"):
            choice = "dask"
        elif prefer_mpi and mpi_available() and mpi_world_size_hint() >= 2:
            choice = "mpi"
        elif size == 1:
            choice = "serial"
        elif prefer_ray and ray_available():
            choice = "ray"
        else:
            choice = "multiprocessing"

    if choice not in WORKER_POOL_BACKENDS:
        raise ValueError(
            f"Backend {backend!r} does not support persistent stateful worker "
            f"pools; expected one of {('auto', *WORKER_POOL_BACKENDS)}."
        )
    if choice == "serial" or (
        size == 1 and choice not in _DISTRIBUTED_BACKENDS
    ):
        from arrayff.parallel.backends.local import SerialWorkerPool

        return SerialWorkerPool(
            worker_factory,
            method_cache_specs=kwargs.get("method_cache_specs"),
            worker_threads=kwargs.get("worker_threads"),
        )
    if choice == "multiprocessing":
        from arrayff.parallel.backends.local import LocalWorkerPool

        return LocalWorkerPool(worker_factory, size=size, **kwargs)
    if choice == "ray":
        from arrayff.parallel.backends.ray import RayWorkerPool

        return RayWorkerPool(worker_factory, size=size, **kwargs)
    if choice == "mpi":
        from arrayff.parallel.backends.mpi import MPIWorkerPool

        return MPIWorkerPool(worker_factory, size=size, **kwargs)
    from arrayff.parallel.backends.dask import DaskWorkerPool

    return DaskWorkerPool(
        worker_factory,
        size=size,
        use_mpi=(choice == "dask-mpi"),
        **kwargs,
    )
