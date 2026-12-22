"""Backend detection, engine resolution, slot budgeting and Ray lifecycle."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any

from arrayff.core.exceptions import MissingBackendError
from arrayff.core.optional import is_available
from arrayff.parallel.threads import DEFAULT_THREAD_ENV

__all__ = [
    "RaySession",
    "compute_worker_slots",
    "create_local_actor",
    "ensure_ray_initialized",
    "joblib_available",
    "ray_available",
    "ray_wait_ready",
    "require_joblib",
    "require_ray",
    "resolve_engine",
]

_DEFAULT_ENGINES: tuple[str, ...] = (
    "auto",
    "serial",
    "thread",
    "multiprocessing",
    "joblib",
    "ray",
)


def ray_available() -> bool:
    """Return True when ``ray`` is importable without importing it."""
    return is_available("ray")


def joblib_available() -> bool:
    """Return True when ``joblib`` is importable without importing it."""
    return is_available("joblib")


def require_ray(install_hint: str = "pip install 'arrayff[ray]'") -> Any:
    """Import and return ``ray``, raising :class:`MissingBackendError`."""
    try:
        import ray  # type: ignore[import]
    except ImportError as exc:
        raise MissingBackendError(
            f"Ray is required for this parallel backend; install with: "
            f"{install_hint}"
        ) from exc
    return ray


def require_joblib(
    install_hint: str = "pip install 'arrayff[parallel]'",
) -> Any:
    """Import and return ``joblib``, raising :class:`MissingBackendError`."""
    try:
        import joblib  # type: ignore[import]
    except ImportError as exc:
        raise MissingBackendError(
            f"joblib is required for this parallel backend; install with: "
            f"{install_hint}"
        ) from exc
    return joblib


def resolve_engine(
    requested: str,
    workers: int,
    *,
    default_backend: str = "multiprocessing",
    engines: Sequence[str] = _DEFAULT_ENGINES,
    is_ray_available: Callable[[], bool] | None = None,
    is_joblib_available: Callable[[], bool] | None = None,
    ray_install_hint: str = "pip install 'arrayff[ray]'",
    prefer_ray_in_auto: bool = False,
) -> str:
    """Resolve an execution engine name from user request and worker count.

    Args:
        requested: Engine name (e.g. ``"auto"``, ``"serial"``,
            ``"multiprocessing"``, ``"joblib"``, ``"ray"``).
        workers: Requested worker count (``<= 0`` means auto/all CPUs).
        default_backend: Preferred parallel backend when ``requested="auto"``
            and Ray is not preferred/available.
        engines: Allowed engine names.
        is_ray_available: Optional predicate override (useful for tests).
        is_joblib_available: Optional predicate override (useful for tests).
        ray_install_hint: Installation hint when ``requested="ray"`` is
            unavailable.
        prefer_ray_in_auto: When True, ``"auto"`` prefers ``"ray"`` if
            installed (matching ``Adsorption`` behavior); otherwise defaults to
            ``default_backend``.

    Returns:
        str: Resolved concrete engine name.
    """
    choice = str(requested).strip().lower()
    allowed = tuple(str(e).strip().lower() for e in engines)
    if choice not in allowed:
        raise ValueError(
            f"Unknown parallel engine {requested!r}; expected one of {allowed}."
        )
    check_ray = ray_available if is_ray_available is None else is_ray_available
    check_joblib = (
        joblib_available
        if is_joblib_available is None
        else is_joblib_available
    )
    if choice == "serial":
        return "serial"
    if choice == "ray":
        if not check_ray():
            raise MissingBackendError(
                f"Engine 'ray' requested but Ray is not installed; "
                f"install with: {ray_install_hint}"
            )
        return "ray"
    if workers == 1 and "serial" in allowed:
        return "serial"
    if choice == "auto":
        if prefer_ray_in_auto and "ray" in allowed and check_ray():
            return "ray"
        fallback = default_backend.lower()
        if fallback == "joblib" and not check_joblib():
            return (
                "multiprocessing" if "multiprocessing" in allowed else "serial"
            )
        if fallback == "ray" and not check_ray():
            return (
                "multiprocessing" if "multiprocessing" in allowed else "serial"
            )
        return fallback
    if choice == "joblib" and not check_joblib():
        raise MissingBackendError(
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


def _disable_ray_uv_runtime_env() -> None:
    """Disable Ray's uv-run runtime_env auto-hook for fast local startup."""
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    try:
        from ray._private import ray_constants  # type: ignore[import]

        ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = False
    except Exception:
        pass


def ensure_ray_initialized(
    *,
    address: str | None = None,
    num_cpus: int | None = None,
    num_gpus: int | None = None,
    worker_env: Mapping[str, str] | None = None,
    worker_threads: int | None = None,
    include_dashboard: bool | None = False,
    disable_uv_runtime_env: bool = True,
    dedup_logs: bool | None = None,
    ignore_reinit_error: bool = True,
    install_hint: str = "pip install 'arrayff[ray]'",
    **init_kwargs: Any,
) -> bool:
    """Ensure Ray is initialized with fast local worker-pool semantics.

    For local startups (``address is None``), worker environment variables are
    temporarily injected into ``os.environ`` instead of passing ``runtime_env``
    to ``ray.init``, preserving Ray's warm worker pool and avoiding multi-second
    ``runtime_env_agent`` overheads. For cluster attachment (``address`` set),
    ``runtime_env={"env_vars": ...}`` is forwarded to remote nodes.

    Returns:
        bool: True if this call started Ray (and therefore owns shutdown),
        False if Ray was already initialized.
    """
    ray = require_ray(install_hint=install_hint)
    if ray.is_initialized():
        return False

    env_vars: dict[str, str] = {}
    if worker_threads is not None:
        val = str(max(1, int(worker_threads)))
        for name in DEFAULT_THREAD_ENV:
            env_vars[name] = val
    if worker_env:
        env_vars.update({str(k): str(v) for k, v in worker_env.items()})
    if dedup_logs is not None:
        env_vars["RAY_DEDUP_LOGS"] = "1" if dedup_logs else "0"

    kwargs: dict[str, Any] = dict(init_kwargs)
    kwargs.setdefault("ignore_reinit_error", ignore_reinit_error)

    if address is not None:
        kwargs["address"] = address
        if env_vars:
            rt = dict(kwargs.get("runtime_env") or {})
            merged = dict(rt.get("env_vars") or {})
            merged.update(env_vars)
            rt["env_vars"] = merged
            kwargs["runtime_env"] = rt
        ray.init(**kwargs)
        return True

    if disable_uv_runtime_env:
        _disable_ray_uv_runtime_env()
    if num_cpus is not None:
        kwargs["num_cpus"] = int(num_cpus)
    if num_gpus is not None:
        kwargs["num_gpus"] = int(num_gpus)
    if include_dashboard is not None:
        kwargs.setdefault("include_dashboard", include_dashboard)

    saved: dict[str, str | None] = {k: os.environ.get(k) for k in env_vars}
    try:
        for k, v in env_vars.items():
            os.environ[k] = v
        ray.init(**kwargs)
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    return True


class RaySession:
    """Context manager that starts Ray if needed and shuts it down if owned."""

    def __init__(self, **init_kwargs: Any) -> None:
        self._init_kwargs = init_kwargs
        self.started_here: bool = False

    def __enter__(self) -> RaySession:
        self.started_here = ensure_ray_initialized(**self._init_kwargs)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.started_here:
            ray = require_ray()
            if ray.is_initialized():
                ray.shutdown()
            self.started_here = False


def ray_wait_ready(
    refs: Sequence[Any],
    *,
    max_returns: int = 16,
    timeout: float | None = None,
    **wait_kwargs: Any,
) -> tuple[list[Any], list[Any]]:
    """Wait for at least one Ray ObjectRef, then drain immediately ready refs.

    Avoids artificial polling sleeps by blocking until the first completion and
    performing a zero-timeout drain for any additional already-completed refs.
    """
    ref_list = list(refs)
    if not ref_list:
        return [], []
    ray = require_ray()
    limit = max(1, int(max_returns))
    first_kw: dict[str, Any] = dict(wait_kwargs)
    if timeout is not None:
        first_kw["timeout"] = timeout
    ready, pending = ray.wait(
        ref_list,
        num_returns=1,
        **first_kw,
    )
    if ready and pending and len(ready) < limit:
        extra, pending = ray.wait(
            pending,
            num_returns=min(len(pending), limit - len(ready)),
            timeout=0.0,
            **wait_kwargs,
        )
        ready.extend(extra)
    return list(ready), list(pending)


def create_local_actor(
    actor_cls: Any,
    *args: Any,
    num_cpus: float = 0,
    **kwargs: Any,
) -> Any:
    """Create a Ray actor pinned to the driver's local node."""
    ray = require_ray()
    from ray.util.scheduling_strategies import (  # type: ignore[import]
        NodeAffinitySchedulingStrategy,
    )

    node_id = ray.get_runtime_context().get_node_id()
    strategy = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    return actor_cls.options(
        num_cpus=num_cpus,
        scheduling_strategy=strategy,
    ).remote(*args, **kwargs)
