"""Ray distributed backend: lifecycle, Future executor & persistent pools."""

from __future__ import annotations

import os
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self

from arrayff.parallel.backends.local import _auto_chunksize
from arrayff.parallel.protocol import (
    BroadcastHandle,
    ExecutorCapabilities,
    MethodCacheSpec,
    ParallelExecutor,
    WorkerCacheMixin,
    _CacheUpdate,
    _SlotScheduler,
    _validate_return_when,
    resolve_broadcast,
)
from arrayff.parallel.registry import (
    compute_worker_slots,
    detect_available_cpus,
    mark_worker_process,
    require_ray,
)
from arrayff.parallel.threads import (
    DEFAULT_THREAD_ENV,
    apply_thread_budget,
    limit_threads,
)

__all__ = [
    "RayActorPool",
    "RayExecutor",
    "RaySession",
    "RayWorkerPool",
    "StatelessRayPool",
    "create_local_actor",
    "ensure_ray_initialized",
    "ray_wait_ready",
]

_FALLBACK_CACHE_LIMIT = 256

_RAY_CAPS = ExecutorCapabilities(
    is_distributed=True,
    supports_cancel=True,
    supports_gpu=True,
    supports_stateful_pool=True,
    supports_affinity=True,
    supports_respawn=True,
    supports_shared_memory=False,
    supports_dynamic_scatter=True,
    requires_spmd=False,
)


def _ray_run_chunk(
    fn: Callable[..., Any],
    chunk: list[tuple[Any, ...]],
) -> list[Any]:
    return [fn(*row) for row in chunk]


def _get_ray_actor_error_cls() -> type[BaseException]:
    try:
        from ray.exceptions import RayActorError  # type: ignore[import]

        return RayActorError
    except Exception:
        return RuntimeError


def _unwrap_ray_arg(val: Any) -> Any:
    if isinstance(val, BroadcastHandle):
        if val.kind == "ray":
            if val.released or val.raw_ref is None:
                raise RuntimeError("BroadcastHandle has been released.")
            return val.raw_ref
        if val.kind == "inline":
            return val.resolve()
    return val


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
    """Wait for at least one Ray ObjectRef, then drain ready refs."""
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


class RayExecutor(ParallelExecutor):
    """Ray-backed distributed executor with weakref-cached remote wrappers."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        address: str | None = None,
        num_cpus: int | None = None,
        num_gpus: int | None = None,
        cpus_per_task: int = 1,
        gpus_per_task: float = 0.0,
        worker_threads: int = 1,
        include_dashboard: bool = False,
        worker_env: dict[str, str] | None = None,
        reserve_driver_cpus: int = -1,
    ) -> None:
        ray = require_ray()
        self._owns_ray = ensure_ray_initialized(
            address=address,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            worker_threads=worker_threads,
            include_dashboard=include_dashboard,
            worker_env=worker_env,
        )
        cluster = ray.cluster_resources()
        total_cpus = int(cluster.get("CPU", detect_available_cpus()))
        total_gpus = float(cluster.get("GPU", 0.0))
        self._cpus_per_task = max(1, int(cpus_per_task))
        self._gpus_per_task = float(gpus_per_task)
        self._nworkers = compute_worker_slots(
            total_cpus,
            total_gpus=total_gpus,
            requested_workers=nworkers,
            cpus_per_worker=self._cpus_per_task,
            gpus_per_worker=self._gpus_per_task,
            reserve_driver_cpus=reserve_driver_cpus,
        )
        self._remote_cache: weakref.WeakKeyDictionary[Any, Any] = (
            weakref.WeakKeyDictionary()
        )
        self._fallback_cache: OrderedDict[Any, Any] = OrderedDict()

    @property
    def nworkers(self) -> int:
        return self._nworkers

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _RAY_CAPS

    def scatter(
        self,
        value: Any,
        *,
        broadcast: bool = True,
    ) -> BroadcastHandle[Any]:
        del broadcast
        if isinstance(value, BroadcastHandle) and value.kind == "ray":
            return value
        ray = require_ray()
        obj_ref_cls = getattr(ray, "ObjectRef", ())
        if obj_ref_cls and isinstance(value, obj_ref_cls):
            return BroadcastHandle.from_ray_ref(value)
        return BroadcastHandle.from_ray_ref(ray.put(value))

    def _get_remote(self, fn: Callable[..., Any]) -> Any:
        ray = require_ray()
        try:
            remote = self._remote_cache.get(fn)
            if remote is None:
                remote = ray.remote(
                    num_cpus=self._cpus_per_task,
                    num_gpus=self._gpus_per_task,
                )(fn)
                self._remote_cache[fn] = remote
            return remote
        except TypeError:
            try:
                key: Any = fn
                remote = self._fallback_cache.get(key)
            except TypeError:
                return ray.remote(
                    num_cpus=self._cpus_per_task,
                    num_gpus=self._gpus_per_task,
                )(fn)
            if remote is not None:
                self._fallback_cache.move_to_end(key)
                return remote
            remote = ray.remote(
                num_cpus=self._cpus_per_task,
                num_gpus=self._gpus_per_task,
            )(fn)
            self._fallback_cache[key] = remote
            while len(self._fallback_cache) > _FALLBACK_CACHE_LIMIT:
                self._fallback_cache.popitem(last=False)
            return remote

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        u_args = tuple(_unwrap_ray_arg(a) for a in args)
        u_kw = {k: _unwrap_ray_arg(v) for k, v in kwargs.items()}
        return self._get_remote(fn).remote(*u_args, **u_kw)

    def get(self, future: Any) -> Any:
        ray = require_ray()
        return ray.get(future)

    def cancel(self, future: Any) -> bool:
        ray = require_ray()
        try:
            ready, _ = ray.wait([future], num_returns=1, timeout=0.0)
            if ready:
                return False
            ray.cancel(future, force=False)
            return True
        except Exception:
            return False

    def wait(
        self,
        futures: Sequence[Any],
        *,
        return_when: str = "FIRST_COMPLETED",
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        _validate_return_when(return_when)
        futs = list(futures)
        if not futs:
            return [], []
        ray = require_ray()
        num_returns = len(futs) if return_when == "ALL_COMPLETED" else 1
        ready, pending = ray.wait(
            futs, num_returns=num_returns, timeout=timeout, fetch_local=False
        )
        return list(ready), list(pending)

    def wait_batch(
        self,
        futures: Sequence[Any],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        return ray_wait_ready(
            futures,
            max_returns=max_returns,
            timeout=timeout,
            fetch_local=False,
        )

    def map(
        self,
        fn: Callable[..., Any],
        *iterables: Iterable[Any],
        chunksize: int | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        rows = list(zip(*iterables, strict=False))
        if not rows:
            return []
        ray = require_ray()
        if chunksize is not None:
            cs = max(1, int(chunksize))
        elif len(rows) > max(1, self._nworkers) * 4:
            cs = _auto_chunksize(len(rows), self._nworkers, None)
        else:
            cs = 1

        if cs > 1:
            chunks = [rows[i : i + cs] for i in range(0, len(rows), cs)]
            refs = [self.submit(_ray_run_chunk, fn, ch) for ch in chunks]
            parts = (
                list(ray.get(refs, timeout=timeout))
                if timeout is not None
                else list(ray.get(refs))
            )
            out: list[Any] = []
            for part in parts:
                out.extend(part)
            return out

        refs = [self.submit(fn, *row) for row in rows]
        if timeout is not None:
            return list(ray.get(refs, timeout=timeout))
        return list(ray.get(refs))

    def shutdown(self, wait: bool = True) -> None:
        del wait
        if self._owns_ray:
            ray = require_ray()
            if ray.is_initialized():
                ray.shutdown()
            self._owns_ray = False


class _RayHostedWorkerImpl:
    """Plain Python actor body wrapped by ``ray.remote`` for RayWorkerPool."""

    def __init__(
        self,
        slot: int,
        worker_factory: Callable[[int], Any],
        worker_threads: int,
        cache_specs: dict[str, MethodCacheSpec],
    ) -> None:
        mark_worker_process(True)
        limit_threads(worker_threads, overwrite=True)
        self._worker = worker_factory(slot)
        apply_thread_budget(worker_threads)
        self._cache_specs = dict(cache_specs)

    def _invoke(
        self,
        method: str,
        n_pos: int,
        kw_names: tuple[str, ...],
        cache_keys: Mapping[int | str, Any] | None,
        *flat_values: Any,
    ) -> Any:
        # Flat argument unpacking allows Ray to natively resolve ObjectRefs
        # passed in top-level positional slots via Plasma zero-copy.
        pos_args = tuple(resolve_broadcast(a) for a in flat_values[:n_pos])
        kw_args = {
            name: resolve_broadcast(val)
            for name, val in zip(
                kw_names, flat_values[n_pos:], strict=True
            )
        }
        spec = self._cache_specs.get(method)
        if spec is not None and cache_keys:
            if not isinstance(self._worker, WorkerCacheMixin):
                raise TypeError(
                    f"Worker {type(self._worker).__name__} must inherit from "
                    "WorkerCacheMixin when method_cache_specs is configured "
                    f"for method {method!r}."
                )
            pos_args, kw_args = self._worker._resolve_cached_call(
                pos_args, kw_args, spec, cache_keys
            )
        return getattr(self._worker, method)(*pos_args, **kw_args)

    def _close_worker(self) -> None:
        close_fn = getattr(self._worker, "close", None)
        if callable(close_fn):
            close_fn()


_HOSTED_ACTOR_CACHE: weakref.WeakKeyDictionary[Any, Any] = (
    weakref.WeakKeyDictionary()
)


def _get_hosted_actor_cls(ray: Any) -> Any:
    cached = _HOSTED_ACTOR_CACHE.get(ray)
    if cached is not None:
        return cached
    cls = ray.remote(_RayHostedWorkerImpl)
    try:
        _HOSTED_ACTOR_CACHE[ray] = cls
    except TypeError:
        pass
    return cls


class RayWorkerPool:
    """Persistent Ray pool implementing :class:`WorkerPoolProtocol`.

    Supports both plain Python ``worker_factory(slot)`` callables (wrapped
    automatically inside Ray remote actors with thread pinning and transparent
    ``WorkerCacheMixin`` resolution) and custom pre-decorated Ray
    ``actor_factory(slot)`` callables.
    """

    def __init__(
        self,
        worker_factory: Callable[[int], Any] | None = None,
        size: int | None = None,
        *,
        actor_factory: Callable[[int], Any] | None = None,
        address: str | None = None,
        num_cpus: int | None = None,
        num_gpus: int | None = None,
        cpus_per_worker: int = 1,
        gpus_per_worker: float = 0.0,
        worker_threads: int | None = None,
        max_inflight_per_worker: int = 1,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
        include_dashboard: bool = False,
        worker_env: Mapping[str, str] | None = None,
        reserve_driver_cpus: int = -1,
    ) -> None:
        if (worker_factory is None) == (actor_factory is None):
            raise ValueError(
                "Provide exactly one of 'worker_factory' or 'actor_factory'."
            )
        ray = require_ray()
        eff_cpus = max(1, int(cpus_per_worker))
        eff_gpus = max(0.0, float(gpus_per_worker))
        eff_threads = (
            eff_cpus
            if worker_threads is None
            else max(1, int(worker_threads))
        )
        local_cpus = (
            num_cpus
            if num_cpus is not None
            else (
                max(1, int(size)) * eff_cpus
                if (address is None and size is not None and int(size) > 0)
                else None
            )
        )
        self._owns_ray = ensure_ray_initialized(
            address=address,
            num_cpus=local_cpus,
            num_gpus=num_gpus,
            worker_threads=eff_threads,
            include_dashboard=include_dashboard,
            worker_env=worker_env,
        )
        cluster = (
            ray.cluster_resources() if hasattr(ray, "cluster_resources") else {}
        )
        total_cpus = int(cluster.get("CPU", detect_available_cpus()))
        total_gpus = float(cluster.get("GPU", 0.0))
        if size is not None and int(size) > 0 and actor_factory is not None:
            n = int(size)
        else:
            eff_reserve = (
                0
                if (
                    size is not None
                    and int(size) > 0
                    and int(reserve_driver_cpus) < 0
                )
                else reserve_driver_cpus
            )
            n = compute_worker_slots(
                total_cpus,
                total_gpus=total_gpus,
                requested_workers=size,
                cpus_per_worker=eff_cpus,
                gpus_per_worker=eff_gpus,
                reserve_driver_cpus=eff_reserve,
            )
        self._size = max(1, n)
        self._cpus_per_worker = eff_cpus
        self._gpus_per_worker = eff_gpus
        self._worker_threads = eff_threads
        self._max_per_worker = max(1, int(max_inflight_per_worker))
        self._cache_specs = dict(method_cache_specs or {})
        self._hosted_mode = worker_factory is not None
        self._worker_factory = worker_factory
        self._actor_factory = actor_factory
        self._factory_ref = (
            ray.put(worker_factory) if worker_factory is not None else None
        )
        self._specs_ref = (
            ray.put(self._cache_specs) if worker_factory is not None else None
        )
        self._actors: list[Any] = []
        try:
            for i in range(self._size):
                self._actors.append(self._spawn_actor(i))
        except BaseException:
            for actor in self._actors:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass
            self._actors.clear()
            self._factory_ref = None
            self._specs_ref = None
            if self._owns_ray:
                if ray.is_initialized():
                    ray.shutdown()
                self._owns_ray = False
            raise
        self._generations: list[int] = [0] * self._size
        self._sched = _SlotScheduler(self._size, self._max_per_worker)
        self._mirrors = self._sched.mirrors
        self._actor_error_cls = _get_ray_actor_error_cls()
        # ref -> (slot, gen, meta, cache_updates)
        self._pending: dict[Any, tuple[int, int, Any, list[_CacheUpdate]]] = {}
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._pending)

    @property
    def has_idle(self) -> bool:
        if self._closed:
            return False
        return self._sched.has_idle

    @property
    def idle_capacity(self) -> int:
        if self._closed:
            return 0
        return self._sched.remaining_capacity

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _RAY_CAPS

    @property
    def actors(self) -> list[Any]:
        return list(self._actors)

    def scatter(
        self, value: Any, *, broadcast: bool = True
    ) -> BroadcastHandle[Any]:
        del broadcast
        if isinstance(value, BroadcastHandle) and value.kind == "ray":
            return value
        ray = require_ray()
        obj_ref_cls = getattr(ray, "ObjectRef", ())
        if obj_ref_cls and isinstance(value, obj_ref_cls):
            return BroadcastHandle.from_ray_ref(value)
        return BroadcastHandle.from_ray_ref(ray.put(value))

    def _spawn_actor(self, slot: int) -> Any:
        if self._actor_factory is not None:
            return self._actor_factory(slot)
        ray = require_ray()
        actor_cls = _get_hosted_actor_cls(ray)
        opts: dict[str, Any] = {
            "num_cpus": self._cpus_per_worker,
            "max_concurrency": 1,
        }
        if self._gpus_per_worker > 0.0:
            opts["num_gpus"] = self._gpus_per_worker
        return actor_cls.options(**opts).remote(
            slot,
            self._factory_ref,
            self._worker_threads,
            self._specs_ref,
        )

    def _respawn(self, slot: int, expected_gen: int | None = None) -> None:
        if expected_gen is not None and self._generations[slot] != expected_gen:
            return
        ray = require_ray()
        try:
            ray.kill(self._actors[slot], no_restart=True)
        except Exception:
            pass
        self._generations[slot] += 1
        self._sched.reset_slot(slot)
        if not self._closed:
            self._actors[slot] = self._spawn_actor(slot)

    def _remote_call(
        self,
        slot: int,
        method: str,
        call_args: tuple[Any, ...],
        call_kwargs: dict[str, Any],
        spec: MethodCacheSpec | None,
        eff_keys: dict[int | str, Any],
    ) -> Any:
        u_args = tuple(_unwrap_ray_arg(a) for a in call_args)
        u_kw = {k: _unwrap_ray_arg(v) for k, v in call_kwargs.items()}
        actor = self._actors[slot]
        if self._hosted_mode:
            kw_names = tuple(u_kw.keys())
            flat = (*u_args, *(u_kw[k] for k in kw_names))
            return actor._invoke.remote(
                method,
                len(u_args),
                kw_names,
                eff_keys if (spec is not None and eff_keys) else None,
                *flat,
            )
        if spec is not None and eff_keys:
            u_kw.setdefault("_cache_keys", dict(eff_keys))
        return getattr(actor, method).remote(*u_args, **u_kw)

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise RuntimeError("RayWorkerPool is closed.")
        if timeout is not None and float(timeout) <= 0.0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        spec = self._cache_specs.get(method)
        eff_preview = (
            self._sched.mirrors[0].derive_effective_keys(
                args, kwargs, spec, cache_keys
            )
            if spec is not None
            else None
        )
        slot = self._sched.pick_slot(spec, eff_preview)
        call_args, call_kwargs, eff_keys, updates = self._sched.mirrors[
            slot
        ].prepare_call(
            args,
            kwargs,
            spec,
            cache_keys,
            precomputed_keys=eff_preview,
        )
        ref = self._remote_call(
            slot, method, call_args, call_kwargs, spec, eff_keys
        )
        self._sched.acquire(slot, updates)
        self._pending[ref] = (slot, self._generations[slot], meta, updates)
        if timeout is not None:
            import time as _time

            if not hasattr(self, "_deadlines"):
                self._deadlines: dict[Any, float] = {}
            self._deadlines[ref] = _time.monotonic() + float(timeout)
        return ref

    def submit_many(
        self,
        method: str,
        args_iter: Iterable[tuple[Any, ...]],
        *,
        metas: Iterable[Any] | None = None,
        cache_keys_iter: Iterable[Mapping[int | str, Any] | None] | None = None,
    ) -> list[Any]:
        """Batch-submit multiple calls to ``method``."""
        args_list = list(args_iter)
        if not args_list:
            return []
        meta_list = (
            list(metas) if metas is not None else [None] * len(args_list)
        )
        ck_list = (
            list(cache_keys_iter)
            if cache_keys_iter is not None
            else [None] * len(args_list)
        )
        return [
            self.submit(method, *a, meta=m, cache_keys=ck)
            for a, m, ck in zip(args_list, meta_list, ck_list, strict=True)
        ]

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]:
        if not self._pending:
            return []
        ray = require_ray()
        actor_err_cls = self._actor_error_cls
        deadlines: dict[Any, float] = getattr(self, "_deadlines", {})
        eff_timeout = timeout
        if deadlines:
            import time as _time

            now = _time.monotonic()
            expired = [r for r, dl in list(deadlines.items()) if now >= dl]
            if expired:
                out_exp: list[tuple[Any, Any, BaseException | None]] = []
                for ref in expired[: max(1, int(max_returns))]:
                    deadlines.pop(ref, None)
                    entry = self._pending.pop(ref, None)
                    if entry is None:
                        continue
                    slot, gen, meta, _ = entry
                    try:
                        ray.cancel(ref, force=True)
                    except Exception:
                        pass
                    self._respawn(slot, expected_gen=gen)
                    out_exp.append(
                        (
                            None,
                            meta,
                            TimeoutError("RayWorkerPool task timed out."),
                        )
                    )
                if out_exp:
                    return out_exp
            min_rem = max(0.0, min(deadlines.values()) - now)
            eff_timeout = (
                min_rem
                if eff_timeout is None
                else min(float(eff_timeout), min_rem)
            )

        done, _ = ray_wait_ready(
            list(self._pending.keys()),
            max_returns=max_returns,
            timeout=eff_timeout,
            fetch_local=False,
        )
        if not done:
            return []
        for ref in done:
            deadlines.pop(ref, None)
        entries = [self._pending.pop(ref) for ref in done]
        for slot, gen, _, _ in entries:
            if gen == self._generations[slot]:
                self._sched.release(slot)
        try:
            values = ray.get(done)
        except Exception:
            values = None
        if values is not None:
            out: list[tuple[Any, Any, BaseException | None]] = []
            for (slot, gen, meta, updates), val in zip(
                entries, values, strict=True
            ):
                if updates and gen == self._generations[slot]:
                    self._sched.commit_updates(slot, updates)
                out.append((val, meta, None))
            return out

        out = []
        for ref, (slot, gen, meta, updates) in zip(done, entries, strict=True):
            try:
                val = ray.get(ref)
                if updates and gen == self._generations[slot]:
                    self._sched.commit_updates(slot, updates)
                out.append((val, meta, None))
            except actor_err_cls as exc:
                self._respawn(slot, expected_gen=gen)
                out.append((None, meta, exc))
            except Exception as exc:
                if updates and gen == self._generations[slot]:
                    self._sched.discard_updates(slot, updates)
                out.append((None, meta, exc))
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        results: list[tuple[Any, Any, BaseException | None]] = []
        while self._pending:
            results.extend(
                self.wait_batch(max_returns=len(self._pending), timeout=None)
            )
        return results

    def cancel_pending(self) -> int:
        """Cancel all pending tasks without forcing actor termination."""
        return self.cancel_all(kill_running=False)

    def cancel_all(self, *, kill_running: bool = False) -> int:
        """Cancel pending tasks; optionally force-kill and respawn actors."""
        if not self._pending:
            return 0
        ray = require_ray()
        count = len(self._pending)
        busy_slots: set[int] = set()
        for ref, (slot, gen, _, updates) in list(self._pending.items()):
            try:
                ray.cancel(ref, force=kill_running)
            except Exception:
                pass
            if gen == self._generations[slot]:
                self._sched.release(slot)
                if updates:
                    self._sched.discard_updates(slot, updates)
                busy_slots.add(slot)
        self._pending.clear()
        if hasattr(self, "_deadlines"):
            self._deadlines.clear()
        if kill_running:
            for slot in sorted(busy_slots):
                self._respawn(slot)
        return count

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        ray = require_ray()
        actor_err_cls = self._actor_error_cls

        ref = self.submit(method, *args, cache_keys=cache_keys, **kwargs)
        slot, gen, _, updates = self._pending.pop(ref)
        try:
            val = (
                ray.get(ref)
                if timeout is None
                else ray.get(ref, timeout=float(timeout))
            )
            if updates and gen == self._generations[slot]:
                self._sched.commit_updates(slot, updates)
            return val
        except actor_err_cls:
            self._respawn(slot, expected_gen=gen)
            raise
        except BaseException as exc:
            is_timeout = isinstance(exc, TimeoutError) or (
                type(exc).__name__ == "GetTimeoutError"
            )
            if is_timeout:
                try:
                    ray.cancel(ref, force=True)
                except Exception:
                    pass
                self._respawn(slot, expected_gen=gen)
            elif updates and gen == self._generations[slot]:
                self._sched.discard_updates(slot, updates)
            raise
        finally:
            if gen == self._generations[slot]:
                self._sched.release(slot)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ray = require_ray()
        self._pending.clear()
        if getattr(self, "_hosted_mode", False) and self._actors:
            close_refs = []
            for actor in self._actors:
                try:
                    close_refs.append(actor._close_worker.remote())
                except Exception:
                    pass
            if close_refs:
                try:
                    ray.wait(
                        close_refs,
                        num_returns=len(close_refs),
                        timeout=2.0,
                    )
                except Exception:
                    pass
        for actor in self._actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        self._actors.clear()
        self._factory_ref = None
        self._specs_ref = None
        self._sched.reset_all()
        if self._owns_ray:
            if ray.is_initialized():
                ray.shutdown()
            self._owns_ray = False


class RayActorPool:
    """Backward-compatible Ray actor pool preserving ``(ref, val_or_exc)``."""

    def __init__(
        self,
        actor_factory: Callable[[int], Any],
        size: int,
        *,
        max_inflight_per_actor: int = 1,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
    ) -> None:
        require_ray()
        n = max(1, int(size))
        self._actor_factory = actor_factory
        self._size = n
        self._max_per_actor = max(1, int(max_inflight_per_actor))
        self._cache_specs = dict(method_cache_specs or {})
        self._actors: list[Any] = [actor_factory(i) for i in range(n)]
        self._generations: list[int] = [0] * n
        self._sched = _SlotScheduler(n, self._max_per_actor)
        self._mirrors = self._sched.mirrors
        self._actor_error_cls = _get_ray_actor_error_cls()
        # ref -> (slot, gen, cache_updates)
        self._pending: dict[Any, tuple[int, int, list[_CacheUpdate]]] = {}
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._pending)

    @property
    def has_idle(self) -> bool:
        if self._closed:
            return False
        return self._sched.has_idle

    @property
    def idle_capacity(self) -> int:
        if self._closed:
            return 0
        return self._sched.remaining_capacity

    @property
    def actors(self) -> list[Any]:
        return list(self._actors)

    def _respawn(self, slot: int, expected_gen: int | None = None) -> None:
        if expected_gen is not None and self._generations[slot] != expected_gen:
            return
        ray = require_ray()
        try:
            ray.kill(self._actors[slot], no_restart=True)
        except Exception:
            pass
        self._actors[slot] = self._actor_factory(slot)
        self._generations[slot] += 1
        self._sched.reset_slot(slot)

    def submit(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise RuntimeError("RayActorPool is closed.")
        spec = self._cache_specs.get(method)
        eff_preview = (
            self._sched.mirrors[0].derive_effective_keys(
                args, kwargs, spec, cache_keys
            )
            if spec is not None
            else None
        )
        slot = self._sched.pick_slot(spec, eff_preview)
        call_args, call_kwargs, eff_keys, updates = self._sched.mirrors[
            slot
        ].prepare_call(
            args,
            kwargs,
            spec,
            cache_keys,
            precomputed_keys=eff_preview,
        )
        if spec is not None and eff_keys:
            call_kwargs.setdefault("_cache_keys", dict(eff_keys))
        ref = getattr(self._actors[slot], method).remote(
            *call_args, **call_kwargs
        )
        self._sched.acquire(slot, updates)
        self._pending[ref] = (slot, self._generations[slot], updates)
        return ref

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any]]:
        """Wait for up to ``max_returns`` tasks; errors give ``(ref, exc)``."""
        if not self._pending:
            return []
        ray = require_ray()
        actor_err_cls = self._actor_error_cls

        done, _ = ray_wait_ready(
            list(self._pending.keys()),
            max_returns=max_returns,
            timeout=timeout,
            fetch_local=False,
        )
        if not done:
            return []
        entries = [self._pending.pop(ref) for ref in done]
        for slot, gen, _ in entries:
            if gen == self._generations[slot]:
                self._sched.release(slot)
        try:
            values = ray.get(done)
            for (slot, gen, updates), _ in zip(entries, values, strict=True):
                if updates and gen == self._generations[slot]:
                    self._sched.commit_updates(slot, updates)
            return list(zip(done, values, strict=True))
        except Exception:
            out: list[tuple[Any, Any]] = []
            for ref, (slot, gen, updates) in zip(done, entries, strict=True):
                try:
                    val = ray.get(ref)
                    if updates and gen == self._generations[slot]:
                        self._sched.commit_updates(slot, updates)
                    out.append((ref, val))
                except actor_err_cls as exc:
                    self._respawn(slot, expected_gen=gen)
                    out.append((ref, exc))
                except Exception as exc:
                    if updates and gen == self._generations[slot]:
                        self._sched.discard_updates(slot, updates)
                    out.append((ref, exc))
            return out

    def drain(self) -> list[tuple[Any, Any]]:
        results: list[tuple[Any, Any]] = []
        while self._pending:
            results.extend(self.wait_batch(max_returns=len(self._pending)))
        return results

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any:
        ray = require_ray()
        actor_err_cls = self._actor_error_cls

        ref = self.submit(method, *args, **kwargs)
        slot, gen, updates = self._pending.pop(ref)
        try:
            val = ray.get(ref)
            if updates and gen == self._generations[slot]:
                self._sched.commit_updates(slot, updates)
            return val
        except actor_err_cls:
            self._respawn(slot, expected_gen=gen)
            raise
        except BaseException as exc:
            is_timeout = isinstance(exc, TimeoutError) or (
                type(exc).__name__ == "GetTimeoutError"
            )
            if is_timeout:
                try:
                    ray.cancel(ref, force=True)
                except Exception:
                    pass
                self._respawn(slot, expected_gen=gen)
            elif updates and gen == self._generations[slot]:
                self._sched.discard_updates(slot, updates)
            raise
        finally:
            if gen == self._generations[slot]:
                self._sched.release(slot)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ray = require_ray()
        self._pending.clear()
        if getattr(self, "_hosted_mode", False) and self._actors:
            close_refs = []
            for actor in self._actors:
                try:
                    close_refs.append(actor._close_worker.remote())
                except Exception:
                    pass
            if close_refs:
                try:
                    ray.wait(
                        close_refs,
                        num_returns=len(close_refs),
                        timeout=2.0,
                    )
                except Exception:
                    pass
        for actor in self._actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        self._actors.clear()
        self._sched.reset_all()


class StatelessRayPool:
    """Sliding-window stateless Ray dispatcher matching ActorPoolProtocol."""

    def __init__(
        self,
        task_map: Mapping[str, Any],
        size: int,
    ) -> None:
        require_ray()
        self._task_map = dict(task_map)
        self._size = max(1, int(size))
        self._pending: set[Any] = set()
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._pending)

    @property
    def has_idle(self) -> bool:
        return (not self._closed) and (len(self._pending) < self._size)

    @property
    def idle_capacity(self) -> int:
        if self._closed:
            return 0
        return max(0, self._size - len(self._pending))

    def submit(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        del cache_keys
        if self._closed:
            raise RuntimeError("StatelessRayPool is closed.")
        if method not in self._task_map:
            raise KeyError(f"Unknown stateless task {method!r}")
        ref = self._task_map[method].remote(*args, **kwargs)
        self._pending.add(ref)
        return ref

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any]]:
        if not self._pending:
            return []
        ray = require_ray()
        done, _ = ray_wait_ready(
            list(self._pending),
            max_returns=max_returns,
            timeout=timeout,
            fetch_local=False,
        )
        if not done:
            return []
        for ref in done:
            self._pending.discard(ref)
        try:
            values = ray.get(done)
            return list(zip(done, values, strict=True))
        except Exception:
            out: list[tuple[Any, Any]] = []
            for ref in done:
                try:
                    out.append((ref, ray.get(ref)))
                except Exception as exc:
                    out.append((ref, exc))
            return out

    def drain(self) -> list[tuple[Any, Any]]:
        results: list[tuple[Any, Any]] = []
        while self._pending:
            results.extend(self.wait_batch(max_returns=len(self._pending)))
        return results

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any:
        ray = require_ray()
        ref = self.submit(method, *args, **kwargs)
        self._pending.discard(ref)
        return ray.get(ref)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pending:
            ray = require_ray()
            for ref in list(self._pending):
                try:
                    ray.cancel(ref, force=False)
                except Exception:
                    pass
            self._pending.clear()
