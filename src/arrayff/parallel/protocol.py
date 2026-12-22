"""Core protocols, capabilities, broadcast handles and worker cache specs.

This module imports only the Python standard library so importing
:mod:`arrayff.parallel` imposes minimal cold-start latency and zero heavy
third-party imports.
"""

from __future__ import annotations

import abc
import dataclasses as dc
import os
import pickle
import sys
import tempfile
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any, Protocol, Self, cast, runtime_checkable

__all__ = [
    "ActorPoolProtocol",
    "BroadcastHandle",
    "CACHE_SENTINEL",
    "ExecutorCapabilities",
    "MethodCacheSpec",
    "ParallelExecutor",
    "WorkerCacheMixin",
    "WorkerPoolProtocol",
    "clear_broadcast_cache",
    "resolve_broadcast",
]

_MISSING = object()
_VALID_RETURN_WHEN = ("FIRST_COMPLETED", "ALL_COMPLETED")
_BROADCAST_CACHE_LOCK = threading.Lock()
_BROADCAST_FILE_CACHE: OrderedDict[str, Any] = OrderedDict()
_BROADCAST_CACHE_MAX = 32


def _after_fork_broadcast_cache() -> None:
    with _BROADCAST_CACHE_LOCK:
        _BROADCAST_FILE_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_broadcast_cache)


def _validate_return_when(return_when: str) -> str:
    if return_when not in _VALID_RETURN_WHEN:
        raise ValueError(
            f"Unknown return_when={return_when!r}; expected one of "
            f"{_VALID_RETURN_WHEN}."
        )
    return return_when


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _close_bundle_quiet(bundle: Any) -> None:
    try:
        bundle.close()
    except Exception:
        pass


def clear_broadcast_cache() -> None:
    """Clear the worker-local LRU cache used by file-backed broadcasts."""
    with _BROADCAST_CACHE_LOCK:
        _BROADCAST_FILE_CACHE.clear()


@dc.dataclass(frozen=True)
class ExecutorCapabilities:
    """Declarative capability descriptor for a parallel backend.

    Attributes:
        is_distributed: True for multi-node or cluster-capable backends.
        supports_cancel: True when in-flight cancellation is supported.
        supports_gpu: True when GPU resource scheduling is natively supported.
        supports_stateful_pool: True when persistent stateful worker pools are
            supported under :class:`WorkerPoolProtocol`.
        supports_affinity: True when cache-affinity routing to a specific
            worker slot is supported.
        supports_respawn: True when crashed worker slots can be replaced
            without aborting the whole job.
        supports_shared_memory: True when local POSIX shared memory works
            between driver and workers.
        supports_dynamic_scatter: True when dynamic post-startup read-only
            object broadcasting (:meth:`ParallelExecutor.scatter`) avoids
            per-task re-serialization across workers.
        requires_spmd: True when all ranks execute the entry script together
            (e.g. ``MPICommExecutor`` or ``dask-mpi``).
    """

    is_distributed: bool = False
    supports_cancel: bool = True
    supports_gpu: bool = False
    supports_stateful_pool: bool = False
    supports_affinity: bool = False
    supports_respawn: bool = False
    supports_shared_memory: bool = False
    supports_dynamic_scatter: bool = True
    requires_spmd: bool = False


def _reconstruct_broadcast_handle(
    kind: str,
    key: str,
    payload: Any,
) -> BroadcastHandle[Any]:
    return BroadcastHandle(
        kind=kind,
        key=key,
        payload=payload,
        _owner=False,
    )


class BroadcastHandle[T]:
    """Cross-backend read-only broadcast handle created by ``scatter``.

    Supported ``kind`` values:

    * ``"inline"``: Direct in-memory value (zero-copy for serial/thread,
      passthrough fallback for backends without dynamic scatter).
    * ``"file"``: Host-owned temporary pickle file cached once per worker
      process in a bounded LRU cache.
    * ``"shm"``: POSIX :class:`~arrayff.parallel.shm.SharedArrayBundle`
      for a single NumPy array (zero-copy read-only views in workers).
    * ``"ray"``: Native ``ray.ObjectRef`` stored in Plasma.
    * ``"dask"``: Native ``distributed.Future`` scattered across Dask workers.
    """

    __slots__ = (
        "__weakref__",
        "_finalizer",
        "_key",
        "_kind",
        "_owner",
        "_payload",
        "_released",
        "_resource",
    )

    def __init__(
        self,
        *,
        kind: str,
        key: str,
        payload: Any,
        resource: Any = None,
        cleanup: Callable[..., Any] | None = None,
        cleanup_args: tuple[Any, ...] = (),
        _owner: bool = True,
    ) -> None:
        self._kind = str(kind)
        self._key = str(key)
        self._payload = payload
        self._resource = resource
        self._owner = bool(_owner)
        self._released = False
        self._finalizer: weakref.finalize | None = None
        if self._owner and cleanup is not None:
            self._finalizer = weakref.finalize(self, cleanup, *cleanup_args)

    @classmethod
    def inline(cls, value: T, *, key: str | None = None) -> BroadcastHandle[T]:
        """Wrap ``value`` directly without copying or IPC staging."""
        tok = key or f"inline:{uuid.uuid4().hex}"
        return cls(kind="inline", key=tok, payload=value, _owner=True)

    @classmethod
    def from_file(cls, value: T) -> BroadcastHandle[T]:
        """Stage ``value`` into a driver-owned temporary pickle file."""
        token = f"file:{uuid.uuid4().hex}"
        fd, path = tempfile.mkstemp(prefix="arrayff_bcast_", suffix=".pkl")
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            _unlink_quiet(path)
            raise
        return cls(
            kind="file",
            key=token,
            payload=path,
            resource=path,
            cleanup=_unlink_quiet,
            cleanup_args=(path,),
            _owner=True,
        )

    @classmethod
    def from_shm_array(cls, arr: Any) -> BroadcastHandle[Any]:
        """Stage a non-object NumPy array into POSIX shared memory."""
        from arrayff.parallel.shm import SharedArrayBundle

        bundle = SharedArrayBundle({"_": arr})
        ref = bundle.ref
        return cls(
            kind="shm",
            key=f"shm:{ref.shm_name}",
            payload=ref,
            resource=bundle,
            cleanup=_close_bundle_quiet,
            cleanup_args=(bundle,),
            _owner=True,
        )

    @classmethod
    def from_ray_ref(cls, ref: Any) -> BroadcastHandle[Any]:
        """Wrap an existing ``ray.ObjectRef``."""
        hex_fn = getattr(ref, "hex", None)
        key = f"ray:{hex_fn()}" if callable(hex_fn) else f"ray:{id(ref)}"
        return cls(kind="ray", key=key, payload=ref, _owner=True)

    @classmethod
    def from_dask_future(cls, future: Any) -> BroadcastHandle[Any]:
        """Wrap an existing ``distributed.Future``."""
        fkey = getattr(future, "key", None)
        key = f"dask:{fkey}" if fkey is not None else f"dask:{id(future)}"
        return cls(kind="dask", key=key, payload=future, _owner=True)

    @property
    def kind(self) -> str:
        """Transport mechanism backing this handle."""
        return self._kind

    @property
    def key(self) -> str:
        """Stable string identifier usable for worker cache-affinity keys."""
        return self._key

    @property
    def raw_ref(self) -> Any:
        """Backend-native handle (``ObjectRef`` / ``Future``) or ``None``."""
        if self._kind in ("ray", "dask"):
            return self._payload
        return None

    def resolve(self) -> T:
        """Materialize the underlying read-only object in driver or worker."""
        kind = self._kind
        if kind == "inline":
            return cast(T, self._payload)
        if kind == "file":
            with _BROADCAST_CACHE_LOCK:
                hit = _BROADCAST_FILE_CACHE.get(self._key)
                if hit is not None:
                    _BROADCAST_FILE_CACHE.move_to_end(self._key)
                    return cast(T, hit)
            with open(self._payload, "rb") as fh:
                loaded = pickle.load(fh)
            with _BROADCAST_CACHE_LOCK:
                _BROADCAST_FILE_CACHE[self._key] = loaded
                _BROADCAST_FILE_CACHE.move_to_end(self._key)
                while len(_BROADCAST_FILE_CACHE) > _BROADCAST_CACHE_MAX:
                    _BROADCAST_FILE_CACHE.popitem(last=False)
            return cast(T, loaded)
        if kind == "shm":
            from arrayff.parallel.shm import resolve_shared_arrays

            arrays, _ = resolve_shared_arrays(
                self._payload, cache=True, readonly=True, copy=False
            )
            return cast(T, arrays["_"])
        if kind == "ray":
            from arrayff.parallel.registry import require_ray

            return cast(T, require_ray().get(self._payload))
        if kind == "dask":
            if self._payload is None:
                raise RuntimeError("BroadcastHandle has already been released.")
            return cast(T, self._payload.result())
        raise ValueError(f"Unknown BroadcastHandle kind: {kind!r}")

    def release(self) -> None:
        """Release any driver-owned storage or backend reference."""
        if self._released:
            return
        self._released = True
        fin = self._finalizer
        self._finalizer = None
        if fin is not None:
            fin()
        if self._kind == "dask" and self._owner and self._payload is not None:
            rel = getattr(self._payload, "release", None)
            if callable(rel):
                try:
                    rel()
                except Exception:
                    pass
        self._resource = None
        if self._kind in ("ray", "dask"):
            self._payload = None

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_broadcast_handle,
            (self._kind, self._key, self._payload),
        )

    def __enter__(self) -> BroadcastHandle[T]:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


def resolve_broadcast(value: Any) -> Any:
    """Resolve ``value`` if it is a :class:`BroadcastHandle`, else pass thru."""
    if isinstance(value, BroadcastHandle):
        return value.resolve()
    return value


def _extract_auto_cache_key(val: Any) -> Any:
    """Return a cache key if ``val`` carries a stable handle/ref identity."""
    if isinstance(val, BroadcastHandle):
        return val.key
    ray_mod = sys.modules.get("ray")
    if ray_mod is not None:
        obj_ref_cls = getattr(ray_mod, "ObjectRef", None)
        if obj_ref_cls is not None and isinstance(val, obj_ref_cls):
            hex_fn = getattr(val, "hex", None)
            if callable(hex_fn):
                return f"ray:{hex_fn()}"
    dist_mod = sys.modules.get("distributed")
    if dist_mod is not None:
        fut_cls = getattr(dist_mod, "Future", None)
        if fut_cls is not None and isinstance(val, fut_cls):
            fkey = getattr(val, "key", None)
            if fkey is not None:
                return f"dask:{fkey}"
    return _MISSING


class _CacheSentinelType:
    """Singleton marker telling a worker to read a cached argument slot."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "CACHE_SENTINEL"

    def __reduce__(self) -> tuple[Callable[[], _CacheSentinelType], tuple[()]]:
        return (_get_cache_sentinel, ())


CACHE_SENTINEL = _CacheSentinelType()


def _get_cache_sentinel() -> _CacheSentinelType:
    return CACHE_SENTINEL


@dc.dataclass(frozen=True)
class MethodCacheSpec:
    """Declarative positional and keyword cache spec for a worker method.

    Attributes:
        latest_slots: Positional ``arg_index -> slot_name`` caching only the
            latest snapshot per worker (superseded snapshots are freed).
        lru_slots: Positional ``arg_index -> (slot_name, max_entries)`` with
            independent per-slot bounded LRU capacity.
        kw_latest_slots: Keyword ``kw_name -> slot_name`` latest-only cache.
        kw_lru_slots: Keyword ``kw_name -> (slot_name, max_entries)`` LRU
            cache.
        affinity_arg: Optional positional ``arg_index`` used to route tasks
            to an idle worker already holding that cached object.
        affinity_kw: Optional keyword ``kw_name`` used for affinity routing
            when ``affinity_arg`` is unset or absent.
    """

    latest_slots: Mapping[int, str] = dc.field(default_factory=dict)
    lru_slots: Mapping[int, tuple[str, int]] = dc.field(default_factory=dict)
    kw_latest_slots: Mapping[str, str] = dc.field(default_factory=dict)
    kw_lru_slots: Mapping[str, tuple[str, int]] = dc.field(default_factory=dict)
    affinity_arg: int | None = None
    affinity_kw: str | None = None

    def __post_init__(self) -> None:
        pos_overlap = set(self.latest_slots).intersection(self.lru_slots)
        if pos_overlap:
            raise ValueError(
                f"Argument indices cannot appear in both latest_slots and "
                f"lru_slots: {sorted(pos_overlap)}"
            )
        kw_overlap = set(self.kw_latest_slots).intersection(self.kw_lru_slots)
        if kw_overlap:
            raise ValueError(
                f"Keyword arguments cannot appear in both kw_latest_slots and "
                f"kw_lru_slots: {sorted(kw_overlap)}"
            )


class WorkerCacheMixin:
    """Worker-side mixin maintaining per-slot latest and bounded LRU caches."""

    def _init_worker_cache(self) -> None:
        self._cache_latest: dict[str, tuple[Any, Any]] = {}
        self._cache_lru: dict[str, OrderedDict[Any, Any]] = {}

    def _ensure_cache(self) -> None:
        if not hasattr(self, "_cache_latest"):
            self._init_worker_cache()

    def _resolve_one_slot(
        self,
        val: Any,
        slot: str,
        key: Any,
        *,
        is_latest: bool,
        max_size: int = 1,
    ) -> Any:
        if is_latest:
            if isinstance(val, _CacheSentinelType):
                cached = self._cache_latest.get(slot)
                if cached is None or cached[0] != key:
                    raise KeyError(
                        f"Worker latest cache miss for slot={slot!r}, "
                        f"key={key!r}"
                    )
                return cached[1]
            self._cache_latest[slot] = (key, val)
            return val
        lru = self._cache_lru.setdefault(slot, OrderedDict())
        if isinstance(val, _CacheSentinelType):
            if key not in lru:
                raise KeyError(
                    f"Worker LRU cache miss for slot={slot!r}, key={key!r}"
                )
            lru.move_to_end(key)
            return lru[key]
        lru[key] = val
        lru.move_to_end(key)
        cap = max(1, int(max_size))
        while len(lru) > cap:
            lru.popitem(last=False)
        return val

    def _resolve_cached_call(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int | str, Any] | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Resolve positional & keyword ``CACHE_SENTINEL`` placeholders."""
        if spec is None or not cache_keys:
            return args, dict(kwargs)
        self._ensure_cache()
        resolved_args = list(args)
        resolved_kwargs = dict(kwargs)
        for idx, slot in spec.latest_slots.items():
            if idx < len(resolved_args) and idx in cache_keys:
                resolved_args[idx] = self._resolve_one_slot(
                    resolved_args[idx],
                    slot,
                    cache_keys[idx],
                    is_latest=True,
                )
        for idx, (slot, max_size) in spec.lru_slots.items():
            if idx < len(resolved_args) and idx in cache_keys:
                resolved_args[idx] = self._resolve_one_slot(
                    resolved_args[idx],
                    slot,
                    cache_keys[idx],
                    is_latest=False,
                    max_size=max_size,
                )
        for kw, slot in spec.kw_latest_slots.items():
            if kw in resolved_kwargs and kw in cache_keys:
                resolved_kwargs[kw] = self._resolve_one_slot(
                    resolved_kwargs[kw],
                    slot,
                    cache_keys[kw],
                    is_latest=True,
                )
        for kw, (slot, max_size) in spec.kw_lru_slots.items():
            if kw in resolved_kwargs and kw in cache_keys:
                resolved_kwargs[kw] = self._resolve_one_slot(
                    resolved_kwargs[kw],
                    slot,
                    cache_keys[kw],
                    is_latest=False,
                    max_size=max_size,
                )
        return tuple(resolved_args), resolved_kwargs

    def _resolve_cached_args(
        self,
        args: tuple[Any, ...],
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int, Any] | None = None,
    ) -> tuple[Any, ...]:
        """Resolve positional ``CACHE_SENTINEL`` placeholders (compat API)."""
        res_args, _ = self._resolve_cached_call(
            args, {}, spec, cache_keys  # type: ignore[arg-type]
        )
        return res_args


# (slot_name, key, is_latest, max_size)
_CacheUpdate = tuple[str, Any, bool, int]


class _DriverSlotMirror:
    """Driver-side mirror of one worker slot's cached objects.

    Mutations are deferred until :meth:`commit_updates` is invoked after a
    remote call succeeds, so failed or cancelled calls never corrupt the
    driver mirror.
    """

    __slots__ = ("latest", "lru")

    def __init__(self) -> None:
        self.latest: dict[str, Any] = {}
        self.lru: dict[str, OrderedDict[Any, None]] = {}

    def reset(self) -> None:
        self.latest.clear()
        self.lru.clear()

    def has_key(
        self, spec: MethodCacheSpec, slot_key: int | str, key: Any
    ) -> bool:
        if isinstance(slot_key, int):
            if slot_key in spec.latest_slots:
                return (
                    self.latest.get(spec.latest_slots[slot_key], _MISSING)
                    == key
                )
            if slot_key in spec.lru_slots:
                slot, _ = spec.lru_slots[slot_key]
                lru = self.lru.get(slot)
                return lru is not None and key in lru
            return False
        if slot_key in spec.kw_latest_slots:
            return (
                self.latest.get(spec.kw_latest_slots[slot_key], _MISSING)
                == key
            )
        if slot_key in spec.kw_lru_slots:
            slot, _ = spec.kw_lru_slots[slot_key]
            lru = self.lru.get(slot)
            return lru is not None and key in lru
        return False

    def derive_effective_keys(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int | str, Any] | None,
    ) -> dict[int | str, Any]:
        """Merge explicit ``cache_keys`` with handle/ref keys when omitted."""
        if spec is None:
            return dict(cache_keys or {})
        eff: dict[int | str, Any] = dict(cache_keys or {})
        for idx in (*spec.latest_slots, *spec.lru_slots):
            if idx not in eff and idx < len(args):
                auto_k = _extract_auto_cache_key(args[idx])
                if auto_k is not _MISSING:
                    eff[idx] = auto_k
        for kw in (*spec.kw_latest_slots, *spec.kw_lru_slots):
            if kw not in eff and kw in kwargs:
                auto_k = _extract_auto_cache_key(kwargs[kw])
                if auto_k is not _MISSING:
                    eff[kw] = auto_k
        return eff

    def prepare_call(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int | str, Any] | None,
    ) -> tuple[
        tuple[Any, ...],
        dict[str, Any],
        dict[int | str, Any],
        list[_CacheUpdate],
    ]:
        """Replace cached arguments with ``CACHE_SENTINEL`` without mutating."""
        if spec is None:
            return args, dict(kwargs), {}, []
        eff = self.derive_effective_keys(args, kwargs, spec, cache_keys)
        if not eff:
            return args, dict(kwargs), {}, []
        out_args = list(args)
        out_kwargs = dict(kwargs)
        updates: list[_CacheUpdate] = []

        for idx, slot in spec.latest_slots.items():
            if idx >= len(out_args) or idx not in eff:
                continue
            key = eff[idx]
            if self.latest.get(slot, _MISSING) == key:
                out_args[idx] = CACHE_SENTINEL
            else:
                updates.append((slot, key, True, 1))
        for idx, (slot, max_size) in spec.lru_slots.items():
            if idx >= len(out_args) or idx not in eff:
                continue
            key = eff[idx]
            lru = self.lru.get(slot)
            if lru is not None and key in lru:
                out_args[idx] = CACHE_SENTINEL
                updates.append((slot, key, False, max_size))
            else:
                updates.append((slot, key, False, max_size))
        for kw, slot in spec.kw_latest_slots.items():
            if kw not in out_kwargs or kw not in eff:
                continue
            key = eff[kw]
            if self.latest.get(slot, _MISSING) == key:
                out_kwargs[kw] = CACHE_SENTINEL
            else:
                updates.append((slot, key, True, 1))
        for kw, (slot, max_size) in spec.kw_lru_slots.items():
            if kw not in out_kwargs or kw not in eff:
                continue
            key = eff[kw]
            lru = self.lru.get(slot)
            if lru is not None and key in lru:
                out_kwargs[kw] = CACHE_SENTINEL
                updates.append((slot, key, False, max_size))
            else:
                updates.append((slot, key, False, max_size))
        return tuple(out_args), out_kwargs, eff, updates

    def commit_updates(self, updates: Sequence[_CacheUpdate]) -> None:
        """Apply deferred mirror updates after a worker call succeeds."""
        for slot, key, is_latest, max_size in updates:
            if is_latest:
                self.latest[slot] = key
            else:
                lru = self.lru.setdefault(slot, OrderedDict())
                lru[key] = None
                lru.move_to_end(key)
                cap = max(1, int(max_size))
                while len(lru) > cap:
                    lru.popitem(last=False)


class ParallelExecutor(abc.ABC):
    """Abstract base class for uniform multi-backend parallel execution."""

    @property
    @abc.abstractmethod
    def nworkers(self) -> int:
        """Maximum concurrency of this executor."""

    @property
    def capabilities(self) -> ExecutorCapabilities:
        """Capability flags describing what this backend supports."""
        return ExecutorCapabilities()

    @abc.abstractmethod
    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        """Submit a callable and return a backend future/reference handle."""

    @abc.abstractmethod
    def get(self, future: Any) -> Any:
        """Block until ``future`` completes and return its result."""

    @abc.abstractmethod
    def cancel(self, future: Any) -> bool:
        """Attempt to cancel ``future``."""

    @abc.abstractmethod
    def wait(
        self,
        futures: Sequence[Any],
        *,
        return_when: str = "FIRST_COMPLETED",
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        """Wait on ``futures`` and return ``(done, pending)``."""

    def wait_batch(
        self,
        futures: Sequence[Any],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        """Return up to ``max_returns`` completed futures and remaining ones."""
        limit = max(1, int(max_returns))
        done, pending = self.wait(
            futures, return_when="FIRST_COMPLETED", timeout=timeout
        )
        if len(done) > limit:
            extra = done[limit:]
            done = done[:limit]
            pending = extra + pending
        return done, pending

    def scatter(
        self,
        value: Any,
        *,
        broadcast: bool = True,
    ) -> BroadcastHandle[Any]:
        """Stage a read-only object for repeated worker tasks."""
        del broadcast
        return BroadcastHandle.inline(value)

    def map(
        self,
        fn: Callable[..., Any],
        *iterables: Iterable[Any],
        chunksize: int | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        """Apply ``fn`` across one or more ``iterables`` preserving order."""
        del chunksize
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        rows = list(zip(*iterables, strict=False))
        if not rows:
            return []
        futs = [self.submit(fn, *row) for row in rows]
        if timeout is not None:
            done, pending = self.wait(
                futs, return_when="ALL_COMPLETED", timeout=timeout
            )
            if pending:
                for p in pending:
                    self.cancel(p)
                raise TimeoutError(
                    f"map() timed out after {timeout}s with "
                    f"{len(pending)} unfinished task(s)."
                )
            del done
        return [self.get(f) for f in futs]

    @abc.abstractmethod
    def shutdown(self, wait: bool = True) -> None:
        """Release underlying worker resources."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.shutdown(wait=True)


@runtime_checkable
class WorkerPoolProtocol(Protocol):
    """Backend-agnostic persistent stateful worker pool protocol.

    Implemented across ``SerialWorkerPool``, ``LocalWorkerPool``,
    ``RayWorkerPool``, and ``DaskWorkerPool``.
    """

    @property
    def size(self) -> int: ...

    @property
    def inflight_count(self) -> int: ...

    @property
    def has_idle(self) -> bool: ...

    @property
    def capabilities(self) -> ExecutorCapabilities: ...

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any: ...

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]: ...

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]: ...

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


@runtime_checkable
class ActorPoolProtocol(Protocol):
    """Legacy Ray actor pool protocol kept for backward compatibility."""

    @property
    def size(self) -> int: ...

    @property
    def inflight_count(self) -> int: ...

    @property
    def has_idle(self) -> bool: ...

    def submit(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any: ...

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any]]: ...

    def drain(self) -> list[tuple[Any, Any]]: ...

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any: ...

    def close(self) -> None: ...
