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
_MPI_BCAST_CACHE_LOCK = threading.Lock()
_MPI_BCAST_CACHE: OrderedDict[str, Any] = OrderedDict()
_MPI_BCAST_CACHE_MAX = 32
_DEV_SHM_MIN_FREE_BYTES = 64 * 1024 * 1024


def _preferred_temp_dir(
    min_free_bytes: int = _DEV_SHM_MIN_FREE_BYTES,
) -> str | None:
    """Return ``/dev/shm`` on Linux when writable with enough free space."""
    if not sys.platform.startswith("linux"):
        return None
    shm_dir = "/dev/shm"
    if not (os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK)):
        return None
    try:
        st = os.statvfs(shm_dir)
        free = int(st.f_bavail) * int(st.f_frsize)
        if free >= max(_DEV_SHM_MIN_FREE_BYTES, int(min_free_bytes)):
            return shm_dir
    except OSError:
        return None
    return None


def _after_fork_broadcast_cache() -> None:
    with _BROADCAST_CACHE_LOCK:
        _BROADCAST_FILE_CACHE.clear()
    with _MPI_BCAST_CACHE_LOCK:
        _MPI_BCAST_CACHE.clear()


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


def _unlink_if_owner(path: str, owner_pid: int) -> None:
    if os.getpid() != owner_pid:
        return
    _unlink_quiet(path)


def _close_bundle_quiet(bundle: Any) -> None:
    try:
        bundle.close()
    except Exception:
        pass


def clear_broadcast_cache() -> None:
    """Clear worker-local LRU caches used by file and MPI broadcasts."""
    with _BROADCAST_CACHE_LOCK:
        _BROADCAST_FILE_CACHE.clear()
    with _MPI_BCAST_CACHE_LOCK:
        _MPI_BCAST_CACHE.clear()


def _register_mpi_broadcast(key: str, value: Any) -> None:
    """Store an MPI-broadcast read-only object in the worker LRU cache."""
    with _MPI_BCAST_CACHE_LOCK:
        _MPI_BCAST_CACHE[key] = value
        _MPI_BCAST_CACHE.move_to_end(key)
        while len(_MPI_BCAST_CACHE) > _MPI_BCAST_CACHE_MAX:
            _MPI_BCAST_CACHE.popitem(last=False)


def _evict_mpi_broadcast(key: str) -> None:
    """Remove an MPI-broadcast entry from the local cache."""
    with _MPI_BCAST_CACHE_LOCK:
        _MPI_BCAST_CACHE.pop(key, None)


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
    * ``"dask_actor"``: Direct per-actor broadcast table entry for
      ``DaskWorkerPool(use_actors=True)``.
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
        """Stage ``value`` into a driver-owned temporary pickle file.

        On Linux, prefers RAM-backed ``/dev/shm`` when writable with sufficient
        headroom, falling back automatically to the default temp directory.
        """
        token = f"file:{uuid.uuid4().hex}"
        shm_dir = _preferred_temp_dir(128 * 1024 * 1024)
        for target_dir in ((shm_dir, None) if shm_dir is not None else (None,)):
            fd, path = tempfile.mkstemp(
                prefix="arrayff_bcast_", suffix=".pkl", dir=target_dir
            )
            try:
                with os.fdopen(fd, "wb") as fh:
                    pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
                return cls(
                    kind="file",
                    key=token,
                    payload=path,
                    resource=path,
                    cleanup=_unlink_if_owner,
                    cleanup_args=(path, os.getpid()),
                    _owner=True,
                )
            except OSError:
                _unlink_quiet(path)
                if target_dir is None:
                    raise
            except Exception:
                _unlink_quiet(path)
                raise
        raise RuntimeError("Failed to create broadcast temp file.")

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
    def from_shm_dict(cls, arrays: Mapping[str, Any]) -> BroadcastHandle[Any]:
        """Stage a dict of non-object NumPy arrays into POSIX shared memory."""
        from arrayff.parallel.shm import SharedArrayBundle

        bundle = SharedArrayBundle(arrays)
        ref = bundle.ref
        return cls(
            kind="shm_dict",
            key=f"shm_dict:{ref.shm_name}",
            payload=ref,
            resource=bundle,
            cleanup=_close_bundle_quiet,
            cleanup_args=(bundle,),
            _owner=True,
        )

    @classmethod
    def from_mpi_bcast(
        cls,
        value: T,
        *,
        key: str | None = None,
        on_release: Callable[[str], Any] | None = None,
    ) -> BroadcastHandle[T]:
        """Wrap an object broadcast across MPI worker ranks."""
        tok = key or f"mpi_bcast:{uuid.uuid4().hex}"
        _register_mpi_broadcast(tok, value)
        cleanup_fn = (
            on_release if on_release is not None else _evict_mpi_broadcast
        )
        return cls(
            kind="mpi_bcast",
            key=tok,
            payload=None,
            resource=value,
            cleanup=cleanup_fn,
            cleanup_args=(tok,),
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

    @classmethod
    def from_dask_actor(
        cls,
        value: T,
        *,
        key: str | None = None,
        on_release: Callable[[str], Any] | None = None,
    ) -> BroadcastHandle[T]:
        """Wrap an object staged directly into ``DaskWorkerPool`` actors."""
        tok = key or f"dask_actor:{uuid.uuid4().hex}"
        return cls(
            kind="dask_actor",
            key=tok,
            payload=None,
            resource=value,
            cleanup=on_release,
            cleanup_args=(tok,) if on_release is not None else (),
            _owner=True,
        )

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

    @property
    def released(self) -> bool:
        """Whether :meth:`release` has been called on this handle."""
        return self._released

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
        if kind == "shm_dict":
            from arrayff.parallel.shm import resolve_shared_arrays

            arrays, _ = resolve_shared_arrays(
                self._payload, cache=True, readonly=True, copy=False
            )
            return cast(T, arrays)
        if kind == "mpi_bcast":
            if self._owner and self._resource is not None:
                return cast(T, self._resource)
            with _MPI_BCAST_CACHE_LOCK:
                if self._key in _MPI_BCAST_CACHE:
                    _MPI_BCAST_CACHE.move_to_end(self._key)
                    return cast(T, _MPI_BCAST_CACHE[self._key])
            raise KeyError(
                f"MPI broadcast handle {self._key!r} not found in worker cache."
            )
        if kind == "ray":
            if self._payload is None:
                raise RuntimeError("BroadcastHandle has already been released.")
            from arrayff.parallel.registry import require_ray

            return cast(T, require_ray().get(self._payload))
        if kind == "dask":
            if self._payload is None:
                raise RuntimeError("BroadcastHandle has already been released.")
            return cast(T, self._payload.result())
        if kind == "dask_actor":
            if self._owner and self._resource is not None:
                return cast(T, self._resource)
            raise KeyError(
                f"Dask actor broadcast handle {self._key!r} is only valid "
                "on its owning driver or inside its DaskWorkerPool actors."
            )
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


# (slot_name, key, is_latest, max_size[, is_write, seq])
_CacheUpdate = (
    tuple[str, Any, bool, int]
    | tuple[str, Any, bool, int, bool, int]
)


def _unpack_cache_update(
    update: _CacheUpdate,
) -> tuple[str, Any, bool, int, bool, int]:
    if len(update) == 4:
        slot, key, is_latest, max_size = update
        return slot, key, is_latest, max_size, True, 0
    return update


class _DriverSlotMirror:
    """Driver-side mirror of one worker slot's cached objects.

    Mutations are deferred until :meth:`commit_updates` is invoked after a
    remote call succeeds. In-flight mutating writes are tracked per cache slot
    so pipelined calls (``max_inflight_per_worker >= 2``) never emit a stale
    ``CACHE_SENTINEL`` while a key replacement or LRU eviction is pending, and
    :meth:`discard_updates` invalidates touched slots after task exceptions so
    the mirror never diverges from the worker cache.
    """

    __slots__ = (
        "_last_committed_seq",
        "_pending_writes",
        "_write_seq",
        "latest",
        "lru",
    )

    def __init__(self) -> None:
        self.latest: dict[str, Any] = {}
        self.lru: dict[str, OrderedDict[Any, None]] = {}
        self._pending_writes: dict[str, int] = {}
        self._write_seq: dict[str, int] = {}
        self._last_committed_seq: dict[str, int] = {}

    def reset(self) -> None:
        self.latest.clear()
        self.lru.clear()
        self._pending_writes.clear()
        self._write_seq.clear()
        self._last_committed_seq.clear()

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
        *,
        precomputed_keys: dict[int | str, Any] | None = None,
    ) -> tuple[
        tuple[Any, ...],
        dict[str, Any],
        dict[int | str, Any],
        list[_CacheUpdate],
    ]:
        """Replace cached arguments with ``CACHE_SENTINEL`` without mutating."""
        if spec is None:
            return args, dict(kwargs), {}, []
        eff = (
            precomputed_keys
            if precomputed_keys is not None
            else self.derive_effective_keys(args, kwargs, spec, cache_keys)
        )
        if not eff:
            return args, dict(kwargs), {}, []
        out_args = list(args)
        out_kwargs = dict(kwargs)
        updates: list[_CacheUpdate] = []
        local_writes: set[str] = set()
        local_seq: dict[str, int] = {}

        def _next_seq(slot_name: str) -> int:
            s = local_seq.get(slot_name, self._write_seq.get(slot_name, 0)) + 1
            local_seq[slot_name] = s
            return s

        for idx, slot in spec.latest_slots.items():
            if idx >= len(out_args) or idx not in eff:
                continue
            key = eff[idx]
            if (
                self.latest.get(slot, _MISSING) == key
                and self._pending_writes.get(slot, 0) == 0
                and slot not in local_writes
            ):
                out_args[idx] = CACHE_SENTINEL
            else:
                local_writes.add(slot)
                updates.append((slot, key, True, 1, True, _next_seq(slot)))
        for idx, (slot, max_size) in spec.lru_slots.items():
            if idx >= len(out_args) or idx not in eff:
                continue
            key = eff[idx]
            lru = self.lru.get(slot)
            if (
                lru is not None
                and key in lru
                and self._pending_writes.get(slot, 0) == 0
                and slot not in local_writes
            ):
                out_args[idx] = CACHE_SENTINEL
                updates.append(
                    (slot, key, False, max_size, False, _next_seq(slot))
                )
            else:
                local_writes.add(slot)
                updates.append(
                    (slot, key, False, max_size, True, _next_seq(slot))
                )
        for kw, slot in spec.kw_latest_slots.items():
            if kw not in out_kwargs or kw not in eff:
                continue
            key = eff[kw]
            if (
                self.latest.get(slot, _MISSING) == key
                and self._pending_writes.get(slot, 0) == 0
                and slot not in local_writes
            ):
                out_kwargs[kw] = CACHE_SENTINEL
            else:
                local_writes.add(slot)
                updates.append((slot, key, True, 1, True, _next_seq(slot)))
        for kw, (slot, max_size) in spec.kw_lru_slots.items():
            if kw not in out_kwargs or kw not in eff:
                continue
            key = eff[kw]
            lru = self.lru.get(slot)
            if (
                lru is not None
                and key in lru
                and self._pending_writes.get(slot, 0) == 0
                and slot not in local_writes
            ):
                out_kwargs[kw] = CACHE_SENTINEL
                updates.append(
                    (slot, key, False, max_size, False, _next_seq(slot))
                )
            else:
                local_writes.add(slot)
                updates.append(
                    (slot, key, False, max_size, True, _next_seq(slot))
                )
        return tuple(out_args), out_kwargs, eff, updates

    def begin_updates(self, updates: Sequence[_CacheUpdate]) -> None:
        """Record in-flight mutating writes and LRU sequence numbers."""
        for upd in updates:
            slot, _, _, _, is_write, seq = _unpack_cache_update(upd)
            if seq > self._write_seq.get(slot, 0):
                self._write_seq[slot] = seq
            if is_write:
                self._pending_writes[slot] = (
                    self._pending_writes.get(slot, 0) + 1
                )

    def commit_updates(
        self, updates: Sequence[_CacheUpdate]
    ) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
        """Apply deferred updates; return ``(committed, evicted)`` keys."""
        committed: list[tuple[str, Any]] = []
        evicted: list[tuple[str, Any]] = []
        for upd in updates:
            slot, key, is_latest, max_size, is_write, seq = (
                _unpack_cache_update(upd)
            )
            if is_write:
                rem = max(0, self._pending_writes.get(slot, 0) - 1)
                if rem == 0:
                    self._pending_writes.pop(slot, None)
                else:
                    self._pending_writes[slot] = rem
            if is_latest:
                prev_seq = self._last_committed_seq.get(slot, 0)
                if is_write and seq > 0 and seq < prev_seq:
                    # Out-of-order completion of an older write: invalidate
                    # mirror slot conservatively so stale sentinels cannot fire.
                    prev = self.latest.pop(slot, _MISSING)
                    if prev is not _MISSING:
                        evicted.append((slot, prev))
                    continue
                if is_write and seq > prev_seq:
                    self._last_committed_seq[slot] = seq
                prev = self.latest.get(slot, _MISSING)
                if prev is not _MISSING and prev != key:
                    evicted.append((slot, prev))
                self.latest[slot] = key
                committed.append((slot, key))
            else:
                prev_seq = self._last_committed_seq.get(slot, 0)
                if seq > 0:
                    if seq != prev_seq + 1:
                        # Out-of-order LRU read/write completion (or a skipped
                        # sequence from an earlier failure): invalidate mirror
                        # LRU conservatively so eviction order never diverges.
                        if seq > prev_seq:
                            self._last_committed_seq[slot] = seq
                        old_lru = self.lru.pop(slot, None)
                        if old_lru is not None:
                            for old_k in old_lru:
                                evicted.append((slot, old_k))
                        continue
                    self._last_committed_seq[slot] = seq
                lru = self.lru.setdefault(slot, OrderedDict())
                if not is_write and key not in lru:
                    continue
                lru[key] = None
                lru.move_to_end(key)
                committed.append((slot, key))
                cap = max(1, int(max_size))
                while len(lru) > cap:
                    ev_key, _ = lru.popitem(last=False)
                    evicted.append((slot, ev_key))
        return committed, evicted

    def discard_updates(
        self, updates: Sequence[_CacheUpdate]
    ) -> list[tuple[str, Any]]:
        """Release failed/aborted updates and invalidate mutated slots."""
        evicted: list[tuple[str, Any]] = []
        for upd in updates:
            slot, _, is_latest, _, is_write, seq = _unpack_cache_update(upd)
            if not is_write and is_latest:
                continue
            if is_write:
                rem = max(0, self._pending_writes.get(slot, 0) - 1)
                if rem == 0:
                    self._pending_writes.pop(slot, None)
                else:
                    self._pending_writes[slot] = rem
            if seq > self._last_committed_seq.get(slot, 0):
                self._last_committed_seq[slot] = seq
            if is_latest:
                prev = self.latest.pop(slot, _MISSING)
                if prev is not _MISSING:
                    evicted.append((slot, prev))
            else:
                # Worker LRU move_to_end() runs before the method body, so even
                # a failed LRU read hit mutates worker eviction order.
                old_lru = self.lru.pop(slot, None)
                if old_lru is not None:
                    for old_k in old_lru:
                        evicted.append((slot, old_k))
        return evicted


def _affinity_slot_name(
    spec: MethodCacheSpec,
    eff_keys: Mapping[int | str, Any],
) -> tuple[str, Any] | None:
    """Return ``(cache_slot_name, key_value)`` for affinity routing, if any."""
    if spec.affinity_arg is not None and spec.affinity_arg in eff_keys:
        idx = spec.affinity_arg
        if idx in spec.latest_slots:
            return spec.latest_slots[idx], eff_keys[idx]
        if idx in spec.lru_slots:
            return spec.lru_slots[idx][0], eff_keys[idx]
    if spec.affinity_kw is not None and spec.affinity_kw in eff_keys:
        kw = spec.affinity_kw
        if kw in spec.kw_latest_slots:
            return spec.kw_latest_slots[kw], eff_keys[kw]
        if kw in spec.kw_lru_slots:
            return spec.kw_lru_slots[kw][0], eff_keys[kw]
    return None


class _SlotScheduler:
    """O(1) load-balanced & cache-affinity slot scheduler for worker pools.

    Maintains load buckets (``load -> set[slot]``), a running ``total_inflight``
    counter for O(1) ``has_idle``, per-slot :class:`_DriverSlotMirror` caches,
    and an inverted affinity index ``(slot_name, cache_key) -> set[slot]``.
    """

    __slots__ = (
        "_affinity",
        "_buckets",
        "_capacity",
        "_max_per_worker",
        "_min_load",
        "_size",
        "inflight",
        "mirrors",
        "total_inflight",
    )

    def __init__(self, size: int, max_per_worker: int = 1) -> None:
        self._size = max(1, int(size))
        self._max_per_worker = max(1, int(max_per_worker))
        self._capacity = self._size * self._max_per_worker
        self.inflight: list[int] = [0] * self._size
        self.total_inflight: int = 0
        self.mirrors: list[_DriverSlotMirror] = [
            _DriverSlotMirror() for _ in range(self._size)
        ]
        self._buckets: dict[int, set[int]] = {0: set(range(self._size))}
        self._min_load: int = 0
        # (cache_slot_name, key) -> set[worker_slot]
        self._affinity: dict[tuple[str, Any], set[int]] = {}

    @property
    def has_idle(self) -> bool:
        return self.total_inflight < self._capacity

    @property
    def remaining_capacity(self) -> int:
        return max(0, self._capacity - self.total_inflight)

    def _find_min_bucket(self) -> set[int]:
        ml = self._min_load
        bucket = self._buckets.get(ml)
        if bucket:
            return bucket
        # Advance to the next populated bucket.
        non_empty = [k for k, v in self._buckets.items() if v]
        ml = min(non_empty) if non_empty else 0
        self._min_load = ml
        return self._buckets.setdefault(ml, set())

    def pick_slot(
        self,
        spec: MethodCacheSpec | None = None,
        eff_keys: Mapping[int | str, Any] | None = None,
    ) -> int:
        min_bucket = self._find_min_bucket()
        if spec is not None and eff_keys:
            aff = _affinity_slot_name(spec, eff_keys)
            if aff is not None:
                try:
                    holders = self._affinity.get(aff)
                except TypeError:
                    holders = None
                if holders:
                    if len(holders) <= len(min_bucket):
                        for s in holders:
                            if s in min_bucket:
                                return s
                    else:
                        for s in min_bucket:
                            if s in holders:
                                return s
        return next(iter(min_bucket))

    def acquire(
        self, slot: int, updates: Sequence[_CacheUpdate] = ()
    ) -> None:
        old = self.inflight[slot]
        new = old + 1
        self.inflight[slot] = new
        self.total_inflight += 1
        old_b = self._buckets.get(old)
        if old_b is not None:
            old_b.discard(slot)
            if not old_b and old == self._min_load:
                self._min_load = new
        self._buckets.setdefault(new, set()).add(slot)
        if updates:
            self.mirrors[slot].begin_updates(updates)

    def release(self, slot: int) -> None:
        old = self.inflight[slot]
        if old <= 0:
            return
        new = old - 1
        self.inflight[slot] = new
        self.total_inflight = max(0, self.total_inflight - 1)
        old_b = self._buckets.get(old)
        if old_b is not None:
            old_b.discard(slot)
        self._buckets.setdefault(new, set()).add(slot)
        if new < self._min_load:
            self._min_load = new

    def _evict_affinity(
        self, slot: int, evicted: Sequence[tuple[str, Any]]
    ) -> None:
        for ev_slot_name, ev_key in evicted:
            try:
                holders = self._affinity.get((ev_slot_name, ev_key))
            except TypeError:
                holders = None
            if holders is not None:
                holders.discard(slot)
                if not holders:
                    self._affinity.pop((ev_slot_name, ev_key), None)

    def commit_updates(
        self, slot: int, updates: Sequence[_CacheUpdate]
    ) -> None:
        if not updates:
            return
        committed, evicted = self.mirrors[slot].commit_updates(updates)
        self._evict_affinity(slot, evicted)
        for slot_name, key in committed:
            try:
                self._affinity.setdefault((slot_name, key), set()).add(slot)
            except TypeError:
                pass

    def discard_updates(
        self, slot: int, updates: Sequence[_CacheUpdate]
    ) -> None:
        if not updates:
            return
        evicted = self.mirrors[slot].discard_updates(updates)
        self._evict_affinity(slot, evicted)

    def reset_slot(self, slot: int) -> None:
        mirror = self.mirrors[slot]
        for slot_name, key in mirror.latest.items():
            try:
                holders = self._affinity.get((slot_name, key))
            except TypeError:
                holders = None
            if holders is not None:
                holders.discard(slot)
                if not holders:
                    self._affinity.pop((slot_name, key), None)
        for slot_name, lru in mirror.lru.items():
            for key in lru:
                try:
                    holders = self._affinity.get((slot_name, key))
                except TypeError:
                    holders = None
                if holders is not None:
                    holders.discard(slot)
                    if not holders:
                        self._affinity.pop((slot_name, key), None)
        mirror.reset()
        old = self.inflight[slot]
        if old > 0:
            self.total_inflight = max(0, self.total_inflight - old)
            old_b = self._buckets.get(old)
            if old_b is not None:
                old_b.discard(slot)
            self.inflight[slot] = 0
            self._buckets.setdefault(0, set()).add(slot)
            self._min_load = 0

    def reset_all(self) -> None:
        self._affinity.clear()
        for m in self.mirrors:
            m.reset()
        self.inflight = [0] * self._size
        self.total_inflight = 0
        self._buckets = {0: set(range(self._size))}
        self._min_load = 0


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
