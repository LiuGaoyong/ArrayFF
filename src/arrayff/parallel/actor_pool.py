"""Persistent Ray actor pool with cache-affinity scheduling and respawn."""

from __future__ import annotations

import dataclasses as dc
from collections import OrderedDict
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

from arrayff.parallel.runtime import ray_wait_ready, require_ray

__all__ = [
    "CACHE_SENTINEL",
    "ActorPoolProtocol",
    "MethodCacheSpec",
    "RayActorPool",
    "StatelessRayPool",
    "WorkerCacheMixin",
]

_MISSING = object()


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
    """Declarative cache and affinity specification for one actor method.

    Attributes:
        latest_slots: Mapping ``arg_index -> slot_name`` where only the latest
            value per worker is cached (e.g. evolving lookup table).
        lru_slots: Mapping ``arg_index -> (slot_name, max_entries)`` where each
            worker maintains a bounded LRU cache keyed by object key.
        affinity_arg: Optional ``arg_index`` used to prefer an idle worker that
            already holds that argument in its cache.
    """

    latest_slots: Mapping[int, str] = dc.field(default_factory=dict)
    lru_slots: Mapping[int, tuple[str, int]] = dc.field(default_factory=dict)
    affinity_arg: int | None = None

    def __post_init__(self) -> None:
        overlap = set(self.latest_slots).intersection(self.lru_slots)
        if overlap:
            raise ValueError(
                f"Argument indices cannot appear in both latest_slots and "
                f"lru_slots: {sorted(overlap)}"
            )


class WorkerCacheMixin:
    """Actor-side mixin maintaining latest-slot and bounded LRU caches."""

    def _init_worker_cache(self) -> None:
        self._cache_latest: dict[str, tuple[Any, Any]] = {}
        self._cache_lru: dict[str, OrderedDict[Any, Any]] = {}

    def _ensure_cache(self) -> None:
        if not hasattr(self, "_cache_latest"):
            self._init_worker_cache()

    def _resolve_cached_args(
        self,
        args: tuple[Any, ...],
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int, Any] | None = None,
    ) -> tuple[Any, ...]:
        """Resolve ``CACHE_SENTINEL`` placeholders from local worker caches."""
        if spec is None or not cache_keys:
            return args
        self._ensure_cache()
        resolved = list(args)
        for idx, slot in spec.latest_slots.items():
            if idx >= len(resolved) or idx not in cache_keys:
                continue
            key = cache_keys[idx]
            val = resolved[idx]
            if isinstance(val, _CacheSentinelType):
                cached = self._cache_latest.get(slot)
                if cached is None or cached[0] != key:
                    raise KeyError(
                        f"Worker latest cache miss for slot={slot!r}, "
                        f"key={key!r}"
                    )
                resolved[idx] = cached[1]
            else:
                self._cache_latest[slot] = (key, val)
        for idx, (slot, max_size) in spec.lru_slots.items():
            if idx >= len(resolved) or idx not in cache_keys:
                continue
            key = cache_keys[idx]
            val = resolved[idx]
            lru = self._cache_lru.setdefault(slot, OrderedDict())
            if isinstance(val, _CacheSentinelType):
                if key not in lru:
                    raise KeyError(
                        f"Worker LRU cache miss for slot={slot!r}, key={key!r}"
                    )
                lru.move_to_end(key)
                resolved[idx] = lru[key]
            else:
                lru[key] = val
                lru.move_to_end(key)
                while len(lru) > max(1, int(max_size)):
                    lru.popitem(last=False)
        return tuple(resolved)


@runtime_checkable
class ActorPoolProtocol(Protocol):
    """Common dispatch protocol shared by stateful and stateless Ray pools."""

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
        cache_keys: Mapping[int, Any] | None = None,
        **kwargs: Any,
    ) -> Any: ...

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any]]: ...

    def drain(self) -> list[tuple[Any, Any]]: ...

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any: ...

    def close(self) -> None: ...


class _DriverSlotMirror:
    """Driver-side mirror of a single worker actor's cache state."""

    __slots__ = ("latest", "lru")

    def __init__(self) -> None:
        self.latest: dict[str, Any] = {}
        self.lru: dict[str, OrderedDict[Any, None]] = {}

    def reset(self) -> None:
        self.latest.clear()
        self.lru.clear()

    def has_key(self, spec: MethodCacheSpec, idx: int, key: Any) -> bool:
        if idx in spec.latest_slots:
            return self.latest.get(spec.latest_slots[idx], _MISSING) == key
        if idx in spec.lru_slots:
            slot, _ = spec.lru_slots[idx]
            lru = self.lru.get(slot)
            return lru is not None and key in lru
        return False

    def prepare_args(
        self,
        args: tuple[Any, ...],
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int, Any] | None,
    ) -> tuple[Any, ...]:
        if spec is None or not cache_keys:
            return args
        out = list(args)
        for idx, slot in spec.latest_slots.items():
            if idx >= len(out) or idx not in cache_keys:
                continue
            key = cache_keys[idx]
            if self.latest.get(slot, _MISSING) == key:
                out[idx] = CACHE_SENTINEL
            else:
                self.latest[slot] = key
        for idx, (slot, max_size) in spec.lru_slots.items():
            if idx >= len(out) or idx not in cache_keys:
                continue
            key = cache_keys[idx]
            lru = self.lru.setdefault(slot, OrderedDict())
            if key in lru:
                lru.move_to_end(key)
                out[idx] = CACHE_SENTINEL
            else:
                lru[key] = None
                lru.move_to_end(key)
                while len(lru) > max(1, int(max_size)):
                    lru.popitem(last=False)
        return tuple(out)


class RayActorPool:
    """Fixed-size persistent Ray actor pool with cache affinity & respawn."""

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
        self._inflight_per_actor: list[int] = [0] * n
        self._generations: list[int] = [0] * n
        self._mirrors: list[_DriverSlotMirror] = [
            _DriverSlotMirror() for _ in range(n)
        ]
        self._pending: dict[Any, tuple[int, int]] = {}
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
        return any(c < self._max_per_actor for c in self._inflight_per_actor)

    @property
    def actors(self) -> list[Any]:
        return list(self._actors)

    def _pick_slot(
        self,
        spec: MethodCacheSpec | None,
        cache_keys: Mapping[int, Any] | None,
    ) -> int:
        candidates = [
            i
            for i, c in enumerate(self._inflight_per_actor)
            if c < self._max_per_actor
        ]
        if not candidates:
            candidates = list(range(self._size))
        min_load = min(self._inflight_per_actor[i] for i in candidates)
        best = [
            i for i in candidates if self._inflight_per_actor[i] == min_load
        ]
        if (
            spec is not None
            and spec.affinity_arg is not None
            and cache_keys
            and spec.affinity_arg in cache_keys
        ):
            key = cache_keys[spec.affinity_arg]
            for i in best:
                if self._mirrors[i].has_key(spec, spec.affinity_arg, key):
                    return i
        return best[0]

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
        self._mirrors[slot].reset()
        self._inflight_per_actor[slot] = 0

    def submit(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise RuntimeError("RayActorPool is closed.")
        spec = self._cache_specs.get(method)
        slot = self._pick_slot(spec, cache_keys)
        call_args = self._mirrors[slot].prepare_args(args, spec, cache_keys)
        call_kwargs = dict(kwargs)
        if spec is not None and cache_keys is not None:
            call_kwargs.setdefault("_cache_keys", dict(cache_keys))
        ref = getattr(self._actors[slot], method).remote(
            *call_args, **call_kwargs
        )
        self._inflight_per_actor[slot] += 1
        self._pending[ref] = (slot, self._generations[slot])
        return ref

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any]]:
        """Wait for up to ``max_returns`` tasks; errors give ``(ref, exc)``."""
        if not self._pending:
            return []
        ray = require_ray()
        from ray.exceptions import RayActorError  # type: ignore[import]

        done, _ = ray_wait_ready(
            list(self._pending.keys()),
            max_returns=max_returns,
            timeout=timeout,
            fetch_local=False,
        )
        if not done:
            return []
        entries = [self._pending.pop(ref) for ref in done]
        for slot, gen in entries:
            if gen == self._generations[slot]:
                self._inflight_per_actor[slot] = max(
                    0, self._inflight_per_actor[slot] - 1
                )
        try:
            values = ray.get(done)
            return list(zip(done, values, strict=True))
        except Exception:
            out: list[tuple[Any, Any]] = []
            for ref, (slot, gen) in zip(done, entries, strict=True):
                try:
                    out.append((ref, ray.get(ref)))
                except RayActorError as exc:
                    self._respawn(slot, expected_gen=gen)
                    out.append((ref, exc))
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
        from ray.exceptions import RayActorError  # type: ignore[import]

        ref = self.submit(method, *args, **kwargs)
        slot, gen = self._pending.pop(ref)
        try:
            return ray.get(ref)
        except RayActorError:
            self._respawn(slot, expected_gen=gen)
            raise
        finally:
            if gen == self._generations[slot]:
                self._inflight_per_actor[slot] = max(
                    0, self._inflight_per_actor[slot] - 1
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ray = require_ray()
        self._pending.clear()
        for actor in self._actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        self._actors.clear()
        self._inflight_per_actor = [0] * self._size
        for m in self._mirrors:
            m.reset()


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

    def submit(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int, Any] | None = None,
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
        """Wait for up to ``max_returns`` tasks; errors give ``(ref, exc)``."""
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
