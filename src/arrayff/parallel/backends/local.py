"""Local backends: serial, thread, multiprocessing & LocalWorkerPool."""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
import pickle
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self

from arrayff.parallel.protocol import (
    BroadcastHandle,
    ExecutorCapabilities,
    MethodCacheSpec,
    ParallelExecutor,
    WorkerCacheMixin,
    _CacheUpdate,
    _DriverSlotMirror,
    _validate_return_when,
    resolve_broadcast,
)
from arrayff.parallel.registry import mark_worker_process
from arrayff.parallel.threads import (
    _acquire_process_thread_limit,
    _release_process_thread_limit,
    limit_threads,
)

__all__ = [
    "LocalWorkerPool",
    "ProcessExecutor",
    "SerialExecutor",
    "SerialWorkerPool",
    "ThreadExecutor",
    "_SerialFuture",
    "get_worker_state",
]

_MAX_AUTO_CHUNKSIZE = 64
_WORKER_SHARED_STATE: Any = None
_WORKER_FN: Callable[..., Any] | None = None

_SERIAL_CAPS = ExecutorCapabilities(
    is_distributed=False,
    supports_cancel=True,
    supports_gpu=False,
    supports_stateful_pool=True,
    supports_affinity=True,
    supports_respawn=False,
    supports_shared_memory=True,
    supports_dynamic_scatter=True,
    requires_spmd=False,
)

_THREAD_CAPS = ExecutorCapabilities(
    is_distributed=False,
    supports_cancel=True,
    supports_gpu=False,
    supports_stateful_pool=False,
    supports_affinity=False,
    supports_respawn=False,
    supports_shared_memory=True,
    supports_dynamic_scatter=True,
    requires_spmd=False,
)

_PROCESS_CAPS = ExecutorCapabilities(
    is_distributed=False,
    supports_cancel=True,
    supports_gpu=False,
    supports_stateful_pool=True,
    supports_affinity=True,
    supports_respawn=True,
    supports_shared_memory=True,
    supports_dynamic_scatter=True,
    requires_spmd=False,
)


def _resolve_nworkers(nworkers: int | None) -> int:
    if nworkers is None or int(nworkers) <= 0:
        return max(1, os.cpu_count() or 1)
    return int(nworkers)


def _auto_chunksize(n_items: int, n_workers: int, chunksize: int | None) -> int:
    if chunksize is not None:
        return max(1, int(chunksize))
    return min(_MAX_AUTO_CHUNKSIZE, max(1, n_items // max(1, n_workers * 4)))


def get_worker_state() -> Any:
    """Return the read-only ``shared_state`` broadcast to this worker."""
    return _WORKER_SHARED_STATE


def _default_mp_context_name() -> str:
    """Prefer ``forkserver`` on Linux (fast & thread-safe), ``spawn`` else."""
    if sys.platform.startswith("linux"):
        return "forkserver"
    return "spawn"


def _is_non_object_ndarray(value: Any) -> bool:
    np_mod = sys.modules.get("numpy")
    if np_mod is None:
        return False
    ndarray = getattr(np_mod, "ndarray", None)
    if ndarray is None or not isinstance(value, ndarray):
        return False
    return not bool(value.dtype.hasobject)


def _scatter_local_process(value: Any) -> BroadcastHandle[Any]:
    if isinstance(value, BroadcastHandle):
        return value
    if _is_non_object_ndarray(value):
        return BroadcastHandle.from_shm_array(value)
    return BroadcastHandle.from_file(value)


def _has_broadcast_handle(
    args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> bool:
    return any(isinstance(a, BroadcastHandle) for a in args) or any(
        isinstance(v, BroadcastHandle) for v in kwargs.values()
    )


def _invoke_resolving_broadcasts(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    r_args = tuple(resolve_broadcast(a) for a in args)
    r_kw = {k: resolve_broadcast(v) for k, v in kwargs.items()}
    return fn(*r_args, **r_kw)


def _process_worker_init(
    worker_threads: int,
    shared_state: Any,
    state_factory: Callable[[Any], Any] | None,
    user_init: Callable[..., Any] | None,
    user_initargs: tuple[Any, ...],
    worker_fn: Callable[..., Any] | None = None,
) -> None:
    global _WORKER_SHARED_STATE, _WORKER_FN
    mark_worker_process(True)
    limit_threads(worker_threads, overwrite=True)
    if shared_state is not None and state_factory is not None:
        _WORKER_SHARED_STATE = state_factory(shared_state)
    else:
        _WORKER_SHARED_STATE = shared_state
    _WORKER_FN = worker_fn
    if user_init is not None:
        user_init(*user_initargs)


def _invoke_with_shared_state(fn: Callable[..., Any], item: Any) -> Any:
    return fn(item, _WORKER_SHARED_STATE)


def _invoke_bound_shared(item: Any) -> Any:
    assert _WORKER_FN is not None
    return _WORKER_FN(item, _WORKER_SHARED_STATE)


def _invoke_shared_chunk(fn: Callable[..., Any], chunk: list[Any]) -> list[Any]:
    state = _WORKER_SHARED_STATE
    return [fn(item, state) for item in chunk]


class _SerialFuture:
    """Lazy future executed on demand; supports pre-execution cancel."""

    __slots__ = (
        "_args",
        "_cancelled",
        "_done",
        "_exc",
        "_fn",
        "_kwargs",
        "_value",
    )

    def __init__(
        self,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._done = False
        self._cancelled = False
        self._value: Any = None
        self._exc: BaseException | None = None

    def _run(self) -> None:
        if self._done or self._cancelled:
            return
        try:
            if _has_broadcast_handle(self._args, self._kwargs):
                self._value = _invoke_resolving_broadcasts(
                    self._fn, self._args, self._kwargs
                )
            else:
                self._value = self._fn(*self._args, **self._kwargs)
        except BaseException as exc:
            self._exc = exc
        finally:
            self._done = True

    def cancel(self) -> bool:
        if self._done:
            return False
        self._cancelled = True
        return True

    def cancelled(self) -> bool:
        return self._cancelled

    def done(self) -> bool:
        return self._done or self._cancelled

    def result(self, timeout: float | None = None) -> Any:
        del timeout
        if self._cancelled:
            raise cf.CancelledError()
        self._run()
        if self._exc is not None:
            raise self._exc
        return self._value


class SerialExecutor(ParallelExecutor):
    """Zero-overhead in-process executor with lazy futures and early stop."""

    @property
    def nworkers(self) -> int:
        return 1

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _SERIAL_CAPS

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> _SerialFuture:
        return _SerialFuture(fn, args, kwargs)

    def get(self, future: Any) -> Any:
        return future.result()

    def cancel(self, future: Any) -> bool:
        return bool(future.cancel())

    def wait(
        self,
        futures: Sequence[Any],
        *,
        return_when: str = "FIRST_COMPLETED",
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        del timeout
        _validate_return_when(return_when)
        futs = list(futures)
        if not futs:
            return [], []
        if return_when == "ALL_COMPLETED":
            for f in futs:
                f._run()
            return futs, []
        already = [f for f in futs if f.done()]
        if already:
            pending = [f for f in futs if not f.done()]
            return already, pending
        first = futs[0]
        first._run()
        return [first], futs[1:]

    def wait_batch(
        self,
        futures: Sequence[Any],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        del timeout
        limit = max(1, int(max_returns))
        done, pending = self.wait(futures, return_when="FIRST_COMPLETED")
        if len(done) > limit:
            pending = done[limit:] + pending
            done = done[:limit]
        return done, pending

    def map(
        self,
        fn: Callable[..., Any],
        *iterables: Iterable[Any],
        chunksize: int | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        del chunksize, timeout
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        if len(iterables) == 1:
            return [fn(item) for item in iterables[0]]
        return [fn(*row) for row in zip(*iterables, strict=False)]

    def shutdown(self, wait: bool = True) -> None:
        del wait


class ThreadExecutor(ParallelExecutor):
    """Thread-pool executor suited to GIL-releasing C/C++/I/O workloads.

    Applies ``thread_limit`` once across the executor's lifetime via a
    reference-counted process guard rather than per-task ``threadpoolctl``
    scanning. Pass ``thread_limit=None`` for pure I/O pools that should not
    alter BLAS/OpenMP threadpools.
    """

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        thread_limit: int | None = 1,
    ) -> None:
        self._nworkers = _resolve_nworkers(nworkers)
        self._thread_limit = (
            None if thread_limit is None else max(1, int(thread_limit))
        )
        self._limit_held = False
        if self._thread_limit is not None:
            _acquire_process_thread_limit(self._thread_limit)
            self._limit_held = True
        try:
            self._pool = cf.ThreadPoolExecutor(max_workers=self._nworkers)
        except Exception:
            self._release_limit()
            raise

    def _release_limit(self) -> None:
        if self._limit_held and self._thread_limit is not None:
            self._limit_held = False
            _release_process_thread_limit(self._thread_limit)

    @property
    def nworkers(self) -> int:
        return self._nworkers

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _THREAD_CAPS

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
        if _has_broadcast_handle(args, kwargs):
            return self._pool.submit(
                _invoke_resolving_broadcasts, fn, args, kwargs
            )
        return self._pool.submit(fn, *args, **kwargs)

    def get(self, future: Any) -> Any:
        return future.result()

    def cancel(self, future: Any) -> bool:
        return bool(future.cancel())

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
        when = (
            cf.ALL_COMPLETED
            if return_when == "ALL_COMPLETED"
            else cf.FIRST_COMPLETED
        )
        done, not_done = cf.wait(futs, timeout=timeout, return_when=when)
        done_list = [f for f in futs if f in done]
        pending_list = [f for f in futs if f in not_done]
        return done_list, pending_list

    def map(
        self,
        fn: Callable[..., Any],
        *iterables: Iterable[Any],
        chunksize: int | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        del chunksize
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        seqs = [list(it) for it in iterables]
        if not seqs[0]:
            return []
        return list(self._pool.map(fn, *seqs, timeout=timeout))

    def shutdown(self, wait: bool = True) -> None:
        try:
            self._pool.shutdown(wait=wait)
        finally:
            self._release_limit()

    def __del__(self) -> None:
        try:
            self._release_limit()
        except Exception:
            pass


class ProcessExecutor(ParallelExecutor):
    """Multiprocessing executor with safe start method and worker pinning."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        worker_threads: int = 1,
        shared_state: Any = None,
        state_factory: Callable[[Any], Any] | None = None,
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
        mp_context: str | None = None,
        _worker_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._nworkers = _resolve_nworkers(nworkers)
        self._worker_threads = max(1, int(worker_threads))
        self._bound_fn = _worker_fn
        ctx_name = mp_context or _default_mp_context_name()
        ctx = mp.get_context(ctx_name)
        self._pool = cf.ProcessPoolExecutor(
            max_workers=self._nworkers,
            mp_context=ctx,
            initializer=_process_worker_init,
            initargs=(
                self._worker_threads,
                shared_state,
                state_factory,
                initializer,
                tuple(initargs),
                _worker_fn,
            ),
        )

    @property
    def nworkers(self) -> int:
        return self._nworkers

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _PROCESS_CAPS

    def scatter(
        self,
        value: Any,
        *,
        broadcast: bool = True,
    ) -> BroadcastHandle[Any]:
        del broadcast
        return _scatter_local_process(value)

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
        if _has_broadcast_handle(args, kwargs):
            return self._pool.submit(
                _invoke_resolving_broadcasts, fn, args, kwargs
            )
        return self._pool.submit(fn, *args, **kwargs)

    def get(self, future: Any) -> Any:
        return future.result()

    def cancel(self, future: Any) -> bool:
        return bool(future.cancel())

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
        when = (
            cf.ALL_COMPLETED
            if return_when == "ALL_COMPLETED"
            else cf.FIRST_COMPLETED
        )
        done, not_done = cf.wait(futs, timeout=timeout, return_when=when)
        done_list = [f for f in futs if f in done]
        pending_list = [f for f in futs if f in not_done]
        return done_list, pending_list

    def map(
        self,
        fn: Callable[..., Any],
        *iterables: Iterable[Any],
        chunksize: int | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        seqs = [list(it) for it in iterables]
        n_items = min(len(s) for s in seqs)
        if n_items == 0:
            return []
        cs = _auto_chunksize(n_items, self._nworkers, chunksize)
        return list(self._pool.map(fn, *seqs, timeout=timeout, chunksize=cs))

    def map_shared(
        self,
        fn: Callable[..., Any],
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        """Map ``fn(item, shared_state)`` without pickling ``fn`` per item."""
        items = list(iterable)
        if not items:
            return []
        cs = _auto_chunksize(len(items), self._nworkers, chunksize)
        if self._bound_fn is fn:
            return list(
                self._pool.map(_invoke_bound_shared, items, chunksize=cs)
            )
        chunks = [items[i : i + cs] for i in range(0, len(items), cs)]
        nested = self._pool.map(
            _invoke_shared_chunk, [fn] * len(chunks), chunks, chunksize=1
        )
        out: list[Any] = []
        for part in nested:
            out.extend(part)
        return out

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


def _resolve_worker_args_and_cache(
    worker: Any,
    method: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    cache_specs: Mapping[str, MethodCacheSpec],
    cache_keys: Mapping[int | str, Any] | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Resolve broadcast handles and worker cache slots before invocation."""
    r_args = tuple(resolve_broadcast(a) for a in args)
    r_kwargs = {k: resolve_broadcast(v) for k, v in kwargs.items()}
    spec = cache_specs.get(method)
    if spec is not None and cache_keys and isinstance(worker, WorkerCacheMixin):
        return worker._resolve_cached_call(r_args, r_kwargs, spec, cache_keys)
    return r_args, r_kwargs


class SerialWorkerPool:
    """In-process synchronous persistent worker pool for ``workers=1``."""

    def __init__(
        self,
        worker_factory: Callable[[int], Any],
        *,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
        worker_threads: int | None = None,
    ) -> None:
        if worker_threads is not None and int(worker_threads) >= 1:
            limit_threads(int(worker_threads), overwrite=True)
        self._worker = worker_factory(0)
        self._cache_specs = dict(method_cache_specs or {})
        self._mirror = _DriverSlotMirror()
        self._queue: list[
            tuple[
                int,
                str,
                tuple[Any, ...],
                dict[str, Any],
                Any,
                dict[int | str, Any],
                list[_CacheUpdate],
            ]
        ] = []
        self._next_id = 0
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
        return 1

    @property
    def inflight_count(self) -> int:
        return len(self._queue)

    @property
    def has_idle(self) -> bool:
        return not self._closed

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _SERIAL_CAPS

    def scatter(
        self, value: Any, *, broadcast: bool = True
    ) -> BroadcastHandle[Any]:
        del broadcast
        return BroadcastHandle.inline(value)

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> int:
        if self._closed:
            raise RuntimeError("SerialWorkerPool is closed.")
        spec = self._cache_specs.get(method)
        call_args, call_kwargs, eff_keys, updates = self._mirror.prepare_call(
            args, kwargs, spec, cache_keys
        )
        cid = self._next_id
        self._next_id += 1
        self._queue.append(
            (cid, method, call_args, call_kwargs, meta, eff_keys, updates)
        )
        return cid

    def _exec_entry(
        self,
        method: str,
        call_args: tuple[Any, ...],
        call_kwargs: dict[str, Any],
        eff_keys: dict[int | str, Any],
        updates: list[_CacheUpdate],
    ) -> tuple[Any, BaseException | None]:
        try:
            r_args, r_kwargs = _resolve_worker_args_and_cache(
                self._worker,
                method,
                call_args,
                call_kwargs,
                self._cache_specs,
                eff_keys,
            )
            val = getattr(self._worker, method)(*r_args, **r_kwargs)
            if updates:
                self._mirror.commit_updates(updates)
            return val, None
        except Exception as exc:
            return None, exc

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]:
        del timeout
        if not self._queue:
            return []
        k = min(max(1, int(max_returns)), len(self._queue))
        out: list[tuple[Any, Any, BaseException | None]] = []
        for _ in range(k):
            _, method, call_args, call_kwargs, meta, eff_keys, updates = (
                self._queue.pop(0)
            )
            val, exc = self._exec_entry(
                method, call_args, call_kwargs, eff_keys, updates
            )
            out.append((val, meta, exc))
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        out: list[tuple[Any, Any, BaseException | None]] = []
        while self._queue:
            out.extend(self.wait_batch(max_returns=len(self._queue)))
        return out

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise RuntimeError("SerialWorkerPool is closed.")
        spec = self._cache_specs.get(method)
        call_args, call_kwargs, eff_keys, updates = self._mirror.prepare_call(
            args, kwargs, spec, cache_keys
        )
        val, exc = self._exec_entry(
            method, call_args, call_kwargs, eff_keys, updates
        )
        if exc is not None:
            raise exc
        return val

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.clear()
        self._mirror.reset()
        close_fn = getattr(self._worker, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def _local_pool_worker_main(
    slot: int,
    conn: Any,
    worker_threads: int,
) -> None:
    """Persistent child process main loop for :class:`LocalWorkerPool`."""
    mark_worker_process(True)
    limit_threads(worker_threads, overwrite=True)
    try:
        # Two-phase boot handshake: Process.start() passes only tiny args
        # (well below the 64 KiB Linux pipe buffer so forkserver/spawn calls
        # never serialize on large worker_factory pickles). Once booted, the
        # child signals readiness to read the single-pickled init payload.
        conn.send_bytes(b"B")
        worker_factory, cache_specs = pickle.loads(conn.recv_bytes())
        worker = worker_factory(slot)
    except BaseException as exc:
        try:
            conn.send(("init_err", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
        finally:
            conn.close()
        return

    try:
        conn.send(("ready", None))
    except Exception:
        conn.close()
        return

    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if msg is None:
                break
            call_id, method, args, kwargs, cache_keys = msg
            try:
                r_args, r_kwargs = _resolve_worker_args_and_cache(
                    worker,
                    method,
                    args,
                    kwargs,
                    cache_specs,
                    cache_keys,
                )
                result = getattr(worker, method)(*r_args, **r_kwargs)
                conn.send((call_id, True, result))
            except Exception as exc:
                conn.send((call_id, False, exc))
    finally:
        close_fn = getattr(worker, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


class LocalWorkerPool:
    """Fixed-size persistent local multiprocessing pool with affinity & respawn.

    Each slot runs in a dedicated child process communicating with the driver
    over a private duplex pipe. Supports:

    * One-time warm worker initialization (e.g. MLIP calculator, filters);
    * Positional and keyword cache-affinity routing via ``MethodCacheSpec``;
    * Deferred mirror commit (failed calls never poison driver caches);
    * Per-task exception isolation via ``(result, meta, exc)`` triples;
    * Crash isolation and automatic single-slot respawn on child crash/OOM.
    """

    def __init__(
        self,
        worker_factory: Callable[[int], Any],
        size: int | None = None,
        *,
        worker_threads: int = 1,
        max_inflight_per_worker: int = 1,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
        mp_context: str | None = None,
    ) -> None:
        self._worker_factory = worker_factory
        self._size = _resolve_nworkers(size)
        self._worker_threads = max(1, int(worker_threads))
        self._max_per_worker = max(1, int(max_inflight_per_worker))
        self._cache_specs = dict(method_cache_specs or {})
        self._ctx = mp.get_context(mp_context or _default_mp_context_name())
        self._procs: list[Any] = [None] * self._size
        self._conns: list[Any] = [None] * self._size
        self._generations: list[int] = [0] * self._size
        self._inflight_per_slot: list[int] = [0] * self._size
        self._mirrors: list[_DriverSlotMirror] = [
            _DriverSlotMirror() for _ in range(self._size)
        ]
        # call_id -> (slot, gen, meta, cache_updates)
        self._pending: dict[int, tuple[int, int, Any, list[_CacheUpdate]]] = {}
        self._buffered: list[tuple[Any, Any, BaseException | None]] = []
        self._next_id = 0
        self._closed = False
        try:
            self._spawn_slots_batch(range(self._size))
        except Exception:
            self.close()
            raise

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
        return len(self._pending) + len(self._buffered)

    @property
    def has_idle(self) -> bool:
        if self._closed:
            return False
        return any(
            c < self._max_per_worker for c in self._inflight_per_slot
        )

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _PROCESS_CAPS

    def scatter(
        self, value: Any, *, broadcast: bool = True
    ) -> BroadcastHandle[Any]:
        del broadcast
        return _scatter_local_process(value)

    def _spawn_slots_batch(self, slots: Sequence[int]) -> None:
        """Spawn ``slots`` concurrently and wait for all ready handshakes."""
        slot_list = list(slots)
        if not slot_list:
            return
        init_payload = pickle.dumps(
            (self._worker_factory, self._cache_specs),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        # slot -> (proc, parent_conn, phase: "boot" | "init")
        pending: dict[int, tuple[Any, Any, str]] = {}
        try:
            for slot in slot_list:
                parent_conn, child_conn = self._ctx.Pipe(duplex=True)
                proc = self._ctx.Process(
                    target=_local_pool_worker_main,
                    args=(slot, child_conn, self._worker_threads),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                pending[slot] = (proc, parent_conn, "boot")

            while pending:
                handles: list[Any] = []
                mapping: dict[Any, tuple[int, bool]] = {}
                for slot, (proc, conn, _phase) in pending.items():
                    handles.append(conn)
                    mapping[conn] = (slot, True)
                    handles.append(proc.sentinel)
                    mapping[proc.sentinel] = (slot, False)
                ready = mp_conn.wait(handles)
                for handle in ready:
                    info = mapping.get(handle)
                    if info is None:
                        continue
                    slot, is_conn = info
                    entry = pending.get(slot)
                    if entry is None:
                        continue
                    proc, parent_conn, phase = entry
                    if is_conn or parent_conn.poll(0):
                        if phase == "boot":
                            tag = parent_conn.recv_bytes()
                            if tag != b"B":
                                pending.pop(slot, None)
                                parent_conn.close()
                                if proc.is_alive():
                                    proc.terminate()
                                proc.join(timeout=1.0)
                                raise RuntimeError(
                                    f"LocalWorkerPool slot {slot} sent "
                                    f"unexpected boot tag: {tag!r}"
                                )
                            parent_conn.send_bytes(init_payload)
                            pending[slot] = (proc, parent_conn, "init")
                            continue
                        pending.pop(slot, None)
                        status, detail = parent_conn.recv()
                        if status != "ready":
                            parent_conn.close()
                            if proc.is_alive():
                                proc.terminate()
                            proc.join(timeout=1.0)
                            raise RuntimeError(
                                f"LocalWorkerPool slot {slot} failed to "
                                f"initialize: {detail}"
                            )
                        self._procs[slot] = proc
                        self._conns[slot] = parent_conn
                        self._mirrors[slot].reset()
                        self._inflight_per_slot[slot] = 0
                    else:
                        pending.pop(slot, None)
                        parent_conn.close()
                        proc.join(timeout=1.0)
                        raise RuntimeError(
                            f"LocalWorkerPool slot {slot} exited during "
                            f"startup (exitcode={proc.exitcode})."
                        )
        except Exception:
            for proc, conn, _phase in pending.values():
                try:
                    conn.close()
                except Exception:
                    pass
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=1.0)
            raise

    def _spawn_slot(self, slot: int) -> None:
        self._spawn_slots_batch([slot])

    def _teardown_slot(self, slot: int, *, graceful: bool) -> None:
        conn = self._conns[slot]
        proc = self._procs[slot]
        self._conns[slot] = None
        self._procs[slot] = None
        if conn is not None:
            if graceful:
                try:
                    conn.send(None)
                except Exception:
                    pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            if graceful:
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
            if proc.is_alive() and hasattr(proc, "kill"):
                proc.kill()
                proc.join(timeout=1.0)

    def _handle_slot_crash(
        self, slot: int, reason: str
    ) -> list[tuple[Any, Any, BaseException | None]]:
        gen = self._generations[slot]
        crashed_ids = [
            cid
            for cid, (s, g, _, _) in self._pending.items()
            if s == slot and g == gen
        ]
        failed: list[tuple[Any, Any, BaseException | None]] = []
        for cid in crashed_ids:
            _, _, meta, _ = self._pending.pop(cid)
            failed.append((None, meta, RuntimeError(reason)))
        self._teardown_slot(slot, graceful=False)
        self._generations[slot] += 1
        self._mirrors[slot].reset()
        self._inflight_per_slot[slot] = 0
        if not self._closed:
            self._spawn_slot(slot)
        return failed

    def _pick_slot(
        self,
        spec: MethodCacheSpec | None,
        eff_keys: Mapping[int | str, Any],
    ) -> int:
        candidates = [
            i
            for i, c in enumerate(self._inflight_per_slot)
            if c < self._max_per_worker
        ]
        if not candidates:
            candidates = list(range(self._size))
        min_load = min(self._inflight_per_slot[i] for i in candidates)
        best = [
            i for i in candidates if self._inflight_per_slot[i] == min_load
        ]
        if spec is not None and eff_keys:
            aff_key: int | str | None = None
            if (
                spec.affinity_arg is not None
                and spec.affinity_arg in eff_keys
            ):
                aff_key = spec.affinity_arg
            elif (
                spec.affinity_kw is not None and spec.affinity_kw in eff_keys
            ):
                aff_key = spec.affinity_kw
            if aff_key is not None:
                target_val = eff_keys[aff_key]
                for i in best:
                    if self._mirrors[i].has_key(spec, aff_key, target_val):
                        return i
        return best[0]

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> int:
        if self._closed:
            raise RuntimeError("LocalWorkerPool is closed.")
        spec = self._cache_specs.get(method)
        eff_preview = (
            self._mirrors[0].derive_effective_keys(
                args, kwargs, spec, cache_keys
            )
            if spec is not None
            else {}
        )
        slot = self._pick_slot(spec, eff_preview)
        call_args, call_kwargs, eff_keys, updates = self._mirrors[
            slot
        ].prepare_call(args, kwargs, spec, cache_keys)
        cid = self._next_id
        self._next_id += 1
        conn = self._conns[slot]
        try:
            conn.send((cid, method, call_args, call_kwargs, eff_keys))
        except (BrokenPipeError, EOFError, OSError):
            # Slot died while idle; respawn once and retry send.
            self._handle_slot_crash(
                slot, f"LocalWorkerPool slot {slot} crashed before send."
            )
            call_args, call_kwargs, eff_keys, updates = self._mirrors[
                slot
            ].prepare_call(args, kwargs, spec, cache_keys)
            self._conns[slot].send(
                (cid, method, call_args, call_kwargs, eff_keys)
            )
        self._inflight_per_slot[slot] += 1
        self._pending[cid] = (slot, self._generations[slot], meta, updates)
        return cid

    def _active_wait_handles(
        self,
    ) -> tuple[list[Any], dict[Any, tuple[str, int]]]:
        handles: list[Any] = []
        mapping: dict[Any, tuple[str, int]] = {}
        active_slots = {s for s, _, _, _ in self._pending.values()}
        for slot in sorted(active_slots):
            conn = self._conns[slot]
            proc = self._procs[slot]
            if conn is not None:
                handles.append(conn)
                mapping[conn] = ("conn", slot)
            if proc is not None:
                handles.append(proc.sentinel)
                mapping[proc.sentinel] = ("proc", slot)
        return handles, mapping

    def _drain_ready_once(
        self,
        ready: list[Any],
        mapping: dict[Any, tuple[str, int]],
        limit: int,
        out: list[tuple[Any, Any, BaseException | None]],
    ) -> None:
        crashed_slots: set[int] = set()
        for handle in ready:
            if len(out) >= limit:
                break
            kind, slot = mapping[handle]
            if slot in crashed_slots:
                continue
            if kind == "proc":
                proc = self._procs[slot]
                code = None if proc is None else proc.exitcode
                crashed_slots.add(slot)
                out.extend(
                    self._handle_slot_crash(
                        slot,
                        f"LocalWorkerPool slot {slot} crashed "
                        f"(exitcode={code}).",
                    )
                )
                continue
            conn = self._conns[slot]
            if conn is None:
                continue
            try:
                call_id, ok, payload = conn.recv()
            except (EOFError, OSError):
                proc = self._procs[slot]
                code = None if proc is None else proc.exitcode
                crashed_slots.add(slot)
                out.extend(
                    self._handle_slot_crash(
                        slot,
                        f"LocalWorkerPool slot {slot} pipe closed "
                        f"(exitcode={code}).",
                    )
                )
                continue
            entry = self._pending.pop(call_id, None)
            if entry is None:
                continue
            e_slot, e_gen, meta, updates = entry
            if e_gen == self._generations[e_slot]:
                self._inflight_per_slot[e_slot] = max(
                    0, self._inflight_per_slot[e_slot] - 1
                )
            if ok:
                if updates and e_gen == self._generations[e_slot]:
                    self._mirrors[e_slot].commit_updates(updates)
                out.append((payload, meta, None))
            else:
                out.append((None, meta, payload))

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]:
        limit = max(1, int(max_returns))
        out: list[tuple[Any, Any, BaseException | None]] = []
        if self._buffered:
            take = min(limit, len(self._buffered))
            out.extend(self._buffered[:take])
            del self._buffered[:take]
            if len(out) >= limit or not self._pending:
                return out
        if not self._pending:
            return out
        handles, mapping = self._active_wait_handles()
        if not handles:
            return out
        eff_timeout = 0.0 if out else timeout
        ready = list(mp_conn.wait(handles, timeout=eff_timeout))
        if not ready:
            return out
        self._drain_ready_once(ready, mapping, limit, out)
        # Non-blocking drain for any additional already-completed messages.
        while len(out) < limit and self._pending:
            handles2, mapping2 = self._active_wait_handles()
            if not handles2:
                break
            extra = list(mp_conn.wait(handles2, timeout=0.0))
            if not extra:
                break
            before = len(out)
            self._drain_ready_once(extra, mapping2, limit, out)
            if len(out) == before:
                break
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        out: list[tuple[Any, Any, BaseException | None]] = []
        while self._pending or self._buffered:
            n_rem = max(1, len(self._pending) + len(self._buffered))
            out.extend(self.wait_batch(max_returns=n_rem, timeout=None))
        return out

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        target = object()
        self.submit(
            method, *args, meta=target, cache_keys=cache_keys, **kwargs
        )
        other: list[tuple[Any, Any, BaseException | None]] = []
        try:
            while True:
                batch = self.wait_batch(max_returns=16, timeout=None)
                for idx, (val, meta, exc) in enumerate(batch):
                    if meta is target:
                        other.extend(batch[idx + 1 :])
                        if exc is not None:
                            raise exc
                        return val
                    other.append((val, meta, exc))
        finally:
            if other:
                self._buffered = other + self._buffered

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pending.clear()
        self._buffered.clear()
        for slot in range(self._size):
            self._teardown_slot(slot, graceful=True)
            self._mirrors[slot].reset()
            self._inflight_per_slot[slot] = 0
