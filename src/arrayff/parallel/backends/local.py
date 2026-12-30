"""Local backends: serial, thread, multiprocessing & LocalWorkerPool."""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
import pickle
import selectors
import socket
import struct
import sys
import tempfile
import time
from collections import deque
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
    _preferred_temp_dir,
    _SlotScheduler,
    _unlink_quiet,
    _validate_return_when,
    resolve_broadcast,
)
from arrayff.parallel.registry import (
    detect_available_cpus,
    mark_worker_process,
)
from arrayff.parallel.threads import (
    _acquire_process_thread_limit,
    _release_process_thread_limit,
    apply_thread_budget,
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
        return detect_available_cpus()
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
    return not bool(value.dtype.hasobject) and value.dtype.names is None


def _is_non_object_ndarray_dict(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(k, str) and _is_non_object_ndarray(v)
        for k, v in value.items()
    )


def _scatter_local_process(value: Any) -> BroadcastHandle[Any]:
    if isinstance(value, BroadcastHandle):
        return value
    if _is_non_object_ndarray(value):
        return BroadcastHandle.from_shm_array(value)
    if _is_non_object_ndarray_dict(value):
        return BroadcastHandle.from_shm_dict(value)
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
    raw_state = resolve_broadcast(shared_state)
    if raw_state is not None and state_factory is not None:
        _WORKER_SHARED_STATE = state_factory(raw_state)
    else:
        _WORKER_SHARED_STATE = raw_state
    _WORKER_FN = worker_fn
    if user_init is not None:
        user_init(*user_initargs)


def _invoke_thread_chunk(
    fn: Callable[..., Any],
    chunk: list[tuple[Any, ...]],
) -> list[Any]:
    return [fn(*row) for row in chunk]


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
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        seqs = [list(it) for it in iterables]
        n_items = min(len(s) for s in seqs)
        if n_items == 0:
            return []
        if chunksize is not None:
            cs = max(1, int(chunksize))
        elif n_items >= max(64, self._nworkers * 8):
            cs = _auto_chunksize(n_items, self._nworkers, None)
        else:
            cs = 1
        if cs <= 1:
            return list(self._pool.map(fn, *seqs, timeout=timeout))
        rows = list(zip(*seqs, strict=False))
        chunks = [rows[i : i + cs] for i in range(0, len(rows), cs)]
        nested = self._pool.map(
            _invoke_thread_chunk, [fn] * len(chunks), chunks, timeout=timeout
        )
        out: list[Any] = []
        for part in nested:
            out.extend(part)
        return out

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
        self._owned_state_handle: BroadcastHandle[Any] | None = None
        staged_state = shared_state
        if shared_state is not None and not isinstance(
            shared_state, BroadcastHandle
        ):
            if _is_non_object_ndarray(
                shared_state
            ) or _is_non_object_ndarray_dict(shared_state):
                self._owned_state_handle = _scatter_local_process(shared_state)
                staged_state = self._owned_state_handle
            elif self._nworkers >= 4:
                try:
                    raw = pickle.dumps(
                        shared_state, protocol=pickle.HIGHEST_PROTOCOL
                    )
                    if len(raw) > 32 * 1024:
                        self._owned_state_handle = BroadcastHandle.from_file(
                            shared_state
                        )
                        staged_state = self._owned_state_handle
                except Exception:
                    pass
        ctx_name = mp_context or _default_mp_context_name()
        ctx = mp.get_context(ctx_name)
        try:
            self._pool = cf.ProcessPoolExecutor(
                max_workers=self._nworkers,
                mp_context=ctx,
                initializer=_process_worker_init,
                initargs=(
                    self._worker_threads,
                    staged_state,
                    state_factory,
                    initializer,
                    tuple(initargs),
                    _worker_fn,
                ),
            )
        except Exception:
            if self._owned_state_handle is not None:
                self._owned_state_handle.release()
                self._owned_state_handle = None
            raise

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
        try:
            self._pool.shutdown(wait=wait)
        finally:
            if self._owned_state_handle is not None:
                self._owned_state_handle.release()
                self._owned_state_handle = None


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
    if spec is not None and cache_keys:
        if not isinstance(worker, WorkerCacheMixin):
            raise TypeError(
                f"Worker {type(worker).__name__} must inherit from "
                f"WorkerCacheMixin when method_cache_specs is configured "
                f"for method {method!r}."
            )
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
    def idle_capacity(self) -> int:
        return 0 if self._closed else 1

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
        timeout: float | None = None,
        **kwargs: Any,
    ) -> int:
        del timeout
        if self._closed:
            raise RuntimeError("SerialWorkerPool is closed.")
        spec = self._cache_specs.get(method)
        call_args, call_kwargs, eff_keys, updates = self._mirror.prepare_call(
            args, kwargs, spec, cache_keys
        )
        cid = self._next_id
        self._next_id += 1
        if updates:
            self._mirror.begin_updates(updates)
        self._queue.append(
            (cid, method, call_args, call_kwargs, meta, eff_keys, updates)
        )
        return cid

    def submit_many(
        self,
        method: str,
        args_iter: Iterable[tuple[Any, ...]],
        *,
        metas: Iterable[Any] | None = None,
        cache_keys_iter: Iterable[Mapping[int | str, Any] | None] | None = None,
    ) -> list[int]:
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
            if updates:
                self._mirror.discard_updates(updates)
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

    def cancel_pending(self) -> int:
        """Cancel all queued but not yet executed calls; return count."""
        n = len(self._queue)
        for _, _, _, _, _, _, updates in self._queue:
            if updates:
                self._mirror.discard_updates(updates)
        self._queue.clear()
        return n

    def cancel_all(self, *, kill_running: bool = False) -> int:
        """Cancel all pending calls (no background process to kill)."""
        del kill_running
        return self.cancel_pending()

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        del timeout
        if self._closed:
            raise RuntimeError("SerialWorkerPool is closed.")
        spec = self._cache_specs.get(method)
        call_args, call_kwargs, eff_keys, updates = self._mirror.prepare_call(
            args, kwargs, spec, cache_keys
        )
        if updates:
            self._mirror.begin_updates(updates)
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


_HEADER_STRUCT = struct.Struct("!Q")
_SOCK_BUF_BYTES = 262_144
_USE_POSIX_FRAMING = sys.platform != "win32"


def _tune_socket_buffers(fd: int) -> None:
    """Enlarge AF_UNIX socketpair buffers to reduce backpressure syscalls."""
    if not _USE_POSIX_FRAMING:
        return
    try:
        sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
    except OSError:
        return
    try:
        for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            try:
                sock.setsockopt(socket.SOL_SOCKET, opt, _SOCK_BUF_BYTES)
            except OSError:
                pass
    finally:
        sock.close()


def _read_exact_fd(fd: int, n: int) -> bytes | None:
    """Read exactly ``n`` bytes from blocking ``fd``; ``None`` on clean EOF."""
    buf = bytearray(n)
    mv = memoryview(buf)
    pos = 0
    while pos < n:
        try:
            chunk = os.read(fd, n - pos)
        except InterruptedError:
            continue
        if not chunk:
            if pos == 0:
                return None
            raise EOFError("Truncated frame on LocalWorkerPool pipe.")
        end = pos + len(chunk)
        mv[pos:end] = chunk
        pos = end
    return bytes(buf)


def _read_frame_fd(fd: int) -> bytes | None:
    """Read one 8-byte length-prefixed frame from blocking ``fd``."""
    hdr = _read_exact_fd(fd, 8)
    if hdr is None:
        return None
    length = _HEADER_STRUCT.unpack(hdr)[0]
    if length == 0:
        return b""
    body = _read_exact_fd(fd, length)
    if body is None:
        raise EOFError("Truncated frame body on LocalWorkerPool pipe.")
    return body


def _write_frame_fd(fd: int, payload: bytes) -> None:
    """Write one 8-byte length-prefixed frame to blocking ``fd``."""
    packet = _HEADER_STRUCT.pack(len(payload)) + payload
    mv = memoryview(packet)
    pos = 0
    total = len(packet)
    while pos < total:
        try:
            written = os.write(fd, mv[pos:])
        except InterruptedError:
            continue
        if written <= 0:
            raise BrokenPipeError("LocalWorkerPool pipe closed during write.")
        pos += written


class _InboundFrameDecoder:
    """Incremental non-blocking 8-byte length-prefixed frame decoder."""

    __slots__ = ("_body", "_body_len", "_body_pos", "_hdr", "_hdr_pos")

    def __init__(self) -> None:
        self._hdr = bytearray(8)
        self._hdr_pos = 0
        self._body: bytearray | None = None
        self._body_pos = 0
        self._body_len = 0

    def reset(self) -> None:
        self._hdr_pos = 0
        self._body = None
        self._body_pos = 0
        self._body_len = 0

    def feed_fd(self, fd: int) -> tuple[list[bytes], bool]:
        """Drain all currently available bytes from non-blocking ``fd``."""
        frames: list[bytes] = []
        while True:
            if self._body is None:
                need = 8 - self._hdr_pos
                try:
                    chunk = os.read(fd, need)
                except BlockingIOError:
                    return frames, False
                except InterruptedError:
                    continue
                if not chunk:
                    return frames, True
                end = self._hdr_pos + len(chunk)
                self._hdr[self._hdr_pos : end] = chunk
                self._hdr_pos = end
                if self._hdr_pos < 8:
                    continue
                self._body_len = _HEADER_STRUCT.unpack(self._hdr)[0]
                self._hdr_pos = 0
                if self._body_len == 0:
                    frames.append(b"")
                    continue
                self._body = bytearray(self._body_len)
                self._body_pos = 0
            else:
                need = self._body_len - self._body_pos
                try:
                    chunk = os.read(fd, need)
                except BlockingIOError:
                    return frames, False
                except InterruptedError:
                    continue
                if not chunk:
                    return frames, True
                end = self._body_pos + len(chunk)
                self._body[self._body_pos : end] = chunk
                self._body_pos = end
                if self._body_pos == self._body_len:
                    frames.append(bytes(self._body))
                    self._body = None
                    self._body_pos = 0
                    self._body_len = 0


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
        # child signals readiness to read either an inline init payload (b"I")
        # or a single shared /dev/shm file path (b"F").
        conn.send_bytes(b"B")
        init_msg = conn.recv_bytes()
        if init_msg[:1] == b"F":
            with open(init_msg[1:].decode("utf-8"), "rb") as fh:
                worker_factory, cache_specs = pickle.load(fh)
        elif init_msg[:1] == b"I":
            worker_factory, cache_specs = pickle.loads(init_msg[1:])
        else:
            worker_factory, cache_specs = pickle.loads(init_msg)
        worker = worker_factory(slot)
        apply_thread_budget(worker_threads)
    except BaseException as exc:
        try:
            conn.send_bytes(
                pickle.dumps(
                    ("init_err", f"{type(exc).__name__}: {exc}"),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            )
        except Exception:
            pass
        finally:
            conn.close()
        return

    try:
        conn.send_bytes(
            pickle.dumps(("ready", None), protocol=pickle.HIGHEST_PROTOCOL)
        )
    except Exception:
        conn.close()
        return

    fd = conn.fileno() if _USE_POSIX_FRAMING else -1
    if _USE_POSIX_FRAMING:
        _tune_socket_buffers(fd)

    method_cache: dict[str, Callable[..., Any]] = {}
    try:
        while True:
            try:
                raw_msg = (
                    _read_frame_fd(fd)
                    if _USE_POSIX_FRAMING
                    else conn.recv_bytes()
                )
            except (EOFError, OSError):
                break
            if not raw_msg:
                break
            call_id, method, args, kwargs, cache_keys = pickle.loads(raw_msg)
            try:
                r_args, r_kwargs = _resolve_worker_args_and_cache(
                    worker,
                    method,
                    args,
                    kwargs,
                    cache_specs,
                    cache_keys,
                )
                bound = method_cache.get(method)
                if bound is None:
                    bound = getattr(worker, method)
                    method_cache[method] = bound
                result = bound(*r_args, **r_kwargs)
                resp = pickle.dumps(
                    (call_id, True, result),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            except Exception as exc:
                resp = pickle.dumps(
                    (call_id, False, exc),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            try:
                if _USE_POSIX_FRAMING:
                    _write_frame_fd(fd, resp)
                else:
                    conn.send_bytes(resp)
            except (BrokenPipeError, EOFError, OSError):
                break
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
    over a private duplex pipe monitored by a persistent OS selector
    (``epoll`` on Linux / ``kqueue`` on macOS) using protocol-5 framing.
    Supports:

    * One-time warm worker initialization (e.g. MLIP calculator, filters);
    * Two-phase parallel spawn with single-pickle ``/dev/shm`` factory staging;
    * O(1) load-balanced & cache-affinity routing via ``MethodCacheSpec``;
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
        self._sched = _SlotScheduler(self._size, self._max_per_worker)
        # Keep compatibility aliases pointing to scheduler structures.
        self._mirrors = self._sched.mirrors
        self._selector: selectors.BaseSelector | None = None
        self._use_posix_framing = _USE_POSIX_FRAMING
        self._out_queues: list[deque[memoryview]] = [
            deque() for _ in range(self._size)
        ]
        self._inbound: list[_InboundFrameDecoder] = [
            _InboundFrameDecoder() for _ in range(self._size)
        ]
        self._slot_events: list[int] = [0] * self._size
        if self._use_posix_framing:
            self._selector = selectors.DefaultSelector()
        # call_id -> (slot, gen, meta, cache_updates)
        self._pending: dict[int, tuple[int, int, Any, list[_CacheUpdate]]] = {}
        self._deadlines: dict[int, float] = {}
        self._ignored: dict[int, tuple[int, int, list[_CacheUpdate]]] = {}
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
        return len(self._pending) + len(self._buffered) + len(self._ignored)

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
        return _PROCESS_CAPS

    def scatter(
        self, value: Any, *, broadcast: bool = True
    ) -> BroadcastHandle[Any]:
        del broadcast
        return _scatter_local_process(value)

    def _register_slot_selector(self, slot: int, proc: Any, conn: Any) -> None:
        sel = self._selector
        if sel is None:
            return
        try:
            sel.register(conn, selectors.EVENT_READ, ("conn", slot))
            self._slot_events[slot] = selectors.EVENT_READ
        except (KeyError, ValueError, OSError):
            self._slot_events[slot] = 0
        sentinel = getattr(proc, "sentinel", None)
        if sentinel is not None:
            try:
                sel.register(sentinel, selectors.EVENT_READ, ("proc", slot))
            except (KeyError, ValueError, OSError):
                pass

    def _set_conn_events(self, slot: int, events: int) -> None:
        sel = self._selector
        conn = self._conns[slot]
        if sel is None or conn is None or self._slot_events[slot] == events:
            return
        try:
            sel.modify(conn, events, ("conn", slot))
            self._slot_events[slot] = events
        except (KeyError, ValueError, OSError):
            pass

    def _unregister_slot_selector(self, proc: Any, conn: Any) -> None:
        sel = self._selector
        if sel is None:
            return
        if conn is not None:
            try:
                sel.unregister(conn)
            except (KeyError, ValueError, OSError):
                pass
        sentinel = getattr(proc, "sentinel", None)
        if sentinel is not None:
            try:
                sel.unregister(sentinel)
            except (KeyError, ValueError, OSError):
                pass

    def _spawn_slots_batch(self, slots: Sequence[int]) -> None:
        """Spawn ``slots`` concurrently and wait for all ready handshakes."""
        slot_list = list(slots)
        if not slot_list:
            return
        init_payload = pickle.dumps(
            (self._worker_factory, self._cache_specs),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        shm_init_path: str | None = None
        wire_init = b"I" + init_payload
        if len(init_payload) > 65536 and len(slot_list) >= 4:
            shm_dir = _preferred_temp_dir(len(init_payload) * 2)
            if shm_dir is not None:
                fd, shm_init_path = tempfile.mkstemp(
                    prefix="arrayff_poolinit_", suffix=".pkl", dir=shm_dir
                )
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(init_payload)
                    wire_init = b"F" + shm_init_path.encode("utf-8")
                except OSError:
                    _unlink_quiet(shm_init_path)
                    shm_init_path = None
                    wire_init = b"I" + init_payload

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
                            parent_conn.send_bytes(wire_init)
                            pending[slot] = (proc, parent_conn, "init")
                            continue
                        pending.pop(slot, None)
                        status, detail = pickle.loads(parent_conn.recv_bytes())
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
                        self._out_queues[slot].clear()
                        self._inbound[slot].reset()
                        self._slot_events[slot] = 0
                        if self._use_posix_framing:
                            fd = parent_conn.fileno()
                            _tune_socket_buffers(fd)
                            os.set_blocking(fd, False)
                        self._sched.reset_slot(slot)
                        self._register_slot_selector(slot, proc, parent_conn)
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
        finally:
            if shm_init_path is not None:
                _unlink_quiet(shm_init_path)

    def _spawn_slot(self, slot: int) -> None:
        self._spawn_slots_batch([slot])

    def _teardown_slot(self, slot: int, *, graceful: bool) -> None:
        conn = self._conns[slot]
        proc = self._procs[slot]
        self._conns[slot] = None
        self._procs[slot] = None
        self._out_queues[slot].clear()
        self._inbound[slot].reset()
        self._slot_events[slot] = 0
        self._unregister_slot_selector(proc, conn)
        if conn is not None:
            if graceful and not self._use_posix_framing:
                try:
                    conn.send_bytes(b"")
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
            self._deadlines.pop(cid, None)
            failed.append((None, meta, RuntimeError(reason)))
        for cid in [
            k
            for k, (s, g, _) in self._ignored.items()
            if s == slot and g == gen
        ]:
            self._ignored.pop(cid, None)
        self._teardown_slot(slot, graceful=False)
        self._generations[slot] += 1
        self._sched.reset_slot(slot)
        if not self._closed:
            self._spawn_slot(slot)
        return failed

    def _flush_slot_writes(self, slot: int) -> bool:
        """Non-blocking flush of queued outbound frames for ``slot``."""
        conn = self._conns[slot]
        if conn is None:
            return False
        queue = self._out_queues[slot]
        if not queue:
            self._set_conn_events(slot, selectors.EVENT_READ)
            return True
        fd = conn.fileno()
        while queue:
            view = queue[0]
            try:
                written = os.write(fd, view)
            except BlockingIOError:
                self._set_conn_events(
                    slot, selectors.EVENT_READ | selectors.EVENT_WRITE
                )
                return True
            except InterruptedError:
                continue
            except TimeoutError:
                raise
            except (BrokenPipeError, OSError):
                return False
            if written <= 0:
                return False
            if written < len(view):
                queue[0] = view[written:]
            else:
                queue.popleft()
        self._set_conn_events(slot, selectors.EVENT_READ)
        return True

    def _enqueue_slot_frame(self, slot: int, frame: bytes) -> bool:
        packet = _HEADER_STRUCT.pack(len(frame)) + frame
        self._out_queues[slot].append(memoryview(packet))
        return self._flush_slot_writes(slot)

    def _process_decoded_frame(
        self,
        raw: bytes,
        out: list[tuple[Any, Any, BaseException | None]],
        limit: int,
    ) -> None:
        call_id, ok, payload = pickle.loads(raw)
        self._deadlines.pop(call_id, None)
        entry = self._pending.pop(call_id, None)
        if entry is None:
            ign = self._ignored.pop(call_id, None)
            if ign is not None:
                i_slot, i_gen, i_updates = ign
                if i_gen == self._generations[i_slot]:
                    self._sched.release(i_slot)
                    if i_updates:
                        if ok:
                            self._sched.commit_updates(i_slot, i_updates)
                        else:
                            self._sched.discard_updates(i_slot, i_updates)
            return
        e_slot, e_gen, meta, updates = entry
        if e_gen == self._generations[e_slot]:
            self._sched.release(e_slot)
        if ok:
            if updates and e_gen == self._generations[e_slot]:
                self._sched.commit_updates(e_slot, updates)
            item: tuple[Any, Any, BaseException | None] = (payload, meta, None)
        else:
            if updates and e_gen == self._generations[e_slot]:
                self._sched.discard_updates(e_slot, updates)
            item = (None, meta, payload)
        if len(out) < limit:
            out.append(item)
        else:
            self._buffered.append(item)

    def _drain_slot_read_posix(
        self,
        slot: int,
        crashed: set[int],
        out: list[tuple[Any, Any, BaseException | None]],
        limit: int,
    ) -> None:
        if slot in crashed:
            return
        conn = self._conns[slot]
        if conn is None:
            return
        try:
            frames, eof = self._inbound[slot].feed_fd(conn.fileno())
        except TimeoutError:
            raise
        except (EOFError, OSError):
            frames, eof = [], True
        for raw in frames:
            if raw:
                self._process_decoded_frame(raw, out, limit)
        if eof:
            proc = self._procs[slot]
            code = None if proc is None else proc.exitcode
            crashed.add(slot)
            failed = self._handle_slot_crash(
                slot,
                f"LocalWorkerPool slot {slot} pipe closed (exitcode={code}).",
            )
            for item in failed:
                if len(out) < limit:
                    out.append(item)
                else:
                    self._buffered.append(item)

    def _drain_ready_nonblocking(self) -> None:
        """Pump ready reads/writes during backpressured POSIX submit bursts."""
        sel = self._selector
        if sel is None:
            return
        events = sel.select(timeout=0.0)
        if not events:
            return
        crashed: set[int] = set()
        for key, mask in events:
            kind, slot = key.data
            if kind == "conn" and (mask & selectors.EVENT_WRITE):
                if slot not in crashed and not self._flush_slot_writes(slot):
                    crashed.add(slot)
                    self._buffered.extend(
                        self._handle_slot_crash(
                            slot,
                            f"LocalWorkerPool slot {slot} write pipe closed.",
                        )
                    )
        for key, mask in events:
            kind, slot = key.data
            if kind == "conn" and (mask & selectors.EVENT_READ):
                self._drain_slot_read_posix(slot, crashed, self._buffered, 0)

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> int:
        if self._closed:
            raise RuntimeError("LocalWorkerPool is closed.")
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
        cid = self._next_id
        self._next_id += 1
        frame = pickle.dumps(
            (cid, method, call_args, call_kwargs, eff_keys),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        if self._use_posix_framing:
            if not self._enqueue_slot_frame(slot, frame):
                failed = self._handle_slot_crash(
                    slot, f"LocalWorkerPool slot {slot} crashed before send."
                )
                if failed:
                    self._buffered.extend(failed)
                call_args, call_kwargs, eff_keys, updates = (
                    self._sched.mirrors[slot].prepare_call(
                        args,
                        kwargs,
                        spec,
                        cache_keys,
                        precomputed_keys=eff_preview,
                    )
                )
                frame = pickle.dumps(
                    (cid, method, call_args, call_kwargs, eff_keys),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                if not self._enqueue_slot_frame(slot, frame):
                    raise BrokenPipeError(
                        f"LocalWorkerPool slot {slot} failed after respawn."
                    )
            if self._out_queues[slot]:
                self._drain_ready_nonblocking()
        else:
            conn = self._conns[slot]
            # Drain any ready replies on Windows before blocking send_bytes.
            if conn is not None:
                crashed_w: set[int] = set()
                while conn.poll(0):
                    self._consume_event("conn", slot, crashed_w, self._buffered)
                    if slot in crashed_w:
                        break
                    conn = self._conns[slot]
                    if conn is None:
                        break
            try:
                self._conns[slot].send_bytes(frame)
            except TimeoutError:
                raise
            except (BrokenPipeError, EOFError, OSError):
                failed = self._handle_slot_crash(
                    slot, f"LocalWorkerPool slot {slot} crashed before send."
                )
                if failed:
                    self._buffered.extend(failed)
                call_args, call_kwargs, eff_keys, updates = (
                    self._sched.mirrors[slot].prepare_call(
                        args,
                        kwargs,
                        spec,
                        cache_keys,
                        precomputed_keys=eff_preview,
                    )
                )
                frame = pickle.dumps(
                    (cid, method, call_args, call_kwargs, eff_keys),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                self._conns[slot].send_bytes(frame)
        self._sched.acquire(slot, updates)
        self._pending[cid] = (slot, self._generations[slot], meta, updates)
        if timeout is not None:
            self._deadlines[cid] = time.monotonic() + float(timeout)
        return cid

    def submit_many(
        self,
        method: str,
        args_iter: Iterable[tuple[Any, ...]],
        *,
        metas: Iterable[Any] | None = None,
        cache_keys_iter: Iterable[Mapping[int | str, Any] | None] | None = None,
    ) -> list[int]:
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

    def _active_wait_handles(
        self,
    ) -> tuple[list[Any], dict[Any, tuple[str, int]]]:
        handles: list[Any] = []
        mapping: dict[Any, tuple[str, int]] = {}
        active_slots = {s for s, _, _, _ in self._pending.values()} | {
            s for s, _, _ in self._ignored.values()
        }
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

    def _consume_event(
        self,
        kind: str,
        slot: int,
        crashed_slots: set[int],
        out: list[tuple[Any, Any, BaseException | None]],
    ) -> None:
        if slot in crashed_slots:
            return
        if kind == "proc":
            proc = self._procs[slot]
            code = None if proc is None else proc.exitcode
            crashed_slots.add(slot)
            out.extend(
                self._handle_slot_crash(
                    slot,
                    f"LocalWorkerPool slot {slot} crashed (exitcode={code}).",
                )
            )
            return
        conn = self._conns[slot]
        if conn is None:
            return
        try:
            raw = conn.recv_bytes()
        except TimeoutError:
            raise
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
            return
        self._process_decoded_frame(raw, out, len(out) + 1)

    def _dispatch_posix_events(
        self,
        events: list[tuple[selectors.SelectorKey, int]],
        out: list[tuple[Any, Any, BaseException | None]],
        limit: int,
    ) -> None:
        crashed: set[int] = set()
        # 1. Always flush EVENT_WRITE first so backpressured duplex pipes drain.
        for key, mask in events:
            kind, slot = key.data
            if kind == "conn" and (mask & selectors.EVENT_WRITE):
                if slot not in crashed and not self._flush_slot_writes(slot):
                    crashed.add(slot)
                    failed = self._handle_slot_crash(
                        slot,
                        f"LocalWorkerPool slot {slot} write pipe closed.",
                    )
                    for item in failed:
                        if len(out) < limit:
                            out.append(item)
                        else:
                            self._buffered.append(item)
        # 2. Drain all readable replies before processing exit sentinels.
        for key, mask in events:
            kind, slot = key.data
            if kind == "conn" and (mask & selectors.EVENT_READ):
                self._drain_slot_read_posix(slot, crashed, out, limit)
        # 3. Handle process exits for slots not already torn down.
        for key, _ in events:
            kind, slot = key.data
            if kind == "proc" and slot not in crashed:
                failed = []
                self._consume_event(kind, slot, crashed, failed)
                for item in failed:
                    if len(out) < limit:
                        out.append(item)
                    else:
                        self._buffered.append(item)

    def _expire_timed_out_tasks(
        self,
        out: list[tuple[Any, Any, BaseException | None]],
        limit: int,
    ) -> None:
        if not self._deadlines:
            return
        now = time.monotonic()
        expired_ids = [
            cid for cid, dl in self._deadlines.items() if now >= dl
        ]
        if not expired_ids:
            return
        expired_slots: set[int] = set()
        for cid in expired_ids:
            self._deadlines.pop(cid, None)
            entry = self._pending.pop(cid, None)
            if entry is None:
                continue
            slot, gen, meta, _ = entry
            if gen == self._generations[slot]:
                expired_slots.add(slot)
            item: tuple[Any, Any, BaseException | None] = (
                None,
                meta,
                TimeoutError(
                    f"LocalWorkerPool task {cid} on slot {slot} timed out."
                ),
            )
            if len(out) < limit:
                out.append(item)
            else:
                self._buffered.append(item)
        for slot in sorted(expired_slots):
            failed = self._handle_slot_crash(
                slot,
                f"LocalWorkerPool slot {slot} respawned after task timeout.",
            )
            for item in failed:
                if len(out) < limit:
                    out.append(item)
                else:
                    self._buffered.append(item)

    def _next_task_deadline(self) -> float | None:
        if not self._deadlines:
            return None
        return min(self._deadlines.values())

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]:
        limit = max(1, int(max_returns))
        out: list[tuple[Any, Any, BaseException | None]] = []
        self._expire_timed_out_tasks(out, limit)
        if self._buffered:
            take = min(limit - len(out), len(self._buffered))
            if take > 0:
                out.extend(self._buffered[:take])
                del self._buffered[:take]
            if len(out) >= limit or not (self._pending or self._ignored):
                return out
        if not (self._pending or self._ignored):
            return out

        sel = self._selector
        if sel is not None:
            user_deadline = (
                None
                if timeout is None
                else time.monotonic() + max(0.0, float(timeout))
            )
            prev_ignored = len(self._ignored)
            while not out and (self._pending or self._ignored):
                self._expire_timed_out_tasks(out, limit)
                if out or not (self._pending or self._ignored):
                    break
                task_dl = self._next_task_deadline()
                deadlines = [
                    d for d in (user_deadline, task_dl) if d is not None
                ]
                eff_dl = min(deadlines) if deadlines else None
                if eff_dl is not None:
                    rem = eff_dl - time.monotonic()
                    if rem <= 0.0:
                        self._expire_timed_out_tasks(out, limit)
                        if (
                            user_deadline is not None
                            and time.monotonic() >= user_deadline
                        ):
                            return out
                        continue
                    eff_timeout: float | None = rem
                else:
                    eff_timeout = None
                events = sel.select(timeout=eff_timeout)
                if not events:
                    self._expire_timed_out_tasks(out, limit)
                    if (
                        user_deadline is not None
                        and time.monotonic() >= user_deadline
                    ):
                        return out
                    continue
                self._dispatch_posix_events(events, out, limit)
                if not self._pending and len(self._ignored) < prev_ignored:
                    break
            while len(out) < limit and (self._pending or self._ignored):
                extra = sel.select(timeout=0.0)
                if not extra:
                    break
                before = len(out)
                before_ign = len(self._ignored)
                self._dispatch_posix_events(extra, out, limit)
                if len(out) == before and len(self._ignored) == before_ign:
                    break
            return out

        handles, mapping = self._active_wait_handles()
        if not handles:
            return out
        eff_timeout = 0.0 if out else timeout
        ready = list(mp_conn.wait(handles, timeout=eff_timeout))
        if not ready:
            return out
        crashed_w: set[int] = set()
        for handle in ready:
            if len(out) >= limit:
                break
            kind, slot = mapping[handle]
            self._consume_event(kind, slot, crashed_w, out)
        while len(out) < limit and (self._pending or self._ignored):
            handles2, mapping2 = self._active_wait_handles()
            if not handles2:
                break
            extra_w = list(mp_conn.wait(handles2, timeout=0.0))
            if not extra_w:
                break
            before = len(out)
            before_ign = len(self._ignored)
            crashed_w2: set[int] = set()
            for handle in extra_w:
                if len(out) >= limit:
                    break
                kind, slot = mapping2[handle]
                self._consume_event(kind, slot, crashed_w2, out)
            if len(out) == before and len(self._ignored) == before_ign:
                break
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        out: list[tuple[Any, Any, BaseException | None]] = []
        while self._pending or self._buffered or self._ignored:
            n_rem = max(
                1,
                len(self._pending) + len(self._buffered) + len(self._ignored),
            )
            out.extend(self.wait_batch(max_returns=n_rem, timeout=None))
        return out

    def cancel_pending(self) -> int:
        """Discard pending and buffered tasks without killing running slots."""
        return self.cancel_all(kill_running=False)

    def cancel_all(self, *, kill_running: bool = False) -> int:
        """Cancel all pending tasks; optionally terminate and respawn slots."""
        cancelled = len(self._pending) + len(self._buffered)
        self._buffered.clear()
        self._deadlines.clear()
        if not self._pending:
            return cancelled
        if kill_running:
            busy_slots = sorted({s for s, _, _, _ in self._pending.values()})
            self._pending.clear()
            self._ignored.clear()
            for slot in busy_slots:
                self._teardown_slot(slot, graceful=False)
                self._generations[slot] += 1
                self._sched.reset_slot(slot)
                if not self._closed:
                    self._spawn_slot(slot)
            return cancelled
        for cid, (slot, gen, _, updates) in list(self._pending.items()):
            self._ignored[cid] = (slot, gen, updates)
        self._pending.clear()
        return cancelled

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        target = object()
        self.submit(
            method,
            *args,
            meta=target,
            cache_keys=cache_keys,
            timeout=timeout,
            **kwargs,
        )
        other: list[tuple[Any, Any, BaseException | None]] = []
        try:
            while True:
                batch = self.wait_batch(max_returns=16, timeout=None)
                if not batch:
                    raise RuntimeError(
                        "LocalWorkerPool returned no results while awaiting "
                        "an in-flight task."
                    )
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
        self._deadlines.clear()
        self._ignored.clear()
        self._buffered.clear()
        # Two-phase parallel shutdown: signal graceful EOF and close pipes on
        # all slots first so every worker tears down concurrently, then join
        # all child processes against a shared deadline.
        procs: list[Any] = []
        for slot in range(self._size):
            conn = self._conns[slot]
            proc = self._procs[slot]
            self._conns[slot] = None
            self._procs[slot] = None
            self._out_queues[slot].clear()
            self._inbound[slot].reset()
            self._slot_events[slot] = 0
            self._unregister_slot_selector(proc, conn)
            if conn is not None:
                if not self._use_posix_framing:
                    try:
                        conn.send_bytes(b"")
                    except Exception:
                        pass
                try:
                    conn.close()
                except Exception:
                    pass
            if proc is not None:
                procs.append(proc)
        if procs:
            grace_deadline = time.monotonic() + 2.0
            for proc in procs:
                if proc.is_alive():
                    rem = max(0.0, grace_deadline - time.monotonic())
                    proc.join(timeout=rem)
            stragglers = [p for p in procs if p.is_alive()]
            for proc in stragglers:
                try:
                    proc.terminate()
                except Exception:
                    pass
            if stragglers:
                term_deadline = time.monotonic() + 1.0
                for proc in stragglers:
                    if proc.is_alive():
                        rem = max(0.0, term_deadline - time.monotonic())
                        proc.join(timeout=rem)
            still_alive = [p for p in stragglers if p.is_alive()]
            for proc in still_alive:
                if hasattr(proc, "kill"):
                    try:
                        proc.kill()
                    except Exception:
                        pass
            for proc in still_alive:
                proc.join(timeout=0.5)
        self._sched.reset_all()
        if self._selector is not None:
            try:
                self._selector.close()
            except Exception:
                pass
            self._selector = None
