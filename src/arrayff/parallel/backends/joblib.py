"""Joblib-backed parallel executor."""

from __future__ import annotations

import concurrent.futures as cf
import os
import threading
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from arrayff.parallel.backends.local import (
    _auto_chunksize,
    _has_broadcast_handle,
    _invoke_resolving_broadcasts,
    _resolve_nworkers,
    _scatter_local_process,
)
from arrayff.parallel.protocol import (
    BroadcastHandle,
    ExecutorCapabilities,
    ParallelExecutor,
    _validate_return_when,
    resolve_broadcast,
)
from arrayff.parallel.registry import mark_worker_process, require_joblib
from arrayff.parallel.threads import (
    _acquire_process_thread_limit,
    _release_process_thread_limit,
    limit_threads,
)

__all__ = ["JoblibExecutor"]

_JOBLIB_CACHE_LOCK = threading.Lock()
_JOBLIB_FILE_CACHE: dict[Any, Any] = {}
_JOBLIB_INIT_DONE: set[str] = set()
_MISSING = object()

_JOBLIB_PROCESS_CAPS = ExecutorCapabilities(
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

_JOBLIB_THREAD_CAPS = ExecutorCapabilities(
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


def _after_fork_joblib_cache() -> None:
    with _JOBLIB_CACHE_LOCK:
        _JOBLIB_FILE_CACHE.clear()
        _JOBLIB_INIT_DONE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_joblib_cache)


def _joblib_init_worker(
    worker_threads: int,
    user_init: Callable[..., Any] | None,
    user_initargs: tuple[Any, ...],
    driver_pid: int = -1,
) -> None:
    if os.getpid() != driver_pid:
        mark_worker_process(True)
        limit_threads(worker_threads, overwrite=True)
    if user_init is not None:
        user_init(*user_initargs)


def _joblib_run_chunk(
    fn: Callable[..., Any],
    chunk: list[tuple[Any, ...]],
    worker_threads: int,
    state_handle: BroadcastHandle[Any] | None,
    state_factory: Callable[[Any], Any] | None,
    cache_token: str | None = None,
    driver_pid: int = -1,
) -> list[Any]:
    in_driver = os.getpid() == driver_pid
    if not in_driver:
        mark_worker_process(True)
        limit_threads(worker_threads, overwrite=True)
    else:
        _acquire_process_thread_limit(worker_threads)
    try:
        if state_handle is None:
            return [fn(*row) for row in chunk]
        cache_key: Any = (
            cache_token
            if cache_token is not None
            else (state_handle.key, id(state_factory))
        )
        with _JOBLIB_CACHE_LOCK:
            state = _JOBLIB_FILE_CACHE.get(cache_key, _MISSING)
        if state is _MISSING:
            loaded = resolve_broadcast(state_handle)
            if state_factory is not None:
                loaded = state_factory(loaded)
            with _JOBLIB_CACHE_LOCK:
                if len(_JOBLIB_FILE_CACHE) >= 8:
                    _JOBLIB_FILE_CACHE.clear()
                _JOBLIB_FILE_CACHE[cache_key] = loaded
                state = loaded
        return [fn(*row, state) for row in chunk]
    finally:
        if in_driver:
            _release_process_thread_limit(worker_threads)


def _joblib_run_chunk_bare(
    fn: Callable[..., Any],
    chunk: list[tuple[Any, ...]],
) -> list[Any]:
    return [fn(*row) for row in chunk]


def _joblib_run_chunk_inmem(
    fn: Callable[..., Any],
    chunk: list[tuple[Any, ...]],
    shared_state: Any,
) -> list[Any]:
    return [fn(*row, shared_state) for row in chunk]


def _joblib_call(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    worker_threads: int,
    init_token: str | None,
    user_init: Callable[..., Any] | None,
    user_initargs: tuple[Any, ...],
    driver_pid: int = -1,
) -> Any:
    in_driver = os.getpid() == driver_pid
    if not in_driver:
        mark_worker_process(True)
        limit_threads(worker_threads, overwrite=True)
    else:
        _acquire_process_thread_limit(worker_threads)
    try:
        if init_token is not None and user_init is not None:
            with _JOBLIB_CACHE_LOCK:
                need_init = init_token not in _JOBLIB_INIT_DONE
            if need_init:
                user_init(*user_initargs)
                with _JOBLIB_CACHE_LOCK:
                    if len(_JOBLIB_INIT_DONE) >= 256:
                        _JOBLIB_INIT_DONE.clear()
                    _JOBLIB_INIT_DONE.add(init_token)
        if _has_broadcast_handle(args, kwargs):
            return _invoke_resolving_broadcasts(fn, args, kwargs)
        return fn(*args, **kwargs)
    finally:
        if in_driver:
            _release_process_thread_limit(worker_threads)


class JoblibExecutor(ParallelExecutor):
    """Joblib-backed executor with concurrent futures and cached state.

    Uses joblib's reusable memmapping ``loky`` process pool (or a
    ``ThreadPoolExecutor`` when ``prefer="threads"`` / ``backend="threading"``)
    for ``submit`` / ``wait``, and ``joblib.Parallel`` for batched ``map``.
    """

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        worker_threads: int = 1,
        prefer: str | None = None,
        backend: str = "loky",
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
        verbose: int = 0,
    ) -> None:
        require_joblib()
        self._nworkers = _resolve_nworkers(nworkers)
        self._worker_threads = max(1, int(worker_threads))
        self._prefer = prefer
        self._backend = backend
        self._initializer = initializer
        self._initargs = tuple(initargs)
        self._init_token = uuid.uuid4().hex if initializer is not None else None
        self._verbose = int(verbose)
        self._is_threaded = prefer == "threads" or (
            prefer is None and backend == "threading"
        )
        self._thread_pool: cf.ThreadPoolExecutor | None = None
        self._proc_pool: Any = None
        self._limit_held = False
        if self._is_threaded:
            _acquire_process_thread_limit(self._worker_threads)
            self._limit_held = True
            if self._initializer is not None:
                self._initializer(*self._initargs)

    def _release_limit(self) -> None:
        if self._limit_held:
            self._limit_held = False
            _release_process_thread_limit(self._worker_threads)

    def _get_submit_pool(self) -> Any:
        if self._is_threaded:
            if self._thread_pool is None:
                self._thread_pool = cf.ThreadPoolExecutor(
                    max_workers=self._nworkers
                )
            return self._thread_pool
        if self._proc_pool is None:
            require_joblib()
            from joblib.executor import get_memmapping_executor

            self._proc_pool = get_memmapping_executor(self._nworkers)
        return self._proc_pool

    @property
    def nworkers(self) -> int:
        return self._nworkers

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return (
            _JOBLIB_THREAD_CAPS
            if self._is_threaded
            else _JOBLIB_PROCESS_CAPS
        )

    def scatter(
        self,
        value: Any,
        *,
        broadcast: bool = True,
    ) -> BroadcastHandle[Any]:
        del broadcast
        if isinstance(value, BroadcastHandle):
            return value
        if self._is_threaded:
            return BroadcastHandle.inline(value)
        return _scatter_local_process(value)

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
        pool = self._get_submit_pool()
        if self._is_threaded:
            if _has_broadcast_handle(args, kwargs):
                return pool.submit(
                    _invoke_resolving_broadcasts, fn, args, kwargs
                )
            return pool.submit(fn, *args, **kwargs)
        return pool.submit(
            _joblib_call,
            fn,
            args,
            kwargs,
            self._worker_threads,
            self._init_token,
            self._initializer,
            self._initargs,
            os.getpid(),
        )

    def get(self, future: Any) -> Any:
        return future.result()

    def cancel(self, future: Any) -> bool:
        return bool(future.cancel())

    def wait(
        self,
        futures: list[Any] | tuple[Any, ...],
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
        shared_state: Any = None,
        state_factory: Callable[[Any], Any] | None = None,
    ) -> list[Any]:
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        rows = list(zip(*iterables, strict=False))
        if not rows:
            return []
        joblib = require_joblib()
        n_jobs = min(self._nworkers, len(rows))
        parallel_kwargs: dict[str, Any] = {
            "n_jobs": n_jobs,
            "verbose": self._verbose,
        }
        if timeout is not None:
            parallel_kwargs["timeout"] = timeout
        if self._prefer is not None:
            parallel_kwargs["prefer"] = self._prefer
        else:
            parallel_kwargs["backend"] = self._backend
        driver_pid = os.getpid()
        if not self._is_threaded and self._initializer is not None:
            parallel_kwargs["initializer"] = _joblib_init_worker
            parallel_kwargs["initargs"] = (
                self._worker_threads,
                self._initializer,
                self._initargs,
                driver_pid,
            )
        cs = (
            max(1, int(chunksize))
            if chunksize is not None
            else _auto_chunksize(len(rows), n_jobs, None)
        )
        chunks = [rows[i : i + cs] for i in range(0, len(rows), cs)]
        parallel_kwargs["batch_size"] = 1

        if self._is_threaded:
            if shared_state is None:
                nested = joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_chunk_bare)(fn, ch)
                    for ch in chunks
                )
            else:
                raw_state = resolve_broadcast(shared_state)
                eff_state = (
                    state_factory(raw_state)
                    if state_factory is not None
                    else raw_state
                )
                nested = joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_chunk_inmem)(fn, ch, eff_state)
                    for ch in chunks
                )
            out: list[Any] = []
            for part in nested:
                out.extend(part)
            return out

        if shared_state is None:
            nested = joblib.Parallel(**parallel_kwargs)(
                joblib.delayed(_joblib_run_chunk)(
                    fn, ch, self._worker_threads, None, None, None, driver_pid
                )
                for ch in chunks
            )
            out = []
            for part in nested:
                out.extend(part)
            return out

        owned_handle = not isinstance(shared_state, BroadcastHandle)
        handle = (
            _scatter_local_process(shared_state)
            if owned_handle
            else shared_state
        )
        cache_token = f"joblib:{handle.key}:{uuid.uuid4().hex}"
        try:
            nested = joblib.Parallel(**parallel_kwargs)(
                joblib.delayed(_joblib_run_chunk)(
                    fn,
                    ch,
                    self._worker_threads,
                    handle,
                    state_factory,
                    cache_token,
                    driver_pid,
                )
                for ch in chunks
            )
            out = []
            for part in nested:
                out.extend(part)
            return out
        finally:
            if owned_handle:
                handle.release()

    def shutdown(self, wait: bool = True) -> None:
        try:
            if self._thread_pool is not None:
                pool = self._thread_pool
                self._thread_pool = None
                pool.shutdown(wait=wait)
        finally:
            self._release_limit()

    def __del__(self) -> None:
        try:
            self._release_limit()
        except Exception:
            pass
