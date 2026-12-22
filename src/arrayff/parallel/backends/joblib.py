"""Joblib-backed parallel executor."""

from __future__ import annotations

import concurrent.futures as cf
import os
import pickle
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from arrayff.parallel.backends.local import (
    _auto_chunksize,
    _has_broadcast_handle,
    _invoke_resolving_broadcasts,
    _resolve_nworkers,
)
from arrayff.parallel.protocol import (
    BroadcastHandle,
    ExecutorCapabilities,
    ParallelExecutor,
    _validate_return_when,
)
from arrayff.parallel.registry import mark_worker_process, require_joblib
from arrayff.parallel.threads import (
    _acquire_process_thread_limit,
    _release_process_thread_limit,
    limit_threads,
)

__all__ = ["JoblibExecutor"]

_JOBLIB_CACHE_LOCK = threading.Lock()
_JOBLIB_FILE_CACHE: dict[str, Any] = {}
_JOBLIB_INIT_DONE: set[str] = set()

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
) -> None:
    mark_worker_process(True)
    limit_threads(worker_threads, overwrite=True)
    if user_init is not None:
        user_init(*user_initargs)


def _joblib_run_item(
    fn: Callable[..., Any],
    row: tuple[Any, ...],
    worker_threads: int,
    state_run_id: str | None,
    state_path: str | None,
    state_factory: Callable[[Any], Any] | None,
) -> Any:
    mark_worker_process(True)
    limit_threads(worker_threads, overwrite=True)
    if state_run_id is None or state_path is None:
        return fn(*row)
    with _JOBLIB_CACHE_LOCK:
        state = _JOBLIB_FILE_CACHE.get(state_run_id)
    if state is None:
        with open(state_path, "rb") as fh:
            loaded = pickle.load(fh)
        if state_factory is not None:
            loaded = state_factory(loaded)
        with _JOBLIB_CACHE_LOCK:
            _JOBLIB_FILE_CACHE.clear()
            _JOBLIB_FILE_CACHE[state_run_id] = loaded
            state = loaded
    return fn(*row, state)


def _joblib_run_item_inmem(
    fn: Callable[..., Any],
    row: tuple[Any, ...],
    shared_state: Any,
) -> Any:
    return fn(*row, shared_state)


def _joblib_call(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    worker_threads: int,
    init_token: str | None,
    user_init: Callable[..., Any] | None,
    user_initargs: tuple[Any, ...],
) -> Any:
    mark_worker_process(True)
    limit_threads(worker_threads, overwrite=True)
    if init_token is not None and user_init is not None:
        with _JOBLIB_CACHE_LOCK:
            need_init = init_token not in _JOBLIB_INIT_DONE
            if need_init:
                _JOBLIB_INIT_DONE.add(init_token)
        if need_init:
            user_init(*user_initargs)
    if _has_broadcast_handle(args, kwargs):
        return _invoke_resolving_broadcasts(fn, args, kwargs)
    return fn(*args, **kwargs)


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
        require_joblib()
        from joblib.executor import get_memmapping_executor

        return get_memmapping_executor(self._nworkers)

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
        return BroadcastHandle.from_file(value)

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
        if not self._is_threaded and self._initializer is not None:
            parallel_kwargs["initializer"] = _joblib_init_worker
            parallel_kwargs["initargs"] = (
                self._worker_threads,
                self._initializer,
                self._initargs,
            )
        if chunksize is not None:
            parallel_kwargs["batch_size"] = max(1, int(chunksize))
        else:
            parallel_kwargs["batch_size"] = _auto_chunksize(
                len(rows), n_jobs, None
            )

        if self._is_threaded:
            if shared_state is None:
                return list(
                    joblib.Parallel(**parallel_kwargs)(
                        joblib.delayed(fn)(*row) for row in rows
                    )
                )
            eff_state = (
                state_factory(shared_state)
                if state_factory is not None
                else shared_state
            )
            return list(
                joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_item_inmem)(fn, row, eff_state)
                    for row in rows
                )
            )

        if shared_state is None:
            return list(
                joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_item)(
                        fn, row, self._worker_threads, None, None, None
                    )
                    for row in rows
                )
            )
        run_id = uuid.uuid4().hex
        fd, state_path = tempfile.mkstemp(prefix="arrayff_joblib_", suffix=".p")
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(shared_state, fh, protocol=pickle.HIGHEST_PROTOCOL)
            return list(
                joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_item)(
                        fn,
                        row,
                        self._worker_threads,
                        run_id,
                        state_path,
                        state_factory,
                    )
                    for row in rows
                )
            )
        finally:
            try:
                os.unlink(state_path)
            except OSError:
                pass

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
