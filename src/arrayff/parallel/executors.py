"""Unified Future-based parallel executors and ``parallel_map`` helpers.

Supports five backends under one interface:
``"serial"``, ``"thread"``, ``"multiprocessing"`` (default), ``"joblib"``
and optional ``"ray"``.
"""

from __future__ import annotations

import abc
import concurrent.futures as cf
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from types import TracebackType
from typing import Any, Self

from arrayff.parallel.runtime import (
    compute_worker_slots,
    ensure_ray_initialized,
    ray_wait_ready,
    require_joblib,
    require_ray,
)
from arrayff.parallel.threads import (
    _acquire_process_thread_limit,
    _release_process_thread_limit,
    limit_threads,
)

__all__ = [
    "EXECUTOR_BACKENDS",
    "JoblibExecutor",
    "ParallelExecutor",
    "ProcessExecutor",
    "RayExecutor",
    "SerialExecutor",
    "ThreadExecutor",
    "executor_map",
    "get_executor",
    "get_worker_state",
    "parallel_map",
]

EXECUTOR_BACKENDS: tuple[str, ...] = (
    "serial",
    "thread",
    "multiprocessing",
    "joblib",
    "ray",
)

_VALID_RETURN_WHEN = ("FIRST_COMPLETED", "ALL_COMPLETED")
_MAX_AUTO_CHUNKSIZE = 64
_FALLBACK_CACHE_LIMIT = 256

_WORKER_SHARED_STATE: Any = None
_WORKER_FN: Callable[..., Any] | None = None
_JOBLIB_CACHE_LOCK = threading.Lock()
_JOBLIB_FILE_CACHE: dict[str, Any] = {}


def _resolve_nworkers(nworkers: int | None) -> int:
    if nworkers is None or int(nworkers) <= 0:
        return max(1, os.cpu_count() or 1)
    return int(nworkers)


def _auto_chunksize(n_items: int, n_workers: int, chunksize: int | None) -> int:
    if chunksize is not None:
        return max(1, int(chunksize))
    return min(_MAX_AUTO_CHUNKSIZE, max(1, n_items // max(1, n_workers * 4)))


def _validate_return_when(return_when: str) -> str:
    if return_when not in _VALID_RETURN_WHEN:
        raise ValueError(
            f"Unknown return_when={return_when!r}; expected one of "
            f"{_VALID_RETURN_WHEN}."
        )
    return return_when


def get_worker_state() -> Any:
    """Return the read-only ``shared_state`` broadcast to this worker."""
    return _WORKER_SHARED_STATE


def _default_mp_context_name() -> str:
    """Prefer ``forkserver`` on Linux (fast & thread-safe), ``spawn`` else."""
    if sys.platform.startswith("linux"):
        return "forkserver"
    return "spawn"


def _process_worker_init(
    worker_threads: int,
    shared_state: Any,
    user_init: Callable[..., Any] | None,
    user_initargs: tuple[Any, ...],
    worker_fn: Callable[..., Any] | None = None,
) -> None:
    global _WORKER_SHARED_STATE, _WORKER_FN
    limit_threads(worker_threads, overwrite=True)
    _WORKER_SHARED_STATE = shared_state
    _WORKER_FN = worker_fn
    if user_init is not None:
        user_init(*user_initargs)


def _invoke_with_shared_state(
    fn: Callable[..., Any], item: Any
) -> Any:
    return fn(item, _WORKER_SHARED_STATE)


def _invoke_bound_shared(item: Any) -> Any:
    assert _WORKER_FN is not None
    return _WORKER_FN(item, _WORKER_SHARED_STATE)


def _invoke_shared_chunk(
    fn: Callable[..., Any], chunk: list[Any]
) -> list[Any]:
    state = _WORKER_SHARED_STATE
    return [fn(item, state) for item in chunk]


def _joblib_run_item(
    fn: Callable[..., Any],
    item: Any,
    worker_threads: int,
    state_run_id: str | None,
    state_path: str | None,
) -> Any:
    limit_threads(worker_threads, overwrite=True)
    if state_run_id is None or state_path is None:
        return fn(item)
    with _JOBLIB_CACHE_LOCK:
        state = _JOBLIB_FILE_CACHE.get(state_run_id)
    if state is None:
        with open(state_path, "rb") as fh:
            loaded = pickle.load(fh)
        with _JOBLIB_CACHE_LOCK:
            _JOBLIB_FILE_CACHE.clear()
            _JOBLIB_FILE_CACHE[state_run_id] = loaded
            state = loaded
    return fn(item, state)


def _joblib_run_item_inmem(
    fn: Callable[..., Any],
    item: Any,
    shared_state: Any,
) -> Any:
    return fn(item, shared_state)


def _joblib_call(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    worker_threads: int,
) -> Any:
    limit_threads(worker_threads, overwrite=True)
    return fn(*args, **kwargs)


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


class ParallelExecutor(abc.ABC):
    """Abstract base class for uniform multi-backend parallel execution."""

    @property
    @abc.abstractmethod
    def nworkers(self) -> int:
        """Maximum concurrency of this executor."""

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

    def map(
        self,
        fn: Callable[..., Any],
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        """Apply ``fn`` to every element of ``iterable`` preserving order."""
        del chunksize
        items = list(iterable)
        if not items:
            return []
        futs = [self.submit(fn, item) for item in items]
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


class SerialExecutor(ParallelExecutor):
    """Zero-overhead in-process executor with lazy futures and early stop."""

    @property
    def nworkers(self) -> int:
        return 1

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
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        del chunksize
        return [fn(item) for item in iterable]

    def shutdown(self, wait: bool = True) -> None:
        del wait


class ThreadExecutor(ParallelExecutor):
    """Thread-pool executor suited to GIL-releasing C/C++/I/O workloads.

    Applies ``thread_limit`` once across the executor's lifetime via a
    reference-counted process guard rather than per-task ``threadpoolctl``
    scanning, avoiding both per-task overhead and concurrent BLAS limit races.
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

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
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
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        del chunksize
        items = list(iterable)
        if not items:
            return []
        return list(self._pool.map(fn, items))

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
                initializer,
                tuple(initargs),
                _worker_fn,
            ),
        )

    @property
    def nworkers(self) -> int:
        return self._nworkers

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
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
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        items = list(iterable)
        if not items:
            return []
        cs = _auto_chunksize(len(items), self._nworkers, chunksize)
        return list(self._pool.map(fn, items, chunksize=cs))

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


class JoblibExecutor(ParallelExecutor):
    """Joblib-backed executor with real concurrent futures and cached state.

    Uses a reusable ``loky`` process pool (or ``ThreadPoolExecutor`` when
    ``prefer="threads"`` / ``backend="threading"``) for ``submit`` / ``wait``
    and keeps a reusable ``joblib.Parallel`` context across ``map`` calls.
    """

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        worker_threads: int = 1,
        prefer: str | None = None,
        backend: str = "loky",
    ) -> None:
        require_joblib()
        self._nworkers = _resolve_nworkers(nworkers)
        self._worker_threads = max(1, int(worker_threads))
        self._prefer = prefer
        self._backend = backend
        self._is_threaded = prefer == "threads" or (
            prefer is None and backend == "threading"
        )
        self._thread_pool: cf.ThreadPoolExecutor | None = None
        self._limit_held = False
        self._parallel: Any = None
        if self._is_threaded:
            _acquire_process_thread_limit(self._worker_threads)
            self._limit_held = True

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

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
        pool = self._get_submit_pool()
        if self._is_threaded:
            return pool.submit(fn, *args, **kwargs)
        return pool.submit(_joblib_call, fn, args, kwargs, self._worker_threads)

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
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
        shared_state: Any = None,
    ) -> list[Any]:
        items = list(iterable)
        if not items:
            return []
        joblib = require_joblib()
        n_jobs = min(self._nworkers, len(items))
        parallel_kwargs: dict[str, Any] = {"n_jobs": n_jobs}
        if self._prefer is not None:
            parallel_kwargs["prefer"] = self._prefer
        else:
            parallel_kwargs["backend"] = self._backend
        if chunksize is not None:
            parallel_kwargs["batch_size"] = max(1, int(chunksize))
        else:
            parallel_kwargs["batch_size"] = _auto_chunksize(
                len(items), n_jobs, None
            )
        if self._is_threaded:
            if shared_state is None:
                return list(
                    joblib.Parallel(**parallel_kwargs)(
                        joblib.delayed(fn)(item) for item in items
                    )
                )
            return list(
                joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_item_inmem)(
                        fn, item, shared_state
                    )
                    for item in items
                )
            )
        if shared_state is None:
            return list(
                joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(_joblib_run_item)(
                        fn, item, self._worker_threads, None, None
                    )
                    for item in items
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
                        fn, item, self._worker_threads, run_id, state_path
                    )
                    for item in items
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
        total_cpus = int(cluster.get("CPU", os.cpu_count() or 1))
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
        return self._get_remote(fn).remote(*args, **kwargs)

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
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        del chunksize
        items = list(iterable)
        if not items:
            return []
        ray = require_ray()
        refs = [self.submit(fn, item) for item in items]
        return list(ray.get(refs))

    def shutdown(self, wait: bool = True) -> None:
        del wait
        if self._owns_ray:
            ray = require_ray()
            if ray.is_initialized():
                ray.shutdown()
            self._owns_ray = False


def get_executor(
    backend: str = "multiprocessing",
    *,
    nworkers: int | None = None,
    **kwargs: Any,
) -> ParallelExecutor:
    """Instantiate a :class:`ParallelExecutor` for ``backend``.

    Args:
        backend: One of ``"serial"``, ``"thread"``, ``"multiprocessing"``,
            ``"joblib"``, ``"ray"``.
        nworkers: Worker count (``None`` or ``<= 0`` uses available CPUs;
            ``1`` returns :class:`SerialExecutor` unless ``backend="ray"``).
        **kwargs: Forwarded to the concrete executor constructor.
    """
    choice = str(backend).strip().lower()
    if choice not in EXECUTOR_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of {EXECUTOR_BACKENDS}."
        )
    if choice == "serial":
        return SerialExecutor()
    if nworkers == 1 and choice != "ray":
        return SerialExecutor()
    if choice == "thread":
        return ThreadExecutor(nworkers=nworkers, **kwargs)
    if choice == "multiprocessing":
        return ProcessExecutor(nworkers=nworkers, **kwargs)
    if choice == "joblib":
        return JoblibExecutor(nworkers=nworkers, **kwargs)
    return RayExecutor(nworkers=nworkers, **kwargs)


def executor_map(
    executor: ParallelExecutor,
    fn: Callable[..., Any],
    *iterables: Iterable[Any],
    shared_args: tuple[Any, ...] = (),
    shared_kwargs: dict[str, Any] | None = None,
) -> list[Any]:
    """Map ``fn`` across ``iterables`` using ``executor``.

    For :class:`RayExecutor`, ``shared_args`` and ``shared_kwargs`` are
    deduplicated via ``ray.put`` keyed by object ``id`` while keeping strong
    references alive until all submissions complete (existing ``ObjectRef``
    handles are passed through unchanged).
    """
    rows = list(zip(*iterables, strict=True))
    if not rows:
        return []
    kw = dict(shared_kwargs or {})
    if isinstance(executor, RayExecutor):
        ray = require_ray()
        obj_ref_type = getattr(ray, "ObjectRef", ())
        put_cache: dict[int, Any] = {}
        keepalive: list[Any] = []

        def _maybe_put(val: Any) -> Any:
            if isinstance(val, (int, float, bool, str, bytes, type(None))):
                return val
            if obj_ref_type and isinstance(val, obj_ref_type):
                return val
            vid = id(val)
            ref = put_cache.get(vid)
            if ref is None:
                ref = ray.put(val)
                put_cache[vid] = ref
                keepalive.append(val)
            return ref

        s_args = tuple(_maybe_put(a) for a in shared_args)
        s_kw = {k: _maybe_put(v) for k, v in kw.items()}
        refs = [
            executor.submit(fn, *row, *s_args, **s_kw)
            for row in rows
        ]
        del keepalive
        return list(ray.get(refs))

    if len(iterables) == 1 and not shared_args and not kw:
        return executor.map(fn, [row[0] for row in rows])

    futs = [executor.submit(fn, *row, *shared_args, **kw) for row in rows]
    return [executor.get(f) for f in futs]


def parallel_map(
    fn: Callable[..., Any],
    items: Sequence[Any] | Iterable[Any],
    *,
    backend: str = "multiprocessing",
    workers: int = 1,
    shared_state: Any = None,
    initializer: Callable[..., Any] | None = None,
    initargs: tuple[Any, ...] = (),
    chunksize: int | None = None,
    worker_threads: int = 1,
    mp_context: str | None = None,
    **kwargs: Any,
) -> list[Any]:
    """Apply ``fn`` across ``items`` using the selected backend.

    When ``shared_state`` is provided, ``fn`` is called as
    ``fn(item, shared_state)``; on ``"multiprocessing"`` both ``fn`` and the
    state are broadcast once via pool ``initializer`` instead of per-item
    pickling, on ``"joblib"`` it is passed in-memory for threads or cached per
    worker via one temporary pickle file for processes, and on ``"ray"`` it is
    uploaded once via ``ray.put``.
    """
    choice = str(backend).strip().lower()
    if choice not in EXECUTOR_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of {EXECUTOR_BACKENDS}."
        )
    seq = list(items)
    if not seq:
        return []
    n_workers = os.cpu_count() or 1 if workers <= 0 else int(workers)
    n_workers = min(max(1, n_workers), len(seq))

    if choice == "serial" or (n_workers <= 1 and choice != "ray"):
        global _WORKER_SHARED_STATE
        if initializer is not None:
            initializer(*initargs)
        if shared_state is None:
            return [fn(item) for item in seq]
        prev = _WORKER_SHARED_STATE
        _WORKER_SHARED_STATE = shared_state
        try:
            return [fn(item, shared_state) for item in seq]
        finally:
            _WORKER_SHARED_STATE = prev

    if choice == "thread":
        if initializer is not None:
            initializer(*initargs)
        with ThreadExecutor(
            nworkers=n_workers, thread_limit=worker_threads
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq)
            return ex.map(lambda x: fn(x, shared_state), seq)

    if choice == "multiprocessing":
        with ProcessExecutor(
            nworkers=n_workers,
            worker_threads=worker_threads,
            shared_state=shared_state,
            initializer=initializer,
            initargs=initargs,
            mp_context=mp_context,
            _worker_fn=fn if shared_state is not None else None,
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq, chunksize=chunksize)
            return ex.map_shared(fn, seq, chunksize=chunksize)

    if choice == "joblib":
        with JoblibExecutor(
            nworkers=n_workers, worker_threads=worker_threads, **kwargs
        ) as ex:
            return ex.map(
                fn, seq, chunksize=chunksize, shared_state=shared_state
            )

    with RayExecutor(
        nworkers=n_workers, worker_threads=worker_threads, **kwargs
    ) as ex:
        if shared_state is None:
            return ex.map(fn, seq)
        return executor_map(ex, fn, seq, shared_args=(shared_state,))
