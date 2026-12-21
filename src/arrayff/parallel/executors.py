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
import uuid
import weakref
from collections.abc import Callable, Iterable, Sequence
from types import TracebackType
from typing import Any

from arrayff.parallel.runtime import (
    compute_worker_slots,
    ensure_ray_initialized,
    ray_wait_ready,
    require_joblib,
    require_ray,
)
from arrayff.parallel.threads import limit_threads, thread_limit_context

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

_WORKER_SHARED_STATE: Any = None
_JOBLIB_FILE_CACHE: dict[str, Any] = {}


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
) -> None:
    global _WORKER_SHARED_STATE
    limit_threads(worker_threads, overwrite=True)
    _WORKER_SHARED_STATE = shared_state
    if user_init is not None:
        user_init(*user_initargs)


def _invoke_with_shared_state(
    fn: Callable[..., Any], item: Any
) -> Any:
    return fn(item, _WORKER_SHARED_STATE)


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
    state = _JOBLIB_FILE_CACHE.get(state_run_id)
    if state is None:
        with open(state_path, "rb") as fh:
            state = pickle.load(fh)
        _JOBLIB_FILE_CACHE.clear()
        _JOBLIB_FILE_CACHE[state_run_id] = state
    return fn(item, state)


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
        done, pending = self.wait(
            futures, return_when="FIRST_COMPLETED", timeout=timeout
        )
        if len(done) > max_returns:
            extra = done[max_returns:]
            done = done[:max_returns]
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

    def __enter__(self) -> ParallelExecutor:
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
        futs = list(futures)
        if not futs:
            return [], []
        if return_when == "ALL_COMPLETED":
            for f in futs:
                f._run()
            return futs, []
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
        del max_returns, timeout
        return self.wait(futures, return_when="FIRST_COMPLETED")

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
    """Thread-pool executor suited to GIL-releasing C/C++/I/O workloads."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        thread_limit: int | None = 1,
    ) -> None:
        self._nworkers = max(1, int(nworkers or os.cpu_count() or 1))
        self._thread_limit = thread_limit
        self._pool = cf.ThreadPoolExecutor(max_workers=self._nworkers)

    @property
    def nworkers(self) -> int:
        return self._nworkers

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
        if self._thread_limit is None:
            return self._pool.submit(fn, *args, **kwargs)
        limit = self._thread_limit

        def _wrapped() -> Any:
            with thread_limit_context(limit):
                return fn(*args, **kwargs)

        return self._pool.submit(_wrapped)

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
        if self._thread_limit is not None:
            with thread_limit_context(self._thread_limit):
                return list(self._pool.map(fn, items))
        return list(self._pool.map(fn, items))

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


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
    ) -> None:
        self._nworkers = max(1, int(nworkers or os.cpu_count() or 1))
        self._worker_threads = max(1, int(worker_threads))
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
        cs = (
            max(1, len(items) // (self._nworkers * 4))
            if chunksize is None
            else max(1, int(chunksize))
        )
        return list(self._pool.map(fn, items, chunksize=cs))

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


class JoblibExecutor(ParallelExecutor):
    """Joblib-backed executor with optional file-cached read-only state."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        worker_threads: int = 1,
        prefer: str | None = None,
        backend: str = "loky",
    ) -> None:
        require_joblib()
        self._nworkers = max(1, int(nworkers or os.cpu_count() or 1))
        self._worker_threads = max(1, int(worker_threads))
        self._prefer = prefer
        self._backend = backend

    @property
    def nworkers(self) -> int:
        return self._nworkers

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> _SerialFuture:
        return _SerialFuture(
            _joblib_call, (fn, args, kwargs, self._worker_threads), {}
        )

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
        futs = list(futures)
        if not futs:
            return [], []
        joblib = require_joblib()
        if return_when == "ALL_COMPLETED":
            pending = [f for f in futs if not f.done()]
            if pending:
                parallel_kwargs: dict[str, Any] = {"n_jobs": self._nworkers}
                if self._prefer is not None:
                    parallel_kwargs["prefer"] = self._prefer
                else:
                    parallel_kwargs["backend"] = self._backend
                results = joblib.Parallel(**parallel_kwargs)(
                    joblib.delayed(f._fn)(*f._args, **f._kwargs)
                    for f in pending
                )
                for f, res in zip(pending, results, strict=True):
                    f._value = res
                    f._done = True
            return futs, []
        first = futs[0]
        first._run()
        return [first], futs[1:]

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
        parallel_kwargs: dict[str, Any] = {
            "n_jobs": min(self._nworkers, len(items)),
        }
        if self._prefer is not None:
            parallel_kwargs["prefer"] = self._prefer
        else:
            parallel_kwargs["backend"] = self._backend
        if chunksize is not None:
            parallel_kwargs["batch_size"] = max(1, int(chunksize))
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
        del wait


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
        self._fallback_cache: dict[Any, Any] = {}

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
            remote = self._fallback_cache.get(fn)
            if remote is None:
                remote = ray.remote(
                    num_cpus=self._cpus_per_task,
                    num_gpus=self._gpus_per_task,
                )(fn)
                self._fallback_cache[fn] = remote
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
        return ray_wait_ready(futures, max_returns=max_returns, timeout=timeout)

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

    For :class:`RayExecutor`, repeated large arguments are deduplicated via
    ``ray.put`` keyed by object ``id`` while keeping strong references alive
    until all submissions complete.
    """
    rows = list(zip(*iterables, strict=True))
    if not rows:
        return []
    kw = dict(shared_kwargs or {})
    if isinstance(executor, RayExecutor):
        ray = require_ray()
        put_cache: dict[int, Any] = {}
        keepalive: list[Any] = []

        def _maybe_put(val: Any) -> Any:
            if isinstance(val, (int, float, bool, str, bytes, type(None))):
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
            executor.submit(fn, *(_maybe_put(x) for x in row), *s_args, **s_kw)
            for row in rows
        ]
        del keepalive
        return list(ray.get(refs))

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
    ``fn(item, shared_state)``; on ``"multiprocessing"`` the state is broadcast
    once via pool ``initializer`` instead of per-item pickling, on ``"joblib"``
    it is cached per worker via a single temporary pickle file, and on
    ``"ray"`` it is uploaded once via ``ray.put``.
    """
    seq = list(items)
    if not seq:
        return []
    n_workers = os.cpu_count() or 1 if workers <= 0 else int(workers)
    n_workers = min(max(1, n_workers), len(seq))
    choice = str(backend).strip().lower()

    if choice == "serial" or (n_workers <= 1 and choice != "ray"):
        if shared_state is None:
            return [fn(item) for item in seq]
        return [fn(item, shared_state) for item in seq]

    if choice == "thread":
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
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq, chunksize=chunksize)
            cs = (
                max(1, len(seq) // (n_workers * 4))
                if chunksize is None
                else max(1, int(chunksize))
            )
            return list(
                ex._pool.map(
                    _invoke_with_shared_state,
                    [fn] * len(seq),
                    seq,
                    chunksize=cs,
                )
            )

    if choice == "joblib":
        with JoblibExecutor(
            nworkers=n_workers, worker_threads=worker_threads, **kwargs
        ) as ex:
            return ex.map(
                fn, seq, chunksize=chunksize, shared_state=shared_state
            )

    if choice == "ray":
        with RayExecutor(
            nworkers=n_workers, worker_threads=worker_threads, **kwargs
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq)
            return executor_map(ex, fn, seq, shared_args=(shared_state,))

    raise ValueError(
        f"Unknown backend {backend!r}; expected one of {EXECUTOR_BACKENDS}."
    )
