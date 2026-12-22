"""Capability-driven ``executor_map`` and ``parallel_map`` dispatch helpers."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from arrayff.parallel.protocol import (
    BroadcastHandle,
    ParallelExecutor,
    resolve_broadcast,
)
from arrayff.parallel.registry import (
    EXECUTOR_BACKENDS,
    get_executor,
    normalize_backend,
    resolve_engine,
)

__all__ = ["executor_map", "parallel_map"]

_SCALAR_PASSTHROUGH = (int, float, bool, str, bytes, type(None))


def _invoke_with_broadcasts(
    fn: Callable[..., Any],
    row: tuple[Any, ...],
    shared_args: tuple[Any, ...],
    shared_kwargs: dict[str, Any],
) -> Any:
    args = (*row, *(resolve_broadcast(a) for a in shared_args))
    kw = {k: resolve_broadcast(v) for k, v in shared_kwargs.items()}
    return fn(*args, **kw)


def _invoke_with_state_factory(
    fn: Callable[..., Any],
    item: Any,
    state_handle: Any,
    state_factory: Callable[[Any], Any] | None,
) -> Any:
    raw = resolve_broadcast(state_handle)
    if state_factory is None:
        return fn(item, raw)
    # Cache per-worker derived state keyed by broadcast handle key + factory.
    cache_key = (
        state_handle.key
        if isinstance(state_handle, BroadcastHandle)
        else id(raw),
        id(state_factory),
    )
    derived = _DERIVED_STATE_CACHE.get(cache_key)
    if derived is None:
        derived = state_factory(raw)
        if len(_DERIVED_STATE_CACHE) >= 8:
            _DERIVED_STATE_CACHE.clear()
        _DERIVED_STATE_CACHE[cache_key] = derived
    return fn(item, derived)


_DERIVED_STATE_CACHE: dict[tuple[Any, int], Any] = {}


def _after_fork_derived_cache() -> None:
    _DERIVED_STATE_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_derived_cache)


def executor_map(
    executor: ParallelExecutor,
    fn: Callable[..., Any],
    *iterables: Iterable[Any],
    shared_args: tuple[Any, ...] = (),
    shared_kwargs: dict[str, Any] | None = None,
) -> list[Any]:
    """Map ``fn`` across ``iterables`` using ``executor``.

    When ``executor.capabilities.supports_dynamic_scatter`` is True, non-scalar
    ``shared_args`` and ``shared_kwargs`` are deduplicated by object ``id`` and
    staged once via :meth:`ParallelExecutor.scatter`, then automatically
    released once all results are gathered.
    """
    rows = list(zip(*iterables, strict=True))
    if not rows:
        return []
    kw = dict(shared_kwargs or {})
    if len(iterables) == 1 and not shared_args and not kw:
        return executor.map(fn, [row[0] for row in rows])

    if not shared_args and not kw:
        return executor.map(fn, *zip(*rows, strict=True))

    caps = executor.capabilities
    use_scatter = caps.supports_dynamic_scatter and (
        caps.is_distributed or caps.supports_shared_memory
    )
    if not use_scatter:
        futs = [executor.submit(fn, *row, *shared_args, **kw) for row in rows]
        return [executor.get(f) for f in futs]

    scatter_cache: dict[int, BroadcastHandle[Any]] = {}
    keepalive: list[Any] = []
    owned: list[BroadcastHandle[Any]] = []

    def _maybe_scatter(val: Any) -> Any:
        if isinstance(val, _SCALAR_PASSTHROUGH):
            return val
        if isinstance(val, BroadcastHandle):
            return val
        vid = id(val)
        handle = scatter_cache.get(vid)
        if handle is None:
            handle = executor.scatter(val, broadcast=True)
            scatter_cache[vid] = handle
            keepalive.append(val)
            owned.append(handle)
        return handle

    try:
        s_args = tuple(_maybe_scatter(a) for a in shared_args)
        s_kw = {k: _maybe_scatter(v) for k, v in kw.items()}
        if caps.is_distributed:
            # Ray/Dask natively unwrap top-level BroadcastHandles in submit().
            futs = [executor.submit(fn, *row, *s_args, **s_kw) for row in rows]
        else:
            futs = [
                executor.submit(_invoke_with_broadcasts, fn, row, s_args, s_kw)
                for row in rows
            ]
        return [executor.get(f) for f in futs]
    finally:
        keepalive.clear()
        for handle in owned:
            handle.release()


def parallel_map(
    fn: Callable[..., Any],
    items: Sequence[Any] | Iterable[Any],
    *,
    backend: str = "multiprocessing",
    workers: int = 1,
    shared_state: Any = None,
    state_factory: Callable[[Any], Any] | None = None,
    initializer: Callable[..., Any] | None = None,
    initargs: tuple[Any, ...] = (),
    chunksize: int | None = None,
    worker_threads: int | None = 1,
    mp_context: str | None = None,
    **kwargs: Any,
) -> list[Any]:
    """Apply ``fn`` across ``items`` using the selected backend.

    When ``shared_state`` is provided, ``fn`` is called as
    ``fn(item, state)`` where ``state`` is ``shared_state`` (or
    ``state_factory(shared_state)`` built once per worker when
    ``state_factory`` is given). On ``"multiprocessing"`` state is broadcast
    once via pool ``initializer``; on ``"joblib"`` it is passed in-memory for
    threads or cached once per worker via a temporary file for processes; on
    ``"ray"`` / ``"dask"`` / ``"dask-mpi"`` it is scattered once via
    :meth:`ParallelExecutor.scatter`; on ``"mpi"`` it is broadcast via
    ``comm.bcast`` / ``initializer``.

    Args:
        fn: Callable applied to each item.
        items: Input items.
        backend: One of ``"auto"``, ``"serial"``, ``"thread"``,
            ``"multiprocessing"`` (alias ``"process"``), ``"joblib"``,
            ``"ray"``, ``"dask"``, ``"dask-mpi"``, ``"mpi"``.
        workers: Worker count (``<= 0`` uses ``os.cpu_count()``).
        shared_state: Optional read-only state broadcast once per worker.
        state_factory: Optional ``state_factory(shared_state) -> derived``
            executed once per worker to build non-picklable or expensive
            indices (e.g. ``MICKDTree``, CSR adjacency, calculators).
        initializer: Optional worker initialization callable.
        initargs: Positional arguments for ``initializer``.
        chunksize: Optional batch chunk size.
        worker_threads: BLAS/OpenMP/Torch thread budget per worker. Pass
            ``None`` on ``"thread"`` for pure I/O workloads that should not
            touch BLAS thread limits.
        mp_context: Multiprocessing start method (e.g. ``"spawn"``,
            ``"forkserver"``).
        **kwargs: Backend-specific options forwarded to the executor.
    """
    choice = normalize_backend(backend)
    if choice == "auto":
        choice = resolve_engine(
            "auto",
            workers,
            default_backend="multiprocessing",
            prefer_ray_in_auto=bool(kwargs.pop("prefer_ray_in_auto", False)),
        )
    if choice not in EXECUTOR_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of "
            f"{('auto', *EXECUTOR_BACKENDS)}."
        )
    seq = list(items)
    if not seq:
        return []
    n_workers = os.cpu_count() or 1 if workers <= 0 else int(workers)
    n_workers = min(max(1, n_workers), len(seq))
    is_dist = choice in ("ray", "dask", "dask-mpi", "mpi")

    if choice == "serial" or (n_workers <= 1 and not is_dist):
        from arrayff.parallel.backends import local as _local

        if initializer is not None:
            initializer(*initargs)
        if shared_state is None:
            return [fn(item) for item in seq]
        eff_state = (
            state_factory(shared_state)
            if state_factory is not None
            else shared_state
        )
        prev = _local._WORKER_SHARED_STATE
        _local._WORKER_SHARED_STATE = eff_state
        try:
            return [fn(item, eff_state) for item in seq]
        finally:
            _local._WORKER_SHARED_STATE = prev

    if choice == "thread":
        from arrayff.parallel.backends.local import ThreadExecutor

        if initializer is not None:
            initializer(*initargs)
        eff_state = (
            state_factory(shared_state)
            if (shared_state is not None and state_factory is not None)
            else shared_state
        )
        with ThreadExecutor(
            nworkers=n_workers, thread_limit=worker_threads
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq)
            return ex.map(lambda x: fn(x, eff_state), seq)

    eff_threads = 1 if worker_threads is None else max(1, int(worker_threads))

    if choice == "multiprocessing":
        from arrayff.parallel.backends.local import ProcessExecutor

        with ProcessExecutor(
            nworkers=n_workers,
            worker_threads=eff_threads,
            shared_state=shared_state,
            state_factory=state_factory,
            initializer=initializer,
            initargs=initargs,
            mp_context=mp_context,
            _worker_fn=fn if shared_state is not None else None,
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq, chunksize=chunksize)
            return ex.map_shared(fn, seq, chunksize=chunksize)

    if choice == "joblib":
        from arrayff.parallel.backends.joblib import JoblibExecutor

        with JoblibExecutor(
            nworkers=n_workers,
            worker_threads=eff_threads,
            initializer=initializer,
            initargs=initargs,
            **kwargs,
        ) as ex:
            return ex.map(
                fn,
                seq,
                chunksize=chunksize,
                shared_state=shared_state,
                state_factory=state_factory,
            )

    if choice == "mpi":
        from arrayff.parallel.backends.mpi import MPIExecutor

        with MPIExecutor(
            nworkers=n_workers,
            worker_threads=eff_threads,
            shared_state=shared_state,
            state_factory=state_factory,
            initializer=initializer,
            initargs=initargs,
            **kwargs,
        ) as ex:
            if not ex.is_driver:
                return []
            if shared_state is None:
                return ex.map(fn, seq, chunksize=chunksize)
            return ex.map_shared(fn, seq, chunksize=chunksize)

    with get_executor(
        choice,
        nworkers=n_workers,
        worker_threads=eff_threads,
        **kwargs,
    ) as ex:
        if shared_state is None:
            return ex.map(fn, seq, chunksize=chunksize)
        if state_factory is None:
            return executor_map(ex, fn, seq, shared_args=(shared_state,))
        handle = ex.scatter(shared_state, broadcast=True)
        try:
            futs = [
                ex.submit(
                    _invoke_with_state_factory,
                    fn,
                    item,
                    handle,
                    state_factory,
                )
                for item in seq
            ]
            return [ex.get(f) for f in futs]
        finally:
            handle.release()
