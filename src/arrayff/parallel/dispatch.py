"""Capability-driven ``executor_map`` and ``parallel_map`` dispatch helpers."""

from __future__ import annotations

import os
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from arrayff.parallel.protocol import (
    BroadcastHandle,
    ParallelExecutor,
    resolve_broadcast,
)
from arrayff.parallel.registry import (
    EXECUTOR_BACKENDS,
    detect_available_cpus,
    get_executor,
    normalize_backend,
    resolve_engine,
)

__all__ = ["executor_map", "parallel_map"]

_SCALAR_PASSTHROUGH = (int, float, bool, str, bytes, type(None))
_MAX_AUTO_CHUNK = 64
_MISSING = object()


def _invoke_with_broadcasts(
    fn: Callable[..., Any],
    row: tuple[Any, ...],
    shared_args: tuple[Any, ...],
    shared_kwargs: dict[str, Any],
) -> Any:
    args = (*row, *(resolve_broadcast(a) for a in shared_args))
    kw = {k: resolve_broadcast(v) for k, v in shared_kwargs.items()}
    return fn(*args, **kw)


def _invoke_chunk(
    fn: Callable[..., Any],
    rows: list[tuple[Any, ...]],
) -> list[Any]:
    return [fn(*row) for row in rows]


def _invoke_chunk_broadcasts(
    fn: Callable[..., Any],
    rows: list[tuple[Any, ...]],
    shared_args: tuple[Any, ...],
    shared_kwargs: dict[str, Any],
) -> list[Any]:
    s_args = tuple(resolve_broadcast(a) for a in shared_args)
    s_kw = {k: resolve_broadcast(v) for k, v in shared_kwargs.items()}
    return [fn(*row, *s_args, **s_kw) for row in rows]


def _invoke_chunk_broadcasts_flat(
    fn: Callable[..., Any],
    rows: list[tuple[Any, ...]],
    n_sargs: int,
    kw_names: tuple[str, ...],
    *flat_shared: Any,
) -> list[Any]:
    s_args = tuple(resolve_broadcast(a) for a in flat_shared[:n_sargs])
    s_kw = {
        k: resolve_broadcast(v)
        for k, v in zip(kw_names, flat_shared[n_sargs:], strict=True)
    }
    return [fn(*row, *s_args, **s_kw) for row in rows]


def _invoke_with_state_factory(
    fn: Callable[..., Any],
    item: Any,
    state_handle: Any,
    state_factory: Callable[[Any], Any] | None,
    cache_token: str | None = None,
) -> Any:
    raw = resolve_broadcast(state_handle)
    if state_factory is None:
        return fn(item, raw)
    cache_key: Any = (
        cache_token
        if cache_token is not None
        else (
            state_handle.key
            if isinstance(state_handle, BroadcastHandle)
            else id(raw),
            id(state_factory),
        )
    )
    with _DERIVED_STATE_LOCK:
        derived = _DERIVED_STATE_CACHE.get(cache_key, _MISSING)
        if derived is not _MISSING:
            _DERIVED_STATE_CACHE.move_to_end(cache_key)
            return fn(item, derived)
    derived = state_factory(raw)
    with _DERIVED_STATE_LOCK:
        _DERIVED_STATE_CACHE[cache_key] = derived
        _DERIVED_STATE_CACHE.move_to_end(cache_key)
        while len(_DERIVED_STATE_CACHE) > _DERIVED_STATE_MAX:
            _DERIVED_STATE_CACHE.popitem(last=False)
    return fn(item, derived)


def _invoke_chunk_state_factory(
    fn: Callable[..., Any],
    chunk: list[Any],
    state_handle: Any,
    state_factory: Callable[[Any], Any] | None,
    cache_token: str | None = None,
) -> list[Any]:
    raw = resolve_broadcast(state_handle)
    if state_factory is None:
        return [fn(item, raw) for item in chunk]
    cache_key: Any = (
        cache_token
        if cache_token is not None
        else (
            state_handle.key
            if isinstance(state_handle, BroadcastHandle)
            else id(raw),
            id(state_factory),
        )
    )
    with _DERIVED_STATE_LOCK:
        derived = _DERIVED_STATE_CACHE.get(cache_key, _MISSING)
        if derived is not _MISSING:
            _DERIVED_STATE_CACHE.move_to_end(cache_key)
    if derived is _MISSING:
        derived = state_factory(raw)
        with _DERIVED_STATE_LOCK:
            _DERIVED_STATE_CACHE[cache_key] = derived
            _DERIVED_STATE_CACHE.move_to_end(cache_key)
            while len(_DERIVED_STATE_CACHE) > _DERIVED_STATE_MAX:
                _DERIVED_STATE_CACHE.popitem(last=False)
    return [fn(item, derived) for item in chunk]


_DERIVED_STATE_LOCK = threading.Lock()
_DERIVED_STATE_CACHE: OrderedDict[Any, Any] = OrderedDict()
_DERIVED_STATE_MAX = 16


def _after_fork_derived_cache() -> None:
    with _DERIVED_STATE_LOCK:
        _DERIVED_STATE_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_derived_cache)


def _resolve_dispatch_chunksize(
    n_items: int, n_workers: int, chunksize: int | None
) -> int:
    if chunksize is not None:
        return max(1, int(chunksize))
    if n_items <= max(1, n_workers) * 4:
        return 1
    return min(_MAX_AUTO_CHUNK, max(1, n_items // max(1, n_workers * 4)))


def executor_map(
    executor: ParallelExecutor,
    fn: Callable[..., Any],
    *iterables: Iterable[Any],
    shared_args: tuple[Any, ...] = (),
    shared_kwargs: dict[str, Any] | None = None,
    chunksize: int | None = None,
) -> list[Any]:
    """Map ``fn`` across ``iterables`` using ``executor``.

    When ``executor.capabilities.supports_dynamic_scatter`` is True, non-scalar
    ``shared_args`` and ``shared_kwargs`` are deduplicated by object ``id`` and
    staged once via :meth:`ParallelExecutor.scatter`, then automatically
    released once all results are gathered. Large fine-grained batches are
    automatically chunked unless ``chunksize=1`` is specified.
    """
    rows = list(zip(*iterables, strict=True))
    if not rows:
        return []
    kw = dict(shared_kwargs or {})
    if len(iterables) == 1 and not shared_args and not kw:
        return executor.map(
            fn, [row[0] for row in rows], chunksize=chunksize
        )

    if not shared_args and not kw:
        return executor.map(
            fn, *zip(*rows, strict=True), chunksize=chunksize
        )

    caps = executor.capabilities
    cs = _resolve_dispatch_chunksize(len(rows), executor.nworkers, chunksize)
    use_scatter = caps.supports_dynamic_scatter and (
        caps.is_distributed or caps.supports_shared_memory
    )
    if not use_scatter:
        if cs > 1:
            chunks = [rows[i : i + cs] for i in range(0, len(rows), cs)]
            futs = [
                executor.submit(
                    _invoke_chunk_broadcasts, fn, ch, shared_args, kw
                )
                for ch in chunks
            ]
            out: list[Any] = []
            for f in futs:
                out.extend(executor.get(f))
            return out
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

    futs: list[Any] = []
    try:
        s_args = tuple(_maybe_scatter(a) for a in shared_args)
        s_kw = {k: _maybe_scatter(v) for k, v in kw.items()}
        if cs > 1:
            chunks = [rows[i : i + cs] for i in range(0, len(rows), cs)]
            if caps.is_distributed:
                # Flatten BroadcastHandles to top-level args so Ray/Dask
                # submit() unwraps them into native ObjectRef/Future handles.
                kw_names = tuple(s_kw.keys())
                flat_shared = (*s_args, *(s_kw[k] for k in kw_names))
                futs = [
                    executor.submit(
                        _invoke_chunk_broadcasts_flat,
                        fn,
                        ch,
                        len(s_args),
                        kw_names,
                        *flat_shared,
                    )
                    for ch in chunks
                ]
            else:
                futs = [
                    executor.submit(
                        _invoke_chunk_broadcasts, fn, ch, s_args, s_kw
                    )
                    for ch in chunks
                ]
            out = []
            for f in futs:
                out.extend(executor.get(f))
            return out
        if caps.is_distributed:
            # Ray/Dask natively unwrap top-level BroadcastHandles in submit().
            futs = [executor.submit(fn, *row, *s_args, **s_kw) for row in rows]
        else:
            futs = [
                executor.submit(_invoke_with_broadcasts, fn, row, s_args, s_kw)
                for row in rows
            ]
        return [executor.get(f) for f in futs]
    except BaseException:
        for f in futs:
            try:
                executor.cancel(f)
            except Exception:
                pass
        raise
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
    prefer_ray = bool(kwargs.pop("prefer_ray_in_auto", False))
    prefer_mpi = bool(kwargs.pop("prefer_mpi_in_auto", False))
    if choice == "auto":
        choice = resolve_engine(
            "auto",
            workers,
            default_backend="multiprocessing",
            prefer_ray_in_auto=prefer_ray,
            prefer_mpi_in_auto=prefer_mpi,
        )
    if choice not in EXECUTOR_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of "
            f"{('auto', *EXECUTOR_BACKENDS)}."
        )
    seq = list(items)
    is_dist = choice in ("ray", "dask", "dask-mpi", "mpi")
    if choice == "mpi":
        from arrayff.parallel.backends.mpi import MPIExecutor

        eff_threads = (
            1 if worker_threads is None else max(1, int(worker_threads))
        )
        req_mpi = None if workers <= 0 else int(workers)
        with MPIExecutor(
            nworkers=req_mpi,
            worker_threads=eff_threads,
            shared_state=shared_state,
            state_factory=state_factory,
            initializer=initializer,
            initargs=initargs,
            **kwargs,
        ) as ex:
            if not ex.is_driver or not seq:
                return []
            if shared_state is None:
                return ex.map(fn, seq, chunksize=chunksize)
            return ex.map_shared(fn, seq, chunksize=chunksize)

    if not seq:
        return []
    n_workers = detect_available_cpus() if workers <= 0 else int(workers)
    if not is_dist:
        n_workers = min(max(1, n_workers), len(seq))
    else:
        n_workers = 0 if workers <= 0 else max(1, int(workers))

    if choice == "serial" or (n_workers <= 1 and not is_dist):
        from arrayff.parallel.backends import local as _local

        if initializer is not None:
            initializer(*initargs)
        if shared_state is None:
            return [fn(item) for item in seq]
        raw_state = resolve_broadcast(shared_state)
        eff_state = (
            state_factory(raw_state)
            if state_factory is not None
            else raw_state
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
        raw_state = (
            resolve_broadcast(shared_state)
            if shared_state is not None
            else None
        )
        eff_state = (
            state_factory(raw_state)
            if (raw_state is not None and state_factory is not None)
            else raw_state
        )
        with ThreadExecutor(
            nworkers=n_workers, thread_limit=worker_threads
        ) as ex:
            if shared_state is None:
                return ex.map(fn, seq, chunksize=chunksize)
            return ex.map(
                lambda x: fn(x, eff_state), seq, chunksize=chunksize
            )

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

    req_dist = None if n_workers <= 0 else n_workers
    with get_executor(
        choice,
        nworkers=req_dist,
        worker_threads=eff_threads,
        **kwargs,
    ) as ex:
        if shared_state is None:
            return ex.map(fn, seq, chunksize=chunksize)
        if state_factory is None:
            return executor_map(
                ex,
                fn,
                seq,
                shared_args=(shared_state,),
                chunksize=chunksize,
            )
        owned_handle = not isinstance(shared_state, BroadcastHandle)
        handle = (
            ex.scatter(shared_state, broadcast=True)
            if owned_handle
            else shared_state
        )
        cache_token = f"pmap:{handle.key}:{uuid.uuid4().hex}"
        futs: list[Any] = []
        try:
            cs = _resolve_dispatch_chunksize(
                len(seq), ex.nworkers, chunksize
            )
            if cs > 1:
                chunks = [seq[i : i + cs] for i in range(0, len(seq), cs)]
                futs = [
                    ex.submit(
                        _invoke_chunk_state_factory,
                        fn,
                        ch,
                        handle,
                        state_factory,
                        cache_token,
                    )
                    for ch in chunks
                ]
                out: list[Any] = []
                for f in futs:
                    out.extend(ex.get(f))
                return out
            futs = [
                ex.submit(
                    _invoke_with_state_factory,
                    fn,
                    item,
                    handle,
                    state_factory,
                    cache_token,
                )
                for item in seq
            ]
            return [ex.get(f) for f in futs]
        except BaseException:
            for f in futs:
                try:
                    ex.cancel(f)
                except Exception:
                    pass
            raise
        finally:
            if owned_handle:
                handle.release()
