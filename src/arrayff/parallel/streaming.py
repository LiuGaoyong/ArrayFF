"""Bounded-memory unordered streaming with strict ordinal reordering."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

from arrayff.parallel.protocol import (
    BroadcastHandle,
    ParallelExecutor,
    WorkerPoolProtocol,
    resolve_broadcast,
)
from arrayff.parallel.registry import require_joblib, require_ray
from arrayff.parallel.threads import limit_threads

__all__ = [
    "ReorderBuffer",
    "iter_ordered",
    "iter_ordered_joblib",
    "iter_ordered_pool",
    "iter_ordered_ray_pool",
    "iter_unordered",
    "iter_unordered_pool",
]

_SCALAR_PASSTHROUGH = (int, float, bool, str, bytes, type(None))


class ReorderBuffer[T]:
    """In-memory buffer turning unordered ``(ordinal, value)`` pairs ordered."""

    __slots__ = ("_buf", "_next")

    def __init__(self, start_ordinal: int = 0) -> None:
        self._buf: dict[int, T] = {}
        self._next = int(start_ordinal)

    @property
    def next_ordinal(self) -> int:
        """Next ordinal expected to be emitted."""
        return self._next

    def __len__(self) -> int:
        return len(self._buf)

    def push(self, ordinal: int, value: T) -> None:
        """Insert a completed item at ``ordinal``."""
        idx = int(ordinal)
        if idx < self._next:
            raise ValueError(
                f"Ordinal {idx} is behind next expected ordinal {self._next}."
            )
        if idx in self._buf:
            raise ValueError(f"Duplicate ordinal {idx} pushed to buffer.")
        self._buf[idx] = value

    def drain_ready(self) -> list[T]:
        """Pop and return contiguous ready items from ``next_ordinal``."""
        out: list[T] = []
        while self._next in self._buf:
            out.append(self._buf.pop(self._next))
            self._next += 1
        return out

    def drain_remaining(self) -> list[T]:
        """Flush any remaining buffered items in ascending ordinal order."""
        out: list[T] = []
        for k in sorted(self._buf):
            out.append(self._buf.pop(k))
            self._next = max(self._next, k + 1)
        return out


def _call_with_shared_broadcasts(
    fn: Callable[..., Any],
    item: Any,
    shared_args: tuple[Any, ...],
    shared_kwargs: dict[str, Any],
) -> Any:
    args = (item, *(resolve_broadcast(a) for a in shared_args))
    kw = {k: resolve_broadcast(v) for k, v in shared_kwargs.items()}
    return fn(*args, **kw)


def iter_ordered[T](
    executor: ParallelExecutor,
    fn: Callable[..., T],
    items: Iterable[Any],
    *,
    inflight_limit: int | None = None,
    buffer_limit: int | None = None,
    shared_args: tuple[Any, ...] = (),
    shared_kwargs: Mapping[str, Any] | None = None,
    batch_returns: int | None = None,
) -> Iterator[T]:
    """Stream unordered execution across any :class:`ParallelExecutor`.

    Enforces dual-window backpressure (bounded ``inflight_limit`` and bounded
    ``buffer_limit`` in :class:`ReorderBuffer`) while yielding results strictly
    in input ordinal order.

    Args:
        executor: Any concrete :class:`ParallelExecutor` instance.
        fn: Callable executed per item.
        items: Input items (may be a lazy generator).
        inflight_limit: Maximum concurrent in-flight submissions (defaults to
            ``max(1, 2 * executor.nworkers)``).
        buffer_limit: Maximum out-of-order results held before pausing new
            submissions (defaults to ``max(inflight_limit, 4 * nworkers)``).
        shared_args: Optional read-only extra positional arguments broadcast
            once when supported by ``executor``.
        shared_kwargs: Optional read-only extra keyword arguments.
        batch_returns: Maximum completed futures drained per ``wait_batch``.

    Yields:
        Results in exact input ordinal order.
    """
    n_workers = max(1, int(executor.nworkers))
    window = (
        max(1, 2 * n_workers)
        if inflight_limit is None
        else max(1, int(inflight_limit))
    )
    buf_cap = (
        max(window, 4 * n_workers)
        if buffer_limit is None
        else max(1, int(buffer_limit))
    )
    max_ret = (
        max(1, min(max(16, n_workers), window))
        if batch_returns is None
        else max(1, int(batch_returns))
    )

    kw = dict(shared_kwargs or {})
    caps = executor.capabilities
    use_scatter = (
        bool(shared_args or kw)
        and caps.supports_dynamic_scatter
        and (caps.is_distributed or caps.supports_shared_memory)
    )
    owned_handles: list[BroadcastHandle[Any]] = []
    scatter_cache: dict[int, BroadcastHandle[Any]] = {}
    keepalive: list[Any] = []

    def _stage(val: Any) -> Any:
        if not use_scatter or isinstance(val, _SCALAR_PASSTHROUGH):
            return val
        if isinstance(val, BroadcastHandle):
            return val
        vid = id(val)
        handle = scatter_cache.get(vid)
        if handle is None:
            handle = executor.scatter(val, broadcast=True)
            scatter_cache[vid] = handle
            keepalive.append(val)
            owned_handles.append(handle)
        return handle

    try:
        staged_args = tuple(_stage(a) for a in shared_args)
        staged_kwargs = {k: _stage(v) for k, v in kw.items()}
    except Exception:
        keepalive.clear()
        for handle in owned_handles:
            handle.release()
        raise

    reorder: ReorderBuffer[T] = ReorderBuffer()
    it = enumerate(items)
    exhausted = False
    pending_map: dict[Any, int] = {}

    def _submit_one(ordinal: int, item: Any) -> None:
        if not staged_args and not staged_kwargs:
            fut = executor.submit(fn, item)
        elif use_scatter and not caps.is_distributed:
            fut = executor.submit(
                _call_with_shared_broadcasts,
                fn,
                item,
                staged_args,
                staged_kwargs,
            )
        else:
            fut = executor.submit(fn, item, *staged_args, **staged_kwargs)
        pending_map[fut] = ordinal

    def _refill() -> None:
        nonlocal exhausted
        while (
            not exhausted
            and len(pending_map) < window
            and len(reorder) < buf_cap
        ):
            try:
                ordinal, item = next(it)
            except StopIteration:
                exhausted = True
                break
            _submit_one(ordinal, item)

    _refill()
    try:
        while pending_map:
            done, _ = executor.wait_batch(
                list(pending_map.keys()),
                max_returns=min(max_ret, len(pending_map)),
            )
            if not done:
                continue
            for fut in done:
                ordinal = pending_map.pop(fut)
                value = executor.get(fut)
                reorder.push(ordinal, value)
            yield from reorder.drain_ready()
            _refill()
        yield from reorder.drain_remaining()
    finally:
        for fut in list(pending_map):
            try:
                executor.cancel(fut)
            except Exception:
                pass
        pending_map.clear()
        keepalive.clear()
        for handle in owned_handles:
            handle.release()


def iter_unordered[T](
    executor: ParallelExecutor,
    fn: Callable[..., T],
    items: Iterable[Any],
    *,
    inflight_limit: int | None = None,
    shared_args: tuple[Any, ...] = (),
    shared_kwargs: Mapping[str, Any] | None = None,
    batch_returns: int | None = None,
) -> Iterator[tuple[int, T]]:
    """Stream ``(ordinal, result)`` as tasks complete across any executor."""
    n_workers = max(1, int(executor.nworkers))
    window = (
        max(1, 2 * n_workers)
        if inflight_limit is None
        else max(1, int(inflight_limit))
    )
    max_ret = (
        max(1, min(max(16, n_workers), window))
        if batch_returns is None
        else max(1, int(batch_returns))
    )

    kw = dict(shared_kwargs or {})
    caps = executor.capabilities
    use_scatter = (
        bool(shared_args or kw)
        and caps.supports_dynamic_scatter
        and (caps.is_distributed or caps.supports_shared_memory)
    )
    owned_handles: list[BroadcastHandle[Any]] = []
    scatter_cache: dict[int, BroadcastHandle[Any]] = {}
    keepalive: list[Any] = []

    def _stage(val: Any) -> Any:
        if not use_scatter or isinstance(val, _SCALAR_PASSTHROUGH):
            return val
        if isinstance(val, BroadcastHandle):
            return val
        vid = id(val)
        handle = scatter_cache.get(vid)
        if handle is None:
            handle = executor.scatter(val, broadcast=True)
            scatter_cache[vid] = handle
            keepalive.append(val)
            owned_handles.append(handle)
        return handle

    try:
        staged_args = tuple(_stage(a) for a in shared_args)
        staged_kwargs = {k: _stage(v) for k, v in kw.items()}
    except Exception:
        keepalive.clear()
        for handle in owned_handles:
            handle.release()
        raise

    it = enumerate(items)
    exhausted = False
    pending_map: dict[Any, int] = {}

    def _refill() -> None:
        nonlocal exhausted
        while not exhausted and len(pending_map) < window:
            try:
                ordinal, item = next(it)
            except StopIteration:
                exhausted = True
                break
            if not staged_args and not staged_kwargs:
                fut = executor.submit(fn, item)
            elif use_scatter and not caps.is_distributed:
                fut = executor.submit(
                    _call_with_shared_broadcasts,
                    fn,
                    item,
                    staged_args,
                    staged_kwargs,
                )
            else:
                fut = executor.submit(
                    fn, item, *staged_args, **staged_kwargs
                )
            pending_map[fut] = ordinal

    _refill()
    try:
        while pending_map:
            done, _ = executor.wait_batch(
                list(pending_map.keys()),
                max_returns=min(max_ret, len(pending_map)),
            )
            if not done:
                continue
            for fut in done:
                ordinal = pending_map.pop(fut)
                value = executor.get(fut)
                yield ordinal, value
            _refill()
    finally:
        for fut in list(pending_map):
            try:
                executor.cancel(fut)
            except Exception:
                pass
        pending_map.clear()
        keepalive.clear()
        for handle in owned_handles:
            handle.release()


def iter_ordered_pool[T](
    pool: WorkerPoolProtocol,
    method: str,
    items: Iterable[Any],
    *,
    args_fn: Callable[[Any], tuple[Any, ...]] | None = None,
    kwargs_fn: Callable[[Any], Mapping[str, Any]] | None = None,
    cache_keys_fn: Callable[[Any], Mapping[int | str, Any] | None]
    | None = None,
    inflight_limit: int | None = None,
    buffer_limit: int | None = None,
    batch_returns: int | None = None,
    on_error: str = "raise",
    cancel_on_exit: bool = False,
) -> Iterator[T]:
    """Stream unordered execution across a :class:`WorkerPoolProtocol`.

    Because ``pool`` is owned by the caller, multiple phases (e.g. reference
    relaxations followed by candidate frames) can reuse the exact same warm
    worker pool without restarting processes or reloading calculators.

    Args:
        pool: Persistent worker pool (``SerialWorkerPool``,
            ``LocalWorkerPool``, ``RayWorkerPool``, ``DaskWorkerPool``).
        method: Name of the worker method to invoke per item.
        items: Input items (may be a lazy generator).
        args_fn: Optional mapper ``item -> positional_args_tuple`` (defaults
            to ``(item,)``).
        kwargs_fn: Optional mapper ``item -> kwargs_mapping``.
        cache_keys_fn: Optional mapper ``item -> cache_keys`` for affinity.
        inflight_limit: Maximum concurrent in-flight submissions (defaults to
            ``max(1, pool.size)`` when ``pool`` caps 1/worker or
            ``2 * pool.size``).
        buffer_limit: Maximum buffered out-of-order results before pausing new
            submissions (defaults to ``max(inflight_limit, 4 * pool.size)``).
        batch_returns: Maximum results drained per ``pool.wait_batch``.
        on_error: ``"raise"`` (default, re-raises worker exception) or
            ``"return"`` (yields the ``BaseException`` instance in order).

    Yields:
        Results in exact input ordinal order.
    """
    if on_error not in ("raise", "return"):
        raise ValueError(
            f"on_error must be 'raise' or 'return', got {on_error!r}."
        )
    pool_size = max(1, int(pool.size))
    window = (
        max(1, 2 * pool_size)
        if inflight_limit is None
        else max(1, int(inflight_limit))
    )
    buf_cap = (
        max(window, 4 * pool_size)
        if buffer_limit is None
        else max(1, int(buffer_limit))
    )
    max_ret = (
        max(1, min(max(16, pool_size), window))
        if batch_returns is None
        else max(1, int(batch_returns))
    )

    reorder: ReorderBuffer[Any] = ReorderBuffer()
    it = enumerate(items)
    exhausted = False
    pending = 0
    submit_many_fn = getattr(pool, "submit_many", None)

    def _refill() -> None:
        nonlocal exhausted, pending
        if callable(submit_many_fn) and kwargs_fn is None:
            budget = min(window - pending, buf_cap - len(reorder))
            if budget <= 0 or exhausted or not pool.has_idle:
                return
            idle_cap = getattr(pool, "idle_capacity", None)
            if isinstance(idle_cap, int):
                if idle_cap <= 0:
                    return
                cap_wave = min(budget, idle_cap)
                batch_args: list[tuple[Any, ...]] = []
                batch_metas: list[int] = []
                batch_ckeys: list[Mapping[int | str, Any] | None] = []
                for _ in range(cap_wave):
                    try:
                        ordinal, item = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    batch_args.append(
                        (item,) if args_fn is None else tuple(args_fn(item))
                    )
                    batch_metas.append(ordinal)
                    if cache_keys_fn is not None:
                        batch_ckeys.append(cache_keys_fn(item))
                if batch_args:
                    submit_many_fn(
                        method,
                        batch_args,
                        metas=batch_metas,
                        cache_keys_iter=(
                            batch_ckeys if cache_keys_fn is not None else None
                        ),
                    )
                    pending += len(batch_args)
                return

        while (
            not exhausted
            and pending < window
            and len(reorder) < buf_cap
            and pool.has_idle
        ):
            try:
                ordinal, item = next(it)
            except StopIteration:
                exhausted = True
                break
            call_args = (item,) if args_fn is None else tuple(args_fn(item))
            call_kw = {} if kwargs_fn is None else dict(kwargs_fn(item))
            ckeys = None if cache_keys_fn is None else cache_keys_fn(item)
            pool.submit(
                method,
                *call_args,
                meta=ordinal,
                cache_keys=ckeys,
                **call_kw,
            )
            pending += 1

    _refill()
    try:
        while pending > 0 or not exhausted:
            if pending == 0:
                before_inflight = int(getattr(pool, "inflight_count", 0))
                if before_inflight <= 0 and not pool.has_idle:
                    raise RuntimeError(
                        "Worker pool has no idle capacity and no in-flight "
                        "tasks to drain."
                    )
                drained_ext = pool.wait_batch(max_returns=1, timeout=None)
                _refill()
                if pending == 0 and not exhausted and not drained_ext:
                    after_inflight = int(getattr(pool, "inflight_count", 0))
                    if after_inflight >= before_inflight and not pool.has_idle:
                        raise RuntimeError(
                            "Worker pool made no progress waiting for idle "
                            "capacity."
                        )
                continue
            batch = pool.wait_batch(
                max_returns=min(max_ret, pending),
                timeout=None,
            )
            if not batch:
                _refill()
                continue
            pending -= len(batch)
            for value, ordinal, exc in batch:
                if exc is not None:
                    if on_error == "raise":
                        raise exc
                    reorder.push(int(ordinal), exc)
                else:
                    reorder.push(int(ordinal), value)
            yield from reorder.drain_ready()
            _refill()
        yield from reorder.drain_remaining()
    finally:
        if cancel_on_exit and pending > 0:
            cancel_fn = getattr(pool, "cancel_pending", None)
            if callable(cancel_fn):
                try:
                    cancelled = int(cancel_fn())
                    pending = max(0, pending - cancelled)
                except Exception:
                    pass
        # Drain any tasks still in flight so shared pools remain clean.
        while pending > 0:
            try:
                drained = pool.wait_batch(max_returns=pending, timeout=None)
                if not drained:
                    break
                pending -= len(drained)
            except Exception:
                break


def iter_unordered_pool[T](
    pool: WorkerPoolProtocol,
    method: str,
    items: Iterable[Any],
    *,
    args_fn: Callable[[Any], tuple[Any, ...]] | None = None,
    kwargs_fn: Callable[[Any], Mapping[str, Any]] | None = None,
    cache_keys_fn: Callable[[Any], Mapping[int | str, Any] | None]
    | None = None,
    inflight_limit: int | None = None,
    batch_returns: int | None = None,
    on_error: str = "raise",
    cancel_on_exit: bool = False,
) -> Iterator[tuple[int, T]]:
    """Stream ``(ordinal, value)`` as completed across a worker pool."""
    if on_error not in ("raise", "return"):
        raise ValueError(
            f"on_error must be 'raise' or 'return', got {on_error!r}."
        )
    pool_size = max(1, int(pool.size))
    window = (
        max(1, 2 * pool_size)
        if inflight_limit is None
        else max(1, int(inflight_limit))
    )
    max_ret = (
        max(1, min(max(16, pool_size), window))
        if batch_returns is None
        else max(1, int(batch_returns))
    )

    it = enumerate(items)
    exhausted = False
    pending = 0
    submit_many_fn = getattr(pool, "submit_many", None)

    def _refill() -> None:
        nonlocal exhausted, pending
        if callable(submit_many_fn) and kwargs_fn is None:
            budget = window - pending
            if budget <= 0 or exhausted or not pool.has_idle:
                return
            idle_cap = getattr(pool, "idle_capacity", None)
            if isinstance(idle_cap, int):
                if idle_cap <= 0:
                    return
                cap_wave = min(budget, idle_cap)
                batch_args: list[tuple[Any, ...]] = []
                batch_metas: list[int] = []
                batch_ckeys: list[Mapping[int | str, Any] | None] = []
                for _ in range(cap_wave):
                    try:
                        ordinal, item = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    batch_args.append(
                        (item,) if args_fn is None else tuple(args_fn(item))
                    )
                    batch_metas.append(ordinal)
                    if cache_keys_fn is not None:
                        batch_ckeys.append(cache_keys_fn(item))
                if batch_args:
                    submit_many_fn(
                        method,
                        batch_args,
                        metas=batch_metas,
                        cache_keys_iter=(
                            batch_ckeys if cache_keys_fn is not None else None
                        ),
                    )
                    pending += len(batch_args)
                return

        while not exhausted and pending < window and pool.has_idle:
            try:
                ordinal, item = next(it)
            except StopIteration:
                exhausted = True
                break
            call_args = (item,) if args_fn is None else tuple(args_fn(item))
            call_kw = {} if kwargs_fn is None else dict(kwargs_fn(item))
            ckeys = None if cache_keys_fn is None else cache_keys_fn(item)
            pool.submit(
                method,
                *call_args,
                meta=ordinal,
                cache_keys=ckeys,
                **call_kw,
            )
            pending += 1

    _refill()
    try:
        while pending > 0 or not exhausted:
            if pending == 0:
                before_inflight = int(getattr(pool, "inflight_count", 0))
                if before_inflight <= 0 and not pool.has_idle:
                    raise RuntimeError(
                        "Worker pool has no idle capacity and no in-flight "
                        "tasks to drain."
                    )
                drained_ext = pool.wait_batch(max_returns=1, timeout=None)
                _refill()
                if pending == 0 and not exhausted and not drained_ext:
                    after_inflight = int(getattr(pool, "inflight_count", 0))
                    if after_inflight >= before_inflight and not pool.has_idle:
                        raise RuntimeError(
                            "Worker pool made no progress waiting for idle "
                            "capacity."
                        )
                continue
            batch = pool.wait_batch(
                max_returns=min(max_ret, pending),
                timeout=None,
            )
            if not batch:
                _refill()
                continue
            pending -= len(batch)
            for value, ordinal, exc in batch:
                if exc is not None:
                    if on_error == "raise":
                        raise exc
                    yield int(ordinal), exc  # type: ignore[misc]
                else:
                    yield int(ordinal), value
            _refill()
    finally:
        if cancel_on_exit and pending > 0:
            cancel_fn = getattr(pool, "cancel_pending", None)
            if callable(cancel_fn):
                try:
                    cancelled = int(cancel_fn())
                    pending = max(0, pending - cancelled)
                except Exception:
                    pass
        while pending > 0:
            try:
                drained = pool.wait_batch(max_returns=pending, timeout=None)
                if not drained:
                    break
                pending -= len(drained)
            except Exception:
                break


def _joblib_ordinal_call[T](
    fn: Callable[[Any], T],
    ordinal: int,
    item: Any,
    worker_threads: int,
) -> tuple[int, T]:
    limit_threads(worker_threads, overwrite=True)
    return ordinal, fn(item)


def iter_ordered_joblib[T](
    fn: Callable[[Any], T],
    items: Iterable[Any],
    *,
    workers: int,
    worker_threads: int = 1,
    prefer: str | None = None,
    backend: str = "loky",
    batch_size: int | str = 1,
    pre_dispatch: int | str | None = None,
    buffer_limit: int | None = None,
    initializer: Callable[..., Any] | None = None,
    initargs: tuple[Any, ...] = (),
    verbose: int = 0,
) -> Iterator[T]:
    """Stream unordered joblib execution while yielding strictly in input order.

    Args:
        fn: Callable executed per item.
        items: Input items (may be a generator).
        workers: Number of joblib workers.
        worker_threads: BLAS/OpenMP threads per worker.
        prefer: Optional joblib ``prefer`` hint (``"processes"`` /
            ``"threads"``).
        backend: Joblib backend used when ``prefer`` is None.
        batch_size: Joblib ``batch_size``.
        pre_dispatch: Joblib ``pre_dispatch`` (defaults to ``2 * workers``).
        buffer_limit: Optional maximum out-of-order results buffered before
            capping dispatch window (defaults to ``4 * workers``).
        initializer: Optional joblib worker initializer callable.
        initargs: Positional arguments for ``initializer``.
        verbose: Joblib verbosity level.

    Yields:
        Results in exact input ordinal order.
    """
    joblib = require_joblib()
    n_jobs = max(1, int(workers))
    dispatch = 2 * n_jobs if pre_dispatch is None else pre_dispatch
    buf_cap = (
        max(n_jobs, 4 * n_jobs)
        if buffer_limit is None
        else max(1, int(buffer_limit))
    )
    if isinstance(dispatch, int):
        dispatch = min(dispatch, buf_cap)
    parallel_kwargs: dict[str, Any] = {
        "n_jobs": n_jobs,
        "batch_size": batch_size,
        "pre_dispatch": dispatch,
        "return_as": "generator_unordered",
        "verbose": int(verbose),
    }
    if initializer is not None:
        parallel_kwargs["initializer"] = initializer
        parallel_kwargs["initargs"] = tuple(initargs)
    if prefer is not None:
        parallel_kwargs["prefer"] = prefer
    else:
        parallel_kwargs["backend"] = backend

    reorder: ReorderBuffer[T] = ReorderBuffer()
    gen = joblib.Parallel(**parallel_kwargs)(
        joblib.delayed(_joblib_ordinal_call)(fn, idx, item, worker_threads)
        for idx, item in enumerate(items)
    )
    try:
        for ordinal, value in gen:
            reorder.push(ordinal, value)
            yield from reorder.drain_ready()
        yield from reorder.drain_remaining()
    finally:
        close_fn = getattr(gen, "close", None)
        if callable(close_fn):
            close_fn()


def iter_ordered_ray_pool(
    actors: Sequence[Any],
    submit_fn: Callable[[Any, tuple[int, Any]], Any],
    items: Iterable[Any],
    *,
    inflight_limit: int | None = None,
    buffer_limit: int | None = None,
) -> Iterator[Any]:
    """Stream unordered Ray ``ActorPool`` with dual-window backpressure.

    Args:
        actors: Pre-created Ray actor handles.
        submit_fn: ``submit_fn(actor, (ordinal, item)) -> ObjectRef`` whose
            resolved value is ``(ordinal, result)``.
        items: Input items (may be a generator).
        inflight_limit: Maximum concurrent in-flight submissions (defaults to
            ``2 * len(actors)``).
        buffer_limit: Maximum out-of-order results held in ``ReorderBuffer``
            before pausing new submissions (defaults to ``4 * len(actors)``).

    Yields:
        Results in exact input ordinal order.
    """
    require_ray()
    from ray.util import ActorPool  # type: ignore[import]

    actor_list = list(actors)
    if not actor_list:
        raise ValueError("actors must be non-empty.")
    pool = ActorPool(actor_list)
    window = (
        max(1, 2 * len(actor_list))
        if inflight_limit is None
        else max(1, int(inflight_limit))
    )
    buf_cap = (
        max(window, 4 * len(actor_list))
        if buffer_limit is None
        else max(1, int(buffer_limit))
    )

    reorder: ReorderBuffer[Any] = ReorderBuffer()
    it = enumerate(items)
    exhausted = False
    pending = 0

    def _refill() -> None:
        nonlocal exhausted, pending
        while not exhausted and pending < window and len(reorder) < buf_cap:
            try:
                pair = next(it)
            except StopIteration:
                exhausted = True
                break
            pool.submit(submit_fn, pair)
            pending += 1

    _refill()
    try:
        while pending > 0:
            ordinal, value = pool.get_next_unordered()
            pending -= 1
            reorder.push(ordinal, value)
            yield from reorder.drain_ready()
            _refill()
        yield from reorder.drain_remaining()
    finally:
        while pending > 0:
            try:
                pool.get_next_unordered()
            except Exception:
                break
            pending -= 1
