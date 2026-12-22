"""Bounded-memory unordered streaming with strict ordinal reordering."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from arrayff.parallel.runtime import require_joblib, require_ray
from arrayff.parallel.threads import limit_threads

__all__ = [
    "ReorderBuffer",
    "iter_ordered_joblib",
    "iter_ordered_ray_pool",
]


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
    }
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
        # Drain remaining submitted tasks so shared actors are not left dirty.
        while pending > 0:
            try:
                pool.get_next_unordered()
            except Exception:
                break
            pending -= 1
