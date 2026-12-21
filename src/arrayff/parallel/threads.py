"""Thread-budget and BLAS/OpenMP/PyTorch thread pinning helpers."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator, Sequence

__all__ = [
    "DEFAULT_THREAD_ENV",
    "apply_thread_budget",
    "get_thread_budget",
    "limit_threads",
    "thread_limit_context",
]

DEFAULT_THREAD_ENV: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_THREAD_BUDGET: int | None = None


def _apply_torch_threads(threads: int, interop_threads: int = 1) -> None:
    """Apply thread settings to PyTorch only if it is already imported."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        torch.set_num_threads(int(threads))
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(int(interop_threads))
    except RuntimeError:
        pass
    except Exception:
        pass


def _apply_threadpoolctl(threads: int) -> None:
    """Apply thread limits to loaded BLAS/OpenMP pools when available."""
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import]
    except ImportError:
        return
    try:
        threadpool_limits(limits=int(threads))
    except Exception:
        pass


def limit_threads(
    threads: int = 1,
    *,
    env_names: Sequence[str] = DEFAULT_THREAD_ENV,
    overwrite: bool = True,
    interop_threads: int = 1,
) -> int:
    """Limit BLAS, OpenMP and (if loaded) PyTorch threads in this process.

    Never eagerly imports ``torch``; instead records the chosen budget so a
    subsequent call to :func:`apply_thread_budget` can enforce it once a
    downstream MLIP lazily imports PyTorch.

    Args:
        threads: Maximum threads per worker (must be ``>= 1``).
        env_names: Environment variable names to update.
        overwrite: When True, overwrite existing environment variables; when
            False, use ``os.environ.setdefault``.
        interop_threads: PyTorch inter-op thread count when PyTorch is loaded.

    Returns:
        int: The applied thread budget.
    """
    global _THREAD_BUDGET
    budget = int(threads)
    if budget < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    _THREAD_BUDGET = budget
    value = str(budget)
    for name in env_names:
        if overwrite:
            os.environ[name] = value
        else:
            os.environ.setdefault(name, value)
    _apply_threadpoolctl(budget)
    _apply_torch_threads(budget, interop_threads=interop_threads)
    return budget


def apply_thread_budget(
    threads: int | None = None,
    *,
    interop_threads: int = 1,
) -> int | None:
    """Re-apply the process thread budget (e.g. after lazy ``import torch``).

    Args:
        threads: Explicit override, or ``None`` to reuse the budget previously
            recorded by :func:`limit_threads`.
        interop_threads: PyTorch inter-op thread count.

    Returns:
        int | None: Applied thread budget, or ``None`` if no budget is set.
    """
    budget = _THREAD_BUDGET if threads is None else int(threads)
    if budget is None:
        return None
    if budget < 1:
        raise ValueError(f"threads must be >= 1, got {budget}")
    _apply_threadpoolctl(budget)
    _apply_torch_threads(budget, interop_threads=interop_threads)
    return budget


def get_thread_budget() -> int | None:
    """Return the last thread budget recorded by :func:`limit_threads`."""
    return _THREAD_BUDGET


@contextlib.contextmanager
def thread_limit_context(threads: int = 1) -> Iterator[None]:
    """Temporarily cap BLAS/OpenMP threadpools without mutating caller state."""
    budget = int(threads)
    if budget < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import]
    except ImportError:
        yield
        return
    with threadpool_limits(limits=budget):
        yield
