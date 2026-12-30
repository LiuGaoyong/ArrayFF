"""Thread-budget and BLAS/OpenMP/PyTorch thread pinning helpers."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from typing import Any

__all__ = [
    "DEFAULT_THREAD_ENV",
    "apply_thread_budget",
    "get_thread_budget",
    "isolate_ase_mpi",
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
_APPLIED_TPCTL_BUDGET: int | None = None
_APPLIED_TORCH_BUDGET: tuple[int, int] | None = None
_GUARD_LOCK = threading.Lock()
_GUARD_REFCOUNTS: dict[int, int] = {}
_GUARD_LIMITER: Any = None
_GUARD_ACTIVE_LIMIT: int | None = None


def _apply_torch_threads(threads: int, interop_threads: int = 1) -> None:
    """Apply thread settings to PyTorch only if it is already imported."""
    global _APPLIED_TORCH_BUDGET
    torch = sys.modules.get("torch")
    if torch is None:
        return
    target = (int(threads), int(interop_threads))
    if _APPLIED_TORCH_BUDGET == target:
        return
    try:
        torch.set_num_threads(target[0])
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(target[1])
    except RuntimeError:
        pass
    except Exception:
        pass
    _APPLIED_TORCH_BUDGET = target


def _apply_threadpoolctl(threads: int) -> None:
    """Apply thread limits to loaded BLAS/OpenMP pools when available."""
    global _APPLIED_TPCTL_BUDGET
    target = int(threads)
    if _APPLIED_TPCTL_BUDGET == target:
        return
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import]
    except ImportError:
        _APPLIED_TPCTL_BUDGET = target
        return
    try:
        threadpool_limits(limits=target)
    except Exception:
        pass
    _APPLIED_TPCTL_BUDGET = target


def _acquire_process_thread_limit(threads: int) -> None:
    """Ref-counted process-wide BLAS/OpenMP limit for pooled thread workers.

    Avoids per-task ``threadpool_limits`` scanning (which costs ~0.5-1.4 ms
    per call) and eliminates concurrent enter/exit races across threads.
    """
    global _GUARD_LIMITER, _GUARD_ACTIVE_LIMIT, _APPLIED_TPCTL_BUDGET
    budget = int(threads)
    if budget < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    with _GUARD_LOCK:
        _GUARD_REFCOUNTS[budget] = _GUARD_REFCOUNTS.get(budget, 0) + 1
        desired = min(_GUARD_REFCOUNTS)
        if _GUARD_ACTIVE_LIMIT == desired:
            _APPLIED_TPCTL_BUDGET = desired
            return
        try:
            from threadpoolctl import threadpool_limits  # type: ignore[import]
        except ImportError:
            _GUARD_ACTIVE_LIMIT = desired
            _APPLIED_TPCTL_BUDGET = desired
            return
        if _GUARD_LIMITER is None:
            try:
                _GUARD_LIMITER = threadpool_limits(limits=desired)
            except Exception:
                _GUARD_LIMITER = None
            _GUARD_ACTIVE_LIMIT = desired
            _APPLIED_TPCTL_BUDGET = desired
            return
        # Update active limit while preserving the original restore state.
        try:
            threadpool_limits(limits=desired)
        except Exception:
            pass
        _GUARD_ACTIVE_LIMIT = desired
        _APPLIED_TPCTL_BUDGET = desired


def _release_process_thread_limit(threads: int) -> None:
    """Release one reference acquired by _acquire_process_thread_limit."""
    global _GUARD_LIMITER, _GUARD_ACTIVE_LIMIT, _APPLIED_TPCTL_BUDGET
    budget = int(threads)
    with _GUARD_LOCK:
        count = _GUARD_REFCOUNTS.get(budget, 0)
        if count <= 1:
            _GUARD_REFCOUNTS.pop(budget, None)
        else:
            _GUARD_REFCOUNTS[budget] = count - 1
        if not _GUARD_REFCOUNTS:
            limiter = _GUARD_LIMITER
            _GUARD_LIMITER = None
            _GUARD_ACTIVE_LIMIT = None
            _APPLIED_TPCTL_BUDGET = None
            if limiter is not None:
                try:
                    limiter.unregister()
                except Exception:
                    pass
            return
        desired = min(_GUARD_REFCOUNTS)
        if desired != _GUARD_ACTIVE_LIMIT:
            try:
                from threadpoolctl import (  # type: ignore[import]
                    threadpool_limits,
                )

                threadpool_limits(limits=desired)
            except Exception:
                pass
            _GUARD_ACTIVE_LIMIT = desired
            _APPLIED_TPCTL_BUDGET = desired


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
    downstream MLIP lazily imports PyTorch. Repeated calls with the same
    budget are memoized so worker loops pay near-zero overhead.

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
    value = str(budget)
    if (
        overwrite
        and env_names is DEFAULT_THREAD_ENV
        and _THREAD_BUDGET == budget
        and _APPLIED_TPCTL_BUDGET == budget
        and (
            "torch" not in sys.modules
            or _APPLIED_TORCH_BUDGET == (budget, int(interop_threads))
        )
        and os.environ.get("OMP_NUM_THREADS") == value
    ):
        return budget
    _THREAD_BUDGET = budget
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
    _acquire_process_thread_limit(budget)
    try:
        yield
    finally:
        _release_process_thread_limit(budget)


def ASE_PARALLEL_WORLD_HOOK() -> None:
    """Decline automatic MPI communicator binding in ASE >= 3.30.

    ASE >= 3.30 imports the module named by the ``ASE_PARALLEL_WORLD_HOOK``
    environment variable and calls ``module.ASE_PARALLEL_WORLD_HOOK()``; a
    ``None`` return tells ASE to install ``DummyMPI()`` instead of binding
    ``MPI.COMM_WORLD``.
    """
    return None


def isolate_ase_mpi() -> None:
    """Bind ``ase.parallel.world`` to ``DummyMPI`` for task-parallel workers.

    When ``mpi4py`` is imported (e.g. under ``dask-mpi`` or ``mpi4py`` task
    executors), ASE automatically binds ``ase.parallel.world`` to
    ``MPI.COMM_WORLD``. Independent task-parallel workers calling
    ``ase.io.write``, ``TrajectoryWriter``, or ASE optimizers would otherwise
    issue mismatched MPI collectives on ``COMM_WORLD`` and deadlock or corrupt
    scheduler handshakes. Setting ``ASE_PARALLEL_WORLD_HOOK`` to this module
    (for freshly spawned ASE >= 3.30 subprocesses) and updating
    ``world.comm = DummyMPI()`` (for the current process) keeps every worker's
    ASE I/O and optimization safely local to that process.
    """
    os.environ.setdefault("ASE_PARALLEL_WORLD_HOOK", __name__)
    try:
        import ase.parallel as ase_par  # type: ignore[import]

        dummy = ase_par.DummyMPI()
        world = getattr(ase_par, "world", None)
        if world is not None and hasattr(world, "comm"):
            world.comm = dummy
    except Exception:
        pass
