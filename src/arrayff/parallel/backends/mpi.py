"""MPI backend wrapping ``mpi4py.futures`` (MPICommExecutor & MPIPoolExecutor).

Designed for lightweight batch workloads on Slurm HPC clusters where ``mpi4py``
is available without Dask or Ray. For event-driven dynamic scheduling with
worker cache affinity (e.g. OTF-KMC), prefer ``backend="dask-mpi"``.
"""

from __future__ import annotations

import concurrent.futures as cf
import sys
from collections.abc import Callable, Iterable, Sequence
from types import TracebackType
from typing import Any

from arrayff.parallel.backends.local import (
    _auto_chunksize,
    _invoke_shared_chunk,
    _process_worker_init,
)
from arrayff.parallel.protocol import (
    ExecutorCapabilities,
    ParallelExecutor,
    _validate_return_when,
)
from arrayff.parallel.registry import mark_worker_process, require_mpi
from arrayff.parallel.threads import isolate_ase_mpi, limit_threads

__all__ = [
    "MPIExecutor",
    "MPISession",
    "is_mpi_driver",
]

_MPI_COMM_CAPS = ExecutorCapabilities(
    is_distributed=True,
    supports_cancel=False,
    supports_gpu=False,
    supports_stateful_pool=False,
    supports_affinity=False,
    supports_respawn=False,
    supports_shared_memory=False,
    supports_dynamic_scatter=False,
    requires_spmd=True,
)

_MPI_POOL_CAPS = ExecutorCapabilities(
    is_distributed=True,
    supports_cancel=False,
    supports_gpu=False,
    supports_stateful_pool=False,
    supports_affinity=False,
    supports_respawn=False,
    supports_shared_memory=False,
    supports_dynamic_scatter=False,
    requires_spmd=False,
)


def is_mpi_driver(comm: Any = None, *, root: int = 0) -> bool:
    """Return True if the calling rank is ``root`` in ``comm``."""
    mpi, _ = require_mpi()
    active_comm = mpi.COMM_WORLD if comm is None else comm
    return int(active_comm.Get_rank()) == int(root)


def _mpi_comm_bcast_state(
    comm: Any,
    root: int,
    worker_threads: int,
    shared_state: Any,
    state_factory: Callable[[Any], Any] | None,
    initializer: Callable[..., Any] | None,
    initargs: tuple[Any, ...],
) -> None:
    """Collective pre-init across all SPMD ranks before ``MPICommExecutor``."""
    from arrayff.parallel.backends import local as _local

    rank = int(comm.Get_rank())
    mark_worker_process(rank != int(root))
    isolate_ase_mpi()
    limit_threads(max(1, int(worker_threads)), overwrite=True)
    has_state = bool(comm.bcast(shared_state is not None, root=root))
    if has_state:
        bcast_val = comm.bcast(
            shared_state if rank == int(root) else None, root=root
        )
        if state_factory is not None:
            bcast_val = state_factory(bcast_val)
        _local._WORKER_SHARED_STATE = bcast_val
    if initializer is not None:
        initializer(*initargs)


class MPIExecutor(ParallelExecutor):
    """MPI-backed Future executor supporting ``comm`` and ``pool`` modes.

    * ``mode="comm"`` wraps ``mpi4py.futures.MPICommExecutor(comm, root=0)``
      for direct ``srun -n N python app.py`` SPMD launches. On non-root ranks,
      :attr:`is_driver` is ``False`` (worker ranks serve tasks inside
      ``__enter__`` and then return quietly).
    * ``mode="pool"`` wraps ``mpi4py.futures.MPIPoolExecutor`` for
      ``srun -n N python -m mpi4py.futures app.py`` launches.
    * ``mode="auto"`` selects ``"comm"`` when ``MPI_COMM_WORLD`` has size > 1
      and was not started via ``mpi4py.futures.__main__``, otherwise ``"pool"``.
    """

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        mode: str = "auto",
        comm: Any = None,
        root: int = 0,
        worker_threads: int = 1,
        shared_state: Any = None,
        state_factory: Callable[[Any], Any] | None = None,
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
        _preentered_pool: Any = None,
        _is_driver: bool | None = None,
    ) -> None:
        mpi, mpi_futures = require_mpi()
        self._mpi = mpi
        self._comm = mpi.COMM_WORLD if comm is None else comm
        self._root = int(root)
        self._worker_threads = max(1, int(worker_threads))
        self._shared_state = shared_state
        self._state_factory = state_factory
        self._initializer = initializer
        self._initargs = tuple(initargs)

        chosen = str(mode).strip().lower()
        if chosen == "auto":
            in_futures_main = "mpi4py.futures.__main__" in sys.modules
            comm_size = int(self._comm.Get_size())
            chosen = (
                "comm" if (comm_size > 1 and not in_futures_main) else "pool"
            )
        if chosen not in ("comm", "pool"):
            raise ValueError(
                f"Unknown MPI mode {mode!r}; expected 'auto', 'comm' or 'pool'."
            )
        self._mode = chosen
        self._comm_ctx: Any = None
        self._pool: Any = None
        self._owns_pool = True

        if _preentered_pool is not None or _is_driver is not None:
            self._pool = _preentered_pool
            self._is_driver = (
                bool(_is_driver)
                if _is_driver is not None
                else (_preentered_pool is not None)
            )
            self._owns_pool = False
            comm_size = int(self._comm.Get_size())
            self._nworkers = max(
                1,
                int(nworkers)
                if nworkers is not None and int(nworkers) > 0
                else max(1, comm_size - 1),
            )
            return

        if self._mode == "comm":
            comm_size = int(self._comm.Get_size())
            if comm_size < 2:
                raise ValueError(
                    "MPI mode='comm' requires at least 2 MPI ranks "
                    f"(1 driver + >=1 worker), got size={comm_size}."
                )
            _mpi_comm_bcast_state(
                self._comm,
                self._root,
                self._worker_threads,
                self._shared_state,
                self._state_factory,
                self._initializer,
                self._initargs,
            )
            self._comm_ctx = mpi_futures.MPICommExecutor(
                self._comm, root=self._root
            )
            self._pool = self._comm_ctx.__enter__()
            self._is_driver = self._pool is not None
            self._nworkers = max(
                1,
                min(int(nworkers), comm_size - 1)
                if nworkers is not None and int(nworkers) > 0
                else (comm_size - 1),
            )
        else:
            max_w = (
                max(1, int(nworkers))
                if nworkers is not None and int(nworkers) > 0
                else None
            )
            pool_kw: dict[str, Any] = {
                "initializer": _process_worker_init,
                "initargs": (
                    self._worker_threads,
                    self._shared_state,
                    self._state_factory,
                    self._initializer,
                    self._initargs,
                    None,
                ),
            }
            if max_w is not None:
                pool_kw["max_workers"] = max_w
            self._pool = mpi_futures.MPIPoolExecutor(**pool_kw)
            self._is_driver = True
            comm_size = int(self._comm.Get_size())
            self._nworkers = (
                max_w if max_w is not None else max(1, comm_size - 1)
            )

    @property
    def is_driver(self) -> bool:
        """True on the driver/root rank, False on non-root SPMD workers."""
        return self._is_driver

    @property
    def mode(self) -> str:
        """Resolved MPI launch mode (``"comm"`` or ``"pool"``)."""
        return self._mode

    @property
    def nworkers(self) -> int:
        return self._nworkers

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _MPI_COMM_CAPS if self._mode == "comm" else _MPI_POOL_CAPS

    def _require_driver_pool(self) -> Any:
        if not self._is_driver or self._pool is None:
            raise RuntimeError(
                "MPIExecutor cannot submit tasks from a non-driver rank or "
                "after shutdown."
            )
        return self._pool

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        return self._require_driver_pool().submit(fn, *args, **kwargs)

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
        return (
            [f for f in futs if f in done],
            [f for f in futs if f in not_done],
        )

    def map(
        self,
        fn: Callable[..., Any],
        *iterables: Iterable[Any],
        chunksize: int | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        if not iterables:
            raise TypeError("map() requires at least one iterable.")
        pool = self._require_driver_pool()
        seqs = [list(it) for it in iterables]
        n_items = min(len(s) for s in seqs)
        if n_items == 0:
            return []
        cs = _auto_chunksize(n_items, self._nworkers, chunksize)
        return list(pool.map(fn, *seqs, timeout=timeout, chunksize=cs))

    def map_shared(
        self,
        fn: Callable[..., Any],
        iterable: Iterable[Any],
        *,
        chunksize: int | None = None,
    ) -> list[Any]:
        """Map ``fn(item, shared_state)`` using MPI-broadcast worker state."""
        pool = self._require_driver_pool()
        items = list(iterable)
        if not items:
            return []
        cs = _auto_chunksize(len(items), self._nworkers, chunksize)
        chunks = [items[i : i + cs] for i in range(0, len(items), cs)]
        nested = pool.map(
            _invoke_shared_chunk, [fn] * len(chunks), chunks, chunksize=1
        )
        out: list[Any] = []
        for part in nested:
            out.extend(part)
        return out

    def shutdown(self, wait: bool = True) -> None:
        if not self._owns_pool:
            self._pool = None
            return
        if self._comm_ctx is not None:
            ctx = self._comm_ctx
            self._comm_ctx = None
            self._pool = None
            ctx.__exit__(None, None, None)
            return
        if self._pool is not None:
            pool = self._pool
            self._pool = None
            pool.shutdown(wait=wait)


class MPISession:
    """Explicit SPMD context manager yielding ``MPIExecutor | None``.

    Usage::

        with MPISession(worker_threads=4, shared_state=cfg) as ex:
            if ex is None:
                return  # Non-root worker rank already served all tasks.
            results = list(iter_ordered(ex, work_fn, items))
    """

    def __init__(
        self,
        *,
        comm: Any = None,
        root: int = 0,
        nworkers: int | None = None,
        worker_threads: int = 1,
        shared_state: Any = None,
        state_factory: Callable[[Any], Any] | None = None,
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        self._comm = comm
        self._root = int(root)
        self._nworkers = nworkers
        self._worker_threads = max(1, int(worker_threads))
        self._shared_state = shared_state
        self._state_factory = state_factory
        self._initializer = initializer
        self._initargs = tuple(initargs)
        self._executor: MPIExecutor | None = None

    def __enter__(self) -> MPIExecutor | None:
        ex = MPIExecutor(
            nworkers=self._nworkers,
            mode="comm",
            comm=self._comm,
            root=self._root,
            worker_threads=self._worker_threads,
            shared_state=self._shared_state,
            state_factory=self._state_factory,
            initializer=self._initializer,
            initargs=self._initargs,
        )
        self._executor = ex
        return ex if ex.is_driver else None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._executor is not None:
            ex = self._executor
            self._executor = None
            ex.shutdown(wait=True)
