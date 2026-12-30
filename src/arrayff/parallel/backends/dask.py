"""Dask Distributed and Dask-MPI backends (Future executor & WorkerPool)."""

from __future__ import annotations

import atexit
import os
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self

from arrayff.parallel.backends.local import _auto_chunksize
from arrayff.parallel.protocol import (
    BroadcastHandle,
    ExecutorCapabilities,
    MethodCacheSpec,
    ParallelExecutor,
    WorkerCacheMixin,
    _CacheUpdate,
    _SlotScheduler,
    _validate_return_when,
    resolve_broadcast,
)
from arrayff.parallel.registry import (
    compute_worker_slots,
    detect_available_cpus,
    mark_worker_process,
    require_dask,
    require_dask_mpi,
)
from arrayff.parallel.threads import (
    apply_thread_budget,
    isolate_ase_mpi,
    limit_threads,
)

__all__ = [
    "DaskExecutor",
    "DaskMPISession",
    "DaskSession",
    "DaskWorkerPool",
    "bootstrap_dask_mpi",
]

_DASK_CAPS = ExecutorCapabilities(
    is_distributed=True,
    supports_cancel=True,
    supports_gpu=True,
    supports_stateful_pool=True,
    supports_affinity=True,
    supports_respawn=True,
    supports_shared_memory=False,
    supports_dynamic_scatter=True,
    requires_spmd=False,
)

_DASK_MPI_CAPS = ExecutorCapabilities(
    is_distributed=True,
    supports_cancel=True,
    supports_gpu=True,
    supports_stateful_pool=True,
    supports_affinity=True,
    supports_respawn=False,
    supports_shared_memory=False,
    supports_dynamic_scatter=True,
    requires_spmd=True,
)

# Worker-process registry for DaskWorkerPool instances: (pool_id, slot) -> obj
_DASK_POOL_REGISTRY: dict[tuple[str, int], tuple[Any, dict[str, Any]]] = {}
_DASK_MPI_CLIENT: Any = None


def _unwrap_dask_arg(val: Any) -> Any:
    if isinstance(val, BroadcastHandle):
        if val.kind == "dask":
            if val.released or val.raw_ref is None:
                raise RuntimeError("BroadcastHandle has been released.")
            return val.raw_ref
        if val.kind == "inline":
            return val.resolve()
    return val


def _dask_run_chunk(
    fn: Callable[..., Any],
    chunk: list[tuple[Any, ...]],
) -> list[Any]:
    return [
        fn(*(resolve_broadcast(x) for x in row)) for row in chunk
    ]


class _SlotUninitializedError(RuntimeError):
    """Raised on a Dask worker when a restarted Nanny lost its pool slot."""


def _scatter_one(client: Any, value: Any, *, broadcast: bool = True) -> Any:
    """Scatter ``value`` as a single opaque Dask Future.

    ``distributed.Client.scatter`` treats top-level ``dict`` / ``list`` /
    ``tuple`` / ``set`` inputs as collections of separate objects (raising
    ``ValueError`` on an empty ``dict``). Wrapping in a 1-element list
    guarantees atomic single-Future scattering for every Python object.
    """
    res = client.scatter([value], broadcast=broadcast)
    return res[0] if isinstance(res, list) and len(res) == 1 else res


def _register_thread_plugin(client: Any, worker_threads: int) -> None:
    """Register a Dask WorkerPlugin that pins BLAS/OMP/Torch threads."""
    threads = max(1, int(worker_threads))
    try:
        from distributed.diagnostics.plugin import (  # type: ignore[import]
            WorkerPlugin,
        )
    except Exception:
        return

    class _ArrayFFThreadPinPlugin(WorkerPlugin):  # type: ignore[misc]
        def __init__(self, nthreads: int) -> None:
            self._nthreads = int(nthreads)

        def setup(self, worker: Any) -> None:
            del worker
            mark_worker_process(True)
            isolate_ase_mpi()
            limit_threads(self._nthreads, overwrite=True)

    plugin = _ArrayFFThreadPinPlugin(threads)
    name = f"arrayff-thread-pin-{threads}"
    if hasattr(client, "register_plugin"):
        try:
            client.register_plugin(plugin, name=name)
            return
        except Exception:
            pass
    if hasattr(client, "register_worker_plugin"):
        try:
            client.register_worker_plugin(plugin, name=name)
        except Exception:
            pass


class DaskSession:
    """Manage a ``dask.distributed.Client`` (local cluster or external)."""

    def __init__(
        self,
        *,
        client: Any = None,
        address: str | None = None,
        scheduler_file: str | None = None,
        n_workers: int | None = None,
        worker_threads: int = 1,
        interface: str | None = None,
        protocol: str | None = None,
        dashboard_address: str | None = None,
        local_directory: str | None = None,
        memory_limit: str | int | float = "auto",
        client_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._ext_client = client
        self._address = address
        self._scheduler_file = scheduler_file
        self._n_workers = n_workers
        self._worker_threads = max(1, int(worker_threads))
        self._interface = interface
        self._protocol = protocol
        self._dashboard_address = dashboard_address
        self._local_directory = local_directory
        self._memory_limit = memory_limit
        self._client_kwargs = dict(client_kwargs or {})
        self.client: Any = None
        self.cluster: Any = None
        self.owns_client: bool = False
        self.owns_cluster: bool = False

    def start(self) -> Any:
        if self.client is not None:
            return self.client
        distributed = require_dask()
        if self._ext_client is not None:
            self.client = self._ext_client
            self.owns_client = False
            self.owns_cluster = False
        elif self._scheduler_file is not None:
            self.client = distributed.Client(
                scheduler_file=str(self._scheduler_file),
                **self._client_kwargs,
            )
            self.owns_client = True
            self.owns_cluster = False
        elif self._address is not None:
            self.client = distributed.Client(
                self._address,
                **self._client_kwargs,
            )
            self.owns_client = True
            self.owns_cluster = False
        else:
            nw = (
                max(1, int(self._n_workers))
                if self._n_workers is not None and int(self._n_workers) > 0
                else detect_available_cpus()
            )
            cluster_kw: dict[str, Any] = {
                "n_workers": nw,
                "threads_per_worker": 1,
                "processes": True,
                "dashboard_address": self._dashboard_address,
                "memory_limit": self._memory_limit,
            }
            if self._interface is not None:
                cluster_kw["interface"] = self._interface
            if self._protocol is not None:
                cluster_kw["protocol"] = self._protocol
            if self._local_directory is not None:
                cluster_kw["local_directory"] = self._local_directory
            self.cluster = distributed.LocalCluster(**cluster_kw)
            self.client = distributed.Client(
                self.cluster, **self._client_kwargs
            )
            self.owns_client = True
            self.owns_cluster = True

        _register_thread_plugin(self.client, self._worker_threads)
        return self.client

    def close(self) -> None:
        client = self.client
        cluster = self.cluster
        self.client = None
        self.cluster = None
        if client is not None and self.owns_client:
            try:
                client.close()
            except Exception:
                pass
        if cluster is not None and self.owns_cluster:
            try:
                cluster.close()
            except Exception:
                pass
        self.owns_client = False
        self.owns_cluster = False

    def __enter__(self) -> DaskSession:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class DaskMPISession:
    """Bootstrap a multi-node Dask cluster inside an MPI / Slurm allocation.

    Under ``dask_mpi.initialize()``, MPI rank 0 becomes the Dask scheduler,
    ranks ``2..N-1`` become Dask workers, and **only rank 1 returns** to
    execute the driver script—naturally preserving single-writer invariants
    for storage layers such as SQLite, JSONL and HDF5.
    """

    def __init__(
        self,
        *,
        worker_threads: int = 1,
        interface: str | None = None,
        protocol: str | None = None,
        local_directory: str | None = None,
        memory_limit: str | int | float = "auto",
        dashboard: bool = False,
        shutdown_on_exit: bool = False,
        wait_workers: int | None = None,
        wait_timeout: float = 120.0,
        init_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._worker_threads = max(1, int(worker_threads))
        self._interface = interface
        self._protocol = protocol
        self._local_directory = local_directory
        self._memory_limit = memory_limit
        self._dashboard = bool(dashboard)
        self._shutdown_on_exit = bool(shutdown_on_exit)
        self._wait_workers = wait_workers
        self._wait_timeout = float(wait_timeout)
        self._init_kwargs = dict(init_kwargs or {})
        self.client: Any = None
        self.owns_init: bool = False

    def start(self) -> Any:
        global _DASK_MPI_CLIENT
        if self.client is not None:
            return self.client
        dask_mpi, distributed, mpi = require_dask_mpi()
        if _DASK_MPI_CLIENT is not None:
            self.client = _DASK_MPI_CLIENT
            self.owns_init = False
            return self.client

        comm = mpi.COMM_WORLD
        size = int(comm.Get_size())
        if size < 3:
            raise ValueError(
                "dask-mpi requires at least 3 MPI ranks (1 scheduler + "
                f"1 driver/client + >=1 worker), got size={size}."
            )

        # Pre-pin BLAS/OMP/Torch threads and isolate ASE from MPI.COMM_WORLD
        # before initialize(). Rank 1 becomes the driver (keep its full thread
        # budget); rank 0 (scheduler) and ranks >= 2 (workers) are pinned via
        # limit_threads() so already-loaded threadpools never oversubscribe.
        isolate_ase_mpi()
        if int(comm.Get_rank()) != 1:
            mark_worker_process(True)
            limit_threads(self._worker_threads, overwrite=True)

        kw: dict[str, Any] = dict(self._init_kwargs)
        kw.setdefault("nthreads", 1)
        kw.setdefault("dashboard", self._dashboard)
        kw.setdefault("memory_limit", self._memory_limit)
        if self._interface is not None:
            kw["interface"] = self._interface
        if self._protocol is not None:
            kw["protocol"] = self._protocol
        if self._local_directory is not None:
            kw["local_directory"] = self._local_directory
        elif os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            kw.setdefault("local_directory", "/dev/shm")

        dask_mpi.initialize(**kw)
        # Only rank 1 reaches this point.
        client = distributed.Client()
        expected = (
            max(1, int(self._wait_workers))
            if self._wait_workers is not None
            else max(1, size - 2)
        )
        if hasattr(client, "wait_for_workers"):
            try:
                client.wait_for_workers(expected, timeout=self._wait_timeout)
            except Exception:
                pass
        # All MPI ranks already ran isolate_ase_mpi() and pinned thread env
        # vars prior to dask_mpi.initialize(), so skip the per-worker plugin
        # broadcast storm on large clusters.
        _DASK_MPI_CLIENT = client
        self.client = client
        self.owns_init = True
        return client

    def close(self) -> None:
        global _DASK_MPI_CLIENT
        client = self.client
        self.client = None
        if client is not None and self.owns_init and self._shutdown_on_exit:
            try:
                import dask_mpi  # type: ignore[import]

                send_close = getattr(dask_mpi, "send_close_signal", None)
                if callable(send_close):
                    atexit.unregister(send_close)
                else:
                    from dask_mpi import (  # type: ignore[import]
                        execute as _dm_exec,
                    )

                    sc = getattr(_dm_exec, "send_close_signal", None)
                    if callable(sc):
                        atexit.unregister(sc)
            except Exception:
                pass
            try:
                client.shutdown()
            except Exception:
                try:
                    client.close()
                except Exception:
                    pass
            if _DASK_MPI_CLIENT is client:
                _DASK_MPI_CLIENT = None
        self.owns_init = False

    def __enter__(self) -> DaskMPISession:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def bootstrap_dask_mpi(
    *,
    worker_threads: int = 1,
    interface: str | None = None,
    protocol: str | None = None,
    local_directory: str | None = None,
    memory_limit: str | int | float = "auto",
) -> Any:
    """Eagerly bootstrap ``dask-mpi`` before driver-only I/O or setup.

    When launched under MPI with ``size >= 3``, calling this before creating
    output directories, loggers, or databases ensures that rank 0 immediately
    enters the scheduler loop and ranks ``2..N-1`` enter worker loops, leaving
    only rank 1 to perform single-writer driver initialization. Returns ``None``
    when ``dask-mpi`` is unavailable or running outside a multi-rank MPI job
    (e.g. unit tests).
    """
    from arrayff.parallel.registry import dask_mpi_available

    if not dask_mpi_available():
        return None
    try:
        from mpi4py import MPI  # type: ignore[import]

        if int(MPI.COMM_WORLD.Get_size()) < 3:
            return None
    except Exception:
        return None
    session = DaskMPISession(
        worker_threads=worker_threads,
        interface=interface,
        protocol=protocol,
        local_directory=local_directory,
        memory_limit=memory_limit,
        shutdown_on_exit=False,
    )
    return session.start()


def _dask_wait_ready(
    distributed: Any,
    futures: Sequence[Any],
    *,
    max_returns: int = 16,
    timeout: float | None = None,
) -> tuple[list[Any], list[Any]]:
    futs = list(futures)
    if not futs:
        return [], []
    limit = max(1, int(max_returns))
    res = distributed.wait(
        futs, timeout=timeout, return_when="FIRST_COMPLETED"
    )
    done_set = set(res.done)
    done = [f for f in futs if f in done_set]
    pending = [f for f in futs if f not in done_set]
    if len(done) > limit:
        extra = done[limit:]
        done = done[:limit]
        pending = extra + pending
    return done, pending


class DaskExecutor(ParallelExecutor):
    """Dask Distributed / Dask-MPI Future-based executor."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        client: Any = None,
        address: str | None = None,
        scheduler_file: str | None = None,
        use_mpi: bool = False,
        worker_threads: int = 1,
        gpus_per_task: float = 0.0,
        interface: str | None = None,
        protocol: str | None = None,
        local_directory: str | None = None,
        memory_limit: str | int | float = "auto",
        dashboard_address: str | None = None,
        shutdown_mpi_on_exit: bool = False,
        reserve_driver_cpus: int = -1,
    ) -> None:
        self._use_mpi = bool(use_mpi)
        self._gpus_per_task = max(0.0, float(gpus_per_task))
        self._worker_threads = max(1, int(worker_threads))
        self._session: DaskSession | DaskMPISession
        if self._use_mpi:
            self._session = DaskMPISession(
                worker_threads=self._worker_threads,
                interface=interface,
                protocol=protocol,
                local_directory=local_directory,
                memory_limit=memory_limit,
                shutdown_on_exit=shutdown_mpi_on_exit,
            )
        else:
            req_w = (
                int(nworkers)
                if nworkers is not None and int(nworkers) > 0
                else None
            )
            self._session = DaskSession(
                client=client,
                address=address,
                scheduler_file=scheduler_file,
                n_workers=req_w,
                worker_threads=self._worker_threads,
                interface=interface,
                protocol=protocol,
                dashboard_address=dashboard_address,
                local_directory=local_directory,
                memory_limit=memory_limit,
            )
        self._client = self._session.start()
        self._nworkers = self._infer_worker_count(
            nworkers, reserve_driver_cpus=reserve_driver_cpus
        )

    def _infer_worker_count(
        self, nworkers: int | None, *, reserve_driver_cpus: int
    ) -> int:
        info = (
            self._client.scheduler_info()
            if hasattr(self._client, "scheduler_info")
            else {}
        )
        workers_map = info.get("workers") or {}
        n_connected = len(workers_map)
        if n_connected > 0:
            if nworkers is not None and int(nworkers) > 0:
                return min(int(nworkers), n_connected)
            return n_connected
        total_cpus = detect_available_cpus()
        return compute_worker_slots(
            total_cpus,
            requested_workers=nworkers,
            cpus_per_worker=1,
            reserve_driver_cpus=reserve_driver_cpus,
        )

    @property
    def client(self) -> Any:
        """Underlying ``dask.distributed.Client``."""
        return self._client

    @property
    def nworkers(self) -> int:
        return self._nworkers

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _DASK_MPI_CAPS if self._use_mpi else _DASK_CAPS

    def scatter(
        self,
        value: Any,
        *,
        broadcast: bool = True,
    ) -> BroadcastHandle[Any]:
        if isinstance(value, BroadcastHandle) and value.kind == "dask":
            return value
        fut = _scatter_one(self._client, value, broadcast=broadcast)
        return BroadcastHandle.from_dask_future(fut)

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        u_args = tuple(_unwrap_dask_arg(a) for a in args)
        u_kw = {k: _unwrap_dask_arg(v) for k, v in kwargs.items()}
        submit_kw: dict[str, Any] = {"pure": False}
        if self._gpus_per_task > 0.0:
            submit_kw["resources"] = {"GPU": self._gpus_per_task}
        return self._client.submit(fn, *u_args, **u_kw, **submit_kw)

    def get(self, future: Any) -> Any:
        return future.result()

    def cancel(self, future: Any) -> bool:
        try:
            if hasattr(future, "done") and future.done():
                return False
            self._client.cancel(future)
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
        distributed = require_dask()
        res = distributed.wait(futs, timeout=timeout, return_when=return_when)
        done_set = set(res.done)
        return (
            [f for f in futs if f in done_set],
            [f for f in futs if f not in done_set],
        )

    def wait_batch(
        self,
        futures: Sequence[Any],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        distributed = require_dask()
        return _dask_wait_ready(
            distributed, futures, max_returns=max_returns, timeout=timeout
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
        seqs = [list(it) for it in iterables]
        if not seqs or min(len(s) for s in seqs) == 0:
            return []
        n_items = min(len(s) for s in seqs)
        if chunksize is not None:
            cs = max(1, int(chunksize))
        elif n_items > max(1, self._nworkers) * 4:
            cs = _auto_chunksize(n_items, self._nworkers, None)
        else:
            cs = 1

        if cs > 1:
            rows = list(zip(*seqs, strict=False))
            chunks = [rows[i : i + cs] for i in range(0, len(rows), cs)]
            futs = [
                self._client.submit(_dask_run_chunk, fn, ch, pure=False)
                for ch in chunks
            ]
        else:
            u_seqs = [[_unwrap_dask_arg(item) for item in s] for s in seqs]
            futs = self._client.map(fn, *u_seqs, pure=False)

        if timeout is not None:
            distributed = require_dask()
            res = distributed.wait(
                futs, timeout=timeout, return_when="ALL_COMPLETED"
            )
            if res.not_done:
                for p in res.not_done:
                    self.cancel(p)
                raise TimeoutError(
                    f"DaskExecutor.map() timed out after {timeout}s."
                )
        gathered = list(self._client.gather(futs))
        if cs > 1:
            out: list[Any] = []
            for part in gathered:
                out.extend(part)
            return out
        return gathered

    def shutdown(self, wait: bool = True) -> None:
        del wait
        self._session.close()


def _dask_pool_init_slot(
    pool_id: str,
    slot: int,
    init_bundle: tuple[Callable[[int], Any], dict[str, MethodCacheSpec]],
    worker_threads: int,
) -> bool:
    mark_worker_process(True)
    isolate_ase_mpi()
    limit_threads(worker_threads, overwrite=True)
    worker_factory, cache_specs = init_bundle
    worker = worker_factory(slot)
    apply_thread_budget(worker_threads)
    _DASK_POOL_REGISTRY[(pool_id, slot)] = (worker, dict(cache_specs))
    return True


def _attach_done_callback(
    fut: Any, cb: Callable[[Any], None]
) -> bool:
    """Attach a completion callback to a Dask Future or ActorFuture."""
    add_cb = getattr(fut, "add_done_callback", None)
    if callable(add_cb):
        add_cb(cb)
        return True
    inner = getattr(fut, "_future", None)
    inner_add = getattr(inner, "add_done_callback", None)
    if callable(inner_add):
        try:
            inner_add(lambda _f, outer=fut: cb(outer))
            return True
        except Exception:
            pass
    return False


class _DaskActorWorker:
    """Direct Client<->Worker ``distributed.Actor`` wrapper (2-hop RPC)."""

    def __init__(
        self,
        slot: int,
        init_bundle: tuple[Callable[[int], Any], dict[str, MethodCacheSpec]],
        worker_threads: int,
    ) -> None:
        mark_worker_process(True)
        isolate_ase_mpi()
        limit_threads(worker_threads, overwrite=True)
        worker_factory, cache_specs = init_bundle
        self._worker = worker_factory(slot)
        apply_thread_budget(worker_threads)
        self._cache_specs = dict(cache_specs)
        self._method_cache: dict[str, Callable[..., Any]] = {}
        self._broadcasts: dict[str, Any] = {}
        self._lock = threading.Lock()

    def put_broadcast(self, key: str, value: Any) -> bool:
        with self._lock:
            self._broadcasts[key] = value
        return True

    def evict_broadcast(self, key: str) -> None:
        with self._lock:
            self._broadcasts.pop(key, None)

    def _resolve_actor_arg(self, val: Any) -> Any:
        if isinstance(val, BroadcastHandle):
            if val.kind == "dask_actor":
                if val.key in self._broadcasts:
                    return self._broadcasts[val.key]
                raise KeyError(
                    f"Dask actor broadcast handle {val.key!r} not found."
                )
            return val.resolve()
        return val

    def invoke(
        self,
        method: str,
        n_pos: int,
        kw_names: tuple[str, ...],
        cache_keys: Mapping[int | str, Any] | None,
        *flat_values: Any,
    ) -> Any:
        with self._lock:
            pos_args = tuple(
                self._resolve_actor_arg(a) for a in flat_values[:n_pos]
            )
            kw_args = {
                name: self._resolve_actor_arg(val)
                for name, val in zip(
                    kw_names, flat_values[n_pos:], strict=True
                )
            }
            spec = self._cache_specs.get(method)
            if spec is not None and cache_keys:
                if not isinstance(self._worker, WorkerCacheMixin):
                    raise TypeError(
                        f"Worker {type(self._worker).__name__} must inherit "
                        "from WorkerCacheMixin when method_cache_specs is "
                        f"configured for method {method!r}."
                    )
                pos_args, kw_args = self._worker._resolve_cached_call(
                    pos_args, kw_args, spec, cache_keys
                )
            bound = self._method_cache.get(method)
            if bound is None:
                bound = getattr(self._worker, method)
                self._method_cache[method] = bound
            return bound(*pos_args, **kw_args)

    def close(self) -> None:
        with self._lock:
            self._broadcasts.clear()
            close_fn = getattr(self._worker, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def _dask_pool_invoke(
    pool_id: str,
    slot: int,
    method: str,
    n_pos: int,
    kw_names: tuple[str, ...],
    cache_keys: Mapping[int | str, Any] | None,
    *flat_values: Any,
) -> Any:
    entry = _DASK_POOL_REGISTRY.get((pool_id, slot))
    if entry is None:
        raise _SlotUninitializedError(
            f"DaskWorkerPool slot {slot} for pool {pool_id!r} is not "
            "initialized on this worker."
        )
    worker, cache_specs = entry
    pos_args = tuple(resolve_broadcast(a) for a in flat_values[:n_pos])
    kw_args = {
        name: resolve_broadcast(val)
        for name, val in zip(kw_names, flat_values[n_pos:], strict=True)
    }
    spec = cache_specs.get(method)
    if spec is not None and cache_keys:
        if not isinstance(worker, WorkerCacheMixin):
            raise TypeError(
                f"Worker {type(worker).__name__} must inherit from "
                f"WorkerCacheMixin when method_cache_specs is configured "
                f"for method {method!r}."
            )
        pos_args, kw_args = worker._resolve_cached_call(
            pos_args, kw_args, spec, cache_keys
        )
    return getattr(worker, method)(*pos_args, **kw_args)


def _dask_pool_destroy_slot(pool_id: str, slot: int) -> None:
    entry = _DASK_POOL_REGISTRY.pop((pool_id, slot), None)
    if entry is None:
        return
    worker, _ = entry
    close_fn = getattr(worker, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _is_dask_worker_loss(exc: BaseException) -> bool:
    if isinstance(exc, _SlotUninitializedError):
        return True
    name = type(exc).__name__
    return name in (
        "KilledWorker",
        "CommClosedError",
        "WorkerLostError",
        "_SlotUninitializedError",
    )


class DaskWorkerPool:
    """Persistent stateful worker pool backed by ``dask.distributed`` / MPI.

    Avoids experimental ``distributed.Actor`` limitations by pinning one
    persistent worker instance per Dask worker address in a process-local
    registry and dispatching via ``workers=[addr], allow_other_workers=False,
    pure=False``. Full support for cache affinity, deferred mirror commit,
    ``client.scatter`` deduplication and ``KilledWorker`` slot recovery.
    """

    def __init__(
        self,
        worker_factory: Callable[[int], Any],
        size: int | None = None,
        *,
        client: Any = None,
        address: str | None = None,
        scheduler_file: str | None = None,
        use_mpi: bool = False,
        worker_threads: int = 1,
        max_inflight_per_worker: int = 1,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
        interface: str | None = None,
        protocol: str | None = None,
        local_directory: str | None = None,
        memory_limit: str | int | float = "auto",
        dashboard_address: str | None = None,
        shutdown_mpi_on_exit: bool = False,
        wait_timeout: float = 120.0,
        use_actors: bool = False,
        coalesce_ms: float = 0.0,
    ) -> None:
        self._worker_factory = worker_factory
        self._use_mpi = bool(use_mpi)
        self._worker_threads = max(1, int(worker_threads))
        self._max_per_worker = max(1, int(max_inflight_per_worker))
        self._cache_specs = dict(method_cache_specs or {})
        self._use_actors = bool(use_actors)
        self._coalesce_s = max(0.0, float(coalesce_ms)) * 1e-3
        self._pool_id = uuid.uuid4().hex
        self._session: DaskSession | DaskMPISession
        if self._use_mpi:
            self._session = DaskMPISession(
                worker_threads=self._worker_threads,
                interface=interface,
                protocol=protocol,
                local_directory=local_directory,
                memory_limit=memory_limit,
                shutdown_on_exit=shutdown_mpi_on_exit,
                wait_timeout=wait_timeout,
            )
        else:
            req_w = (
                int(size) if size is not None and int(size) > 0 else None
            )
            self._session = DaskSession(
                client=client,
                address=address,
                scheduler_file=scheduler_file,
                n_workers=req_w,
                worker_threads=self._worker_threads,
                interface=interface,
                protocol=protocol,
                dashboard_address=dashboard_address,
                local_directory=local_directory,
                memory_limit=memory_limit,
            )
        self._client = self._session.start()
        if hasattr(self._client, "wait_for_workers"):
            info0 = self._client.scheduler_info()
            if not (info0.get("workers") or {}):
                self._client.wait_for_workers(1, timeout=wait_timeout)

        worker_addrs = sorted(
            (self._client.scheduler_info().get("workers") or {}).keys()
        )
        if not worker_addrs:
            raise RuntimeError("No Dask workers connected to scheduler.")

        if size is not None and int(size) > 0:
            eff_size = min(int(size), len(worker_addrs))
        else:
            eff_size = len(worker_addrs)
        self._size = max(1, eff_size)
        self._slot_addrs: list[str] = worker_addrs[: self._size]
        self._slot_worker_lists: list[list[str]] = [
            [addr] for addr in self._slot_addrs
        ]
        self._actors: list[Any] = []
        self._actor_broadcasts: dict[str, Any] = {}
        self._generations: list[int] = [0] * self._size
        self._sched = _SlotScheduler(self._size, self._max_per_worker)
        self._mirrors = self._sched.mirrors
        # future -> (slot, gen, meta, cache_updates)
        self._pending: dict[Any, tuple[int, int, Any, list[_CacheUpdate]]] = {}
        self._ready_cond = threading.Condition(threading.Lock())
        self._ready_queue: deque[Any] = deque()
        self._has_callbacks = False
        self._no_callback_futs: set[Any] = set()
        self._closed = False
        try:
            self._init_all_slots()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def client(self) -> Any:
        return self._client

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._pending)

    @property
    def has_idle(self) -> bool:
        if self._closed:
            return False
        return self._sched.has_idle

    @property
    def idle_capacity(self) -> int:
        if self._closed:
            return 0
        return self._sched.remaining_capacity

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _DASK_MPI_CAPS if self._use_mpi else _DASK_CAPS

    def scatter(
        self, value: Any, *, broadcast: bool = True
    ) -> BroadcastHandle[Any]:
        if self._use_actors:
            if (
                isinstance(value, BroadcastHandle)
                and value.kind == "dask_actor"
                and value.key in self._actor_broadcasts
            ):
                return value
            raw_val = (
                value.resolve()
                if isinstance(value, BroadcastHandle)
                else value
            )
            if not broadcast or self._closed or not self._actors:
                return BroadcastHandle.inline(raw_val)
            key = f"dask_actor:{uuid.uuid4().hex}"
            put_futs = [
                actor.put_broadcast(key, raw_val) for actor in self._actors
            ]
            for pf in put_futs:
                pf.result()
            self._actor_broadcasts[key] = raw_val
            pool_ref = weakref.ref(self)

            def _evict_on_release(bcast_key: str) -> None:
                pool = pool_ref()
                if pool is None or pool._closed:
                    return
                pool._actor_broadcasts.pop(bcast_key, None)
                for actor in list(pool._actors):
                    try:
                        actor.evict_broadcast(bcast_key)
                    except Exception:
                        pass

            return BroadcastHandle.from_dask_actor(
                raw_val, key=key, on_release=_evict_on_release
            )
        if isinstance(value, BroadcastHandle) and value.kind == "dask":
            return value
        fut = _scatter_one(self._client, value, broadcast=broadcast)
        return BroadcastHandle.from_dask_future(fut)

    def _init_all_slots(self) -> None:
        bundle_fut = _scatter_one(
            self._client,
            (self._worker_factory, self._cache_specs),
            broadcast=True,
        )
        if self._use_actors:
            actor_futs = [
                self._client.submit(
                    _DaskActorWorker,
                    slot,
                    bundle_fut,
                    self._worker_threads,
                    workers=self._slot_worker_lists[slot],
                    allow_other_workers=False,
                    actors=True,
                )
                for slot in range(self._size)
            ]
            self._actors = list(self._client.gather(actor_futs))
            return
        init_futs = [
            self._client.submit(
                _dask_pool_init_slot,
                self._pool_id,
                slot,
                bundle_fut,
                self._worker_threads,
                workers=self._slot_worker_lists[slot],
                allow_other_workers=False,
                pure=False,
            )
            for slot in range(self._size)
        ]
        self._client.gather(init_futs)

    def _recover_slot(self, slot: int, expected_gen: int) -> None:
        if self._generations[slot] != expected_gen:
            return
        self._generations[slot] += 1
        self._sched.reset_slot(slot)
        if self._closed:
            return
        live = sorted(
            (self._client.scheduler_info().get("workers") or {}).keys()
        )
        if not live:
            return
        used = {
            addr for idx, addr in enumerate(self._slot_addrs) if idx != slot
        }
        replacement = next((a for a in live if a not in used), live[0])
        self._slot_addrs[slot] = replacement
        self._slot_worker_lists[slot] = [replacement]
        try:
            bundle = (self._worker_factory, self._cache_specs)
            if self._use_actors:
                fut = self._client.submit(
                    _DaskActorWorker,
                    slot,
                    bundle,
                    self._worker_threads,
                    workers=self._slot_worker_lists[slot],
                    allow_other_workers=False,
                    actors=True,
                )
                actor = fut.result()
                for b_key, b_val in list(self._actor_broadcasts.items()):
                    actor.put_broadcast(b_key, b_val).result()
                self._actors[slot] = actor
                return
            fut = self._client.submit(
                _dask_pool_init_slot,
                self._pool_id,
                slot,
                bundle,
                self._worker_threads,
                workers=self._slot_worker_lists[slot],
                allow_other_workers=False,
                pure=False,
            )
            fut.result()
        except Exception:
            pass

    def _on_future_done(self, fut: Any) -> None:
        """O(1) completion callback pushing finished futures to driver."""
        with self._ready_cond:
            self._ready_queue.append(fut)
            self._ready_cond.notify()

    def _submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        _attach_cb: bool = True,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise RuntimeError("DaskWorkerPool is closed.")
        spec = self._cache_specs.get(method)
        eff_preview = (
            self._sched.mirrors[0].derive_effective_keys(
                args, kwargs, spec, cache_keys
            )
            if spec is not None
            else None
        )
        slot = self._sched.pick_slot(spec, eff_preview)
        call_args, call_kwargs, eff_keys, updates = self._sched.mirrors[
            slot
        ].prepare_call(
            args,
            kwargs,
            spec,
            cache_keys,
            precomputed_keys=eff_preview,
        )
        if self._use_actors:
            # Direct Actor RPCs bypass the Dask scheduler and cannot resolve
            # raw distributed.Future arguments; keep dask_actor handles intact
            # (tiny key-only pickle) and materialize external dask handles.
            def _prep_actor_arg(val: Any) -> Any:
                if isinstance(val, BroadcastHandle) and val.kind == "dask":
                    return val.resolve()
                return val

            u_args = tuple(_prep_actor_arg(a) for a in call_args)
            u_kw = {k: _prep_actor_arg(v) for k, v in call_kwargs.items()}
            kw_names = tuple(u_kw.keys())
            flat = (*u_args, *(u_kw[k] for k in kw_names))
            eff_ck = eff_keys if (spec is not None and eff_keys) else None
            fut = self._actors[slot].invoke(
                method,
                len(u_args),
                kw_names,
                eff_ck,
                *flat,
            )
        else:
            u_args = tuple(_unwrap_dask_arg(a) for a in call_args)
            u_kw = {k: _unwrap_dask_arg(v) for k, v in call_kwargs.items()}
            kw_names = tuple(u_kw.keys())
            flat = (*u_args, *(u_kw[k] for k in kw_names))
            eff_ck = eff_keys if (spec is not None and eff_keys) else None
            fut = self._client.submit(
                _dask_pool_invoke,
                self._pool_id,
                slot,
                method,
                len(u_args),
                kw_names,
                eff_ck,
                *flat,
                workers=self._slot_worker_lists[slot],
                allow_other_workers=False,
                pure=False,
            )
        self._sched.acquire(slot, updates)
        self._pending[fut] = (slot, self._generations[slot], meta, updates)
        if _attach_cb:
            if _attach_done_callback(fut, self._on_future_done):
                self._has_callbacks = True
            else:
                self._no_callback_futs.add(fut)
        return fut

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        if timeout is not None and float(timeout) <= 0.0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        fut = self._submit(
            method,
            *args,
            meta=meta,
            cache_keys=cache_keys,
            _attach_cb=True,
            **kwargs,
        )
        if timeout is not None:
            if not hasattr(self, "_deadlines"):
                self._deadlines: dict[Any, float] = {}
            self._deadlines[fut] = time.monotonic() + float(timeout)
        return fut

    def submit_many(
        self,
        method: str,
        args_iter: Iterable[tuple[Any, ...]],
        *,
        metas: Iterable[Any] | None = None,
        cache_keys_iter: Iterable[Mapping[int | str, Any] | None] | None = None,
    ) -> list[Any]:
        """Batch-submit multiple calls to ``method``."""
        args_list = list(args_iter)
        if not args_list:
            return []
        meta_list = (
            list(metas) if metas is not None else [None] * len(args_list)
        )
        ck_list = (
            list(cache_keys_iter)
            if cache_keys_iter is not None
            else [None] * len(args_list)
        )
        return [
            self.submit(method, *a, meta=m, cache_keys=ck)
            for a, m, ck in zip(args_list, meta_list, ck_list, strict=True)
        ]

    def _pop_ready_callbacks(
        self, limit: int, timeout: float | None
    ) -> list[Any]:
        """Drain up to ``limit`` finished futures from callback queue."""
        done: list[Any] = []
        seen: set[Any] = set()
        deadline = (
            None
            if timeout is None
            else time.monotonic() + max(0.0, float(timeout))
        )
        with self._ready_cond:
            while not done:
                while self._ready_queue and len(done) < limit:
                    fut = self._ready_queue.popleft()
                    if fut in self._pending and fut not in seen:
                        seen.add(fut)
                        done.append(fut)
                if done or not self._pending:
                    break
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._ready_cond.wait(timeout=rem)
                else:
                    self._ready_cond.wait(timeout=0.05)
            # Optional short coalescing window to batch concurrent arrivals
            # into a single client.gather() round-trip on large clusters.
            if (
                done
                and self._coalesce_s > 0.0
                and len(done) < limit
                and len(self._pending) > len(done)
            ):
                c_end = time.monotonic() + self._coalesce_s
                if deadline is not None:
                    c_end = min(c_end, deadline)
                while len(done) < limit and len(self._pending) > len(done):
                    rem = c_end - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._ready_cond.wait(timeout=rem)
                    while self._ready_queue and len(done) < limit:
                        fut = self._ready_queue.popleft()
                        if fut in self._pending and fut not in seen:
                            seen.add(fut)
                            done.append(fut)
        return done

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]:
        if not self._pending:
            return []
        limit = max(1, int(max_returns))
        deadlines: dict[Any, float] = getattr(self, "_deadlines", {})
        eff_timeout = timeout
        if deadlines:
            now = time.monotonic()
            expired = [f for f, dl in list(deadlines.items()) if now >= dl]
            if expired:
                out_exp: list[tuple[Any, Any, BaseException | None]] = []
                for fut in expired[:limit]:
                    deadlines.pop(fut, None)
                    self._no_callback_futs.discard(fut)
                    entry = self._pending.pop(fut, None)
                    if entry is None:
                        continue
                    slot, gen, meta, updates = entry
                    if not self._use_actors:
                        try:
                            self._client.cancel(fut, force=True)
                        except Exception:
                            pass
                    if gen == self._generations[slot]:
                        self._sched.release(slot)
                        if updates:
                            self._sched.discard_updates(slot, updates)
                    out_exp.append(
                        (
                            None,
                            meta,
                            TimeoutError("DaskWorkerPool task timed out."),
                        )
                    )
                if out_exp:
                    return out_exp
            min_rem = max(0.0, min(deadlines.values()) - now)
            eff_timeout = (
                min_rem
                if eff_timeout is None
                else min(float(eff_timeout), min_rem)
            )
        if self._has_callbacks and not self._no_callback_futs:
            done = self._pop_ready_callbacks(limit, eff_timeout)
        elif self._use_actors:
            # Fallback when ActorFuture exposes neither add_done_callback nor
            # an inner _future: poll with short backoff (50us -> 500us).
            deadline = (
                None
                if eff_timeout is None
                else time.monotonic() + max(0.0, float(eff_timeout))
            )
            done = []
            sleep_s = 0.00005
            while not done:
                done = [
                    f for f in self._pending if hasattr(f, "done") and f.done()
                ][:limit]
                if done:
                    break
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    time.sleep(min(sleep_s, rem))
                else:
                    time.sleep(sleep_s)
                sleep_s = min(0.0005, sleep_s * 2.0)
        else:
            distributed = require_dask()
            done, _ = _dask_wait_ready(
                distributed,
                list(self._pending.keys()),
                max_returns=limit,
                timeout=eff_timeout,
            )
        if not done:
            if deadlines:
                now2 = time.monotonic()
                expired2 = [
                    f for f, dl in list(deadlines.items()) if now2 >= dl
                ]
                if expired2:
                    out_exp2: list[tuple[Any, Any, BaseException | None]] = []
                    for fut in expired2[:limit]:
                        deadlines.pop(fut, None)
                        self._no_callback_futs.discard(fut)
                        entry = self._pending.pop(fut, None)
                        if entry is None:
                            continue
                        slot, gen, meta, updates = entry
                        if not self._use_actors:
                            try:
                                self._client.cancel(fut, force=True)
                            except Exception:
                                pass
                        if gen == self._generations[slot]:
                            self._sched.release(slot)
                            if updates:
                                self._sched.discard_updates(slot, updates)
                        out_exp2.append(
                            (
                                None,
                                meta,
                                TimeoutError("DaskWorkerPool task timed out."),
                            )
                        )
                    if out_exp2:
                        return out_exp2
            return []
        entries = []
        for fut in done:
            deadlines.pop(fut, None)
            self._no_callback_futs.discard(fut)
            entries.append(self._pending.pop(fut))
        for slot, gen, _, _ in entries:
            if gen == self._generations[slot]:
                self._sched.release(slot)
        values: list[Any] | None = None
        if not self._use_actors:
            try:
                values = (
                    [done[0].result()]
                    if len(done) == 1
                    else self._client.gather(done)
                )
            except Exception:
                values = None
        if values is not None:
            out: list[tuple[Any, Any, BaseException | None]] = []
            for (slot, gen, meta, updates), val in zip(
                entries, values, strict=True
            ):
                if updates and gen == self._generations[slot]:
                    self._sched.commit_updates(slot, updates)
                out.append((val, meta, None))
            return out

        out = []
        for fut, (slot, gen, meta, updates) in zip(done, entries, strict=True):
            try:
                val = fut.result()
                if updates and gen == self._generations[slot]:
                    self._sched.commit_updates(slot, updates)
                out.append((val, meta, None))
            except Exception as exc:
                if _is_dask_worker_loss(exc):
                    self._recover_slot(slot, gen)
                elif updates and gen == self._generations[slot]:
                    self._sched.discard_updates(slot, updates)
                out.append((None, meta, exc))
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        out: list[tuple[Any, Any, BaseException | None]] = []
        while self._pending:
            out.extend(
                self.wait_batch(max_returns=len(self._pending), timeout=None)
            )
        return out

    def cancel_pending(self) -> int:
        """Cancel all pending Dask tasks."""
        return self.cancel_all(kill_running=False)

    def cancel_all(self, *, kill_running: bool = False) -> int:
        """Cancel all pending tasks; ``kill_running`` passes ``force=True``."""
        count = len(self._pending)
        if count == 0:
            return 0
        for fut, (slot, gen, _, updates) in list(self._pending.items()):
            if not self._use_actors:
                try:
                    self._client.cancel(fut, force=kill_running)
                except Exception:
                    pass
            if gen == self._generations[slot]:
                self._sched.release(slot)
                if updates:
                    self._sched.discard_updates(slot, updates)
        self._pending.clear()
        self._no_callback_futs.clear()
        if hasattr(self, "_deadlines"):
            self._deadlines.clear()
        with self._ready_cond:
            self._ready_queue.clear()
        return count

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        fut = self._submit(
            method,
            *args,
            cache_keys=cache_keys,
            _attach_cb=False,
            **kwargs,
        )
        self._no_callback_futs.discard(fut)
        slot, gen, _, updates = self._pending.pop(fut)
        try:
            val = (
                fut.result()
                if timeout is None
                else fut.result(timeout=float(timeout))
            )
            if updates and gen == self._generations[slot]:
                self._sched.commit_updates(slot, updates)
            return val
        except BaseException as exc:
            if _is_dask_worker_loss(exc):
                self._recover_slot(slot, gen)
            elif updates and gen == self._generations[slot]:
                self._sched.discard_updates(slot, updates)
            raise
        finally:
            if gen == self._generations[slot]:
                self._sched.release(slot)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._use_actors:
            for fut in list(self._pending):
                try:
                    self._client.cancel(fut)
                except Exception:
                    pass
        self._pending.clear()
        self._no_callback_futs.clear()
        with self._ready_cond:
            self._ready_queue.clear()
        self._actor_broadcasts.clear()
        skip_destroy = self._use_mpi and bool(
            getattr(self._session, "_shutdown_on_exit", False)
        )
        if not skip_destroy:
            try:
                if self._use_actors:
                    futs = [a.close() for a in self._actors]
                    close_deadline = time.monotonic() + 2.0
                    for f in futs:
                        try:
                            rem = max(0.05, close_deadline - time.monotonic())
                            f.result(timeout=rem)
                        except Exception:
                            pass
                else:
                    cleanup_futs = [
                        self._client.submit(
                            _dask_pool_destroy_slot,
                            self._pool_id,
                            slot,
                            workers=self._slot_worker_lists[slot],
                            allow_other_workers=False,
                            pure=False,
                        )
                        for slot in range(self._size)
                    ]
                    self._client.gather(cleanup_futs, errors="skip")
            except Exception:
                pass
        self._actors.clear()
        self._sched.reset_all()
        self._session.close()
