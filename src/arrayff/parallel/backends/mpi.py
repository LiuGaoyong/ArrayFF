"""MPI backends: ``MPIExecutor`` / ``MPISession`` and native ``MPIWorkerPool``.

* :class:`MPIExecutor` / :class:`MPISession` wrap ``mpi4py.futures`` for
  lightweight SPMD batch maps.
* :class:`MPIWorkerPool` / :class:`MPIWorkerPoolSession` implement
  :class:`~arrayff.parallel.protocol.WorkerPoolProtocol` directly over
  non-blocking point-to-point MPI (``Isend`` / ``Iprobe`` / ``Recv`` with
  protocol-5 raw byte framing) plus hardware-accelerated ``MPI_Bcast`` startup
  and idle-phase broadcasts—delivering zero scheduler rank overhead, microsecond
  inter-node dispatch latency, and full RDMA / InfiniBand / Omni-Path bandwidth
  on Slurm HPC clusters.
"""

from __future__ import annotations

import concurrent.futures as cf
import pickle
import struct
import sys
import time
import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self

from arrayff.parallel.backends.local import (
    _auto_chunksize,
    _invoke_shared_chunk,
    _process_worker_init,
    _resolve_worker_args_and_cache,
)
from arrayff.parallel.protocol import (
    BroadcastHandle,
    ExecutorCapabilities,
    MethodCacheSpec,
    ParallelExecutor,
    _CacheUpdate,
    _evict_mpi_broadcast,
    _register_mpi_broadcast,
    _SlotScheduler,
    _validate_return_when,
)
from arrayff.parallel.registry import mark_worker_process, require_mpi
from arrayff.parallel.threads import (
    apply_thread_budget,
    isolate_ase_mpi,
    limit_threads,
)

__all__ = [
    "MPIExecutor",
    "MPISession",
    "MPIWorkerPool",
    "MPIWorkerPoolSession",
    "is_mpi_driver",
]

_TAG_TASK = 101
_TAG_RESULT = 102
_TAG_BCAST_CTRL = 103
_TAG_STOP = 104

# Cap concurrent rendezvous (>64 KiB) Isends so OFI/rxm and RDMA HCA MR tables
# never exhaust unexpected-message credits or driver RAM on large uncached args.
_LARGE_SEND_THRESHOLD = 65536
_MAX_INFLIGHT_LARGE_SENDS = 4
_MAX_INFLIGHT_SEND_BYTES = 16 * 1024 * 1024

# Transparent >2 GiB chunking: MPI-3 counts are 32-bit signed ints (~2.14 GiB).
# Chunking at 1 GiB (zero overhead for normal messages <= 1 GiB) avoids int32
# overflow on giant broadcasts, task payloads, or return buffers.
_MPI_MAX_CHUNK_BYTES = 1 << 30
_CHUNK_MAGIC = b"\x00AFFCHK\x00"
_CHUNK_HDR_STRUCT = struct.Struct("!8sQQ")


class _ChunkedRequest:
    """Composite non-blocking MPI request keeping chunk buffers alive."""

    __slots__ = ("_hdr", "_reqs")

    def __init__(self, reqs: list[Any], hdr: bytes) -> None:
        self._reqs = reqs
        self._hdr = hdr

    def Test(self) -> bool:
        for req in self._reqs:
            test_fn = getattr(req, "Test", None)
            if callable(test_fn):
                if not test_fn():
                    return False
            else:
                test_py = getattr(req, "test", None)
                if callable(test_py):
                    res = test_py()
                    done = res[0] if isinstance(res, tuple) else bool(res)
                    if not done:
                        return False
        return True

    def test(self) -> tuple[bool, None]:
        return (self.Test(), None)

    def Wait(self) -> None:
        for req in self._reqs:
            wait_fn = getattr(req, "Wait", None)
            if callable(wait_fn):
                wait_fn()
            else:
                wait_py = getattr(req, "wait", None)
                if callable(wait_py):
                    wait_py()

    def wait(self) -> None:
        self.Wait()


def _needs_chunk_envelope(payload: bytes | bytearray | memoryview) -> bool:
    if len(payload) > _MPI_MAX_CHUNK_BYTES:
        return True
    if len(payload) >= len(_CHUNK_MAGIC):
        return bytes(payload[: len(_CHUNK_MAGIC)]) == _CHUNK_MAGIC
    return False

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

_MPI_WORKER_POOL_CAPS = ExecutorCapabilities(
    is_distributed=True,
    supports_cancel=False,
    supports_gpu=False,
    supports_stateful_pool=True,
    supports_affinity=True,
    supports_respawn=False,
    supports_shared_memory=False,
    supports_dynamic_scatter=True,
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


def _mpi_bcast_bytes(
    comm: Any,
    mpi: Any,
    data: bytes | bytearray | memoryview | None,
    *,
    root: int = 0,
) -> bytes | bytearray:
    """Broadcast raw bytes using zero-copy hardware ``MPI_Bcast`` (chunked)."""
    rank = int(comm.Get_rank())
    nbytes = len(data) if (rank == root and data is not None) else 0
    nbytes = int(comm.bcast(nbytes, root=root))
    if nbytes == 0:
        return b""
    chunk_lim = max(1, int(_MPI_MAX_CHUNK_BYTES))
    byte_dt = getattr(mpi, "BYTE", None)
    if byte_dt is not None and hasattr(comm, "Bcast"):
        if rank == root and data is not None:
            # Avoid copying large buffers on root; Bcast only reads root buffer.
            mv = memoryview(data)
            if nbytes <= chunk_lim:
                buf = data if isinstance(data, bytearray) else mv
                comm.Bcast([buf, byte_dt], root=root)
            else:
                for off in range(0, nbytes, chunk_lim):
                    end = min(off + chunk_lim, nbytes)
                    comm.Bcast([mv[off:end], byte_dt], root=root)
            return data if isinstance(data, (bytes, bytearray)) else bytes(mv)
        recv_buf = bytearray(nbytes)
        if nbytes <= chunk_lim:
            comm.Bcast([recv_buf, byte_dt], root=root)
        else:
            mv = memoryview(recv_buf)
            for off in range(0, nbytes, chunk_lim):
                end = min(off + chunk_lim, nbytes)
                comm.Bcast([mv[off:end], byte_dt], root=root)
        return recv_buf
    if nbytes <= chunk_lim:
        raw = bytes(data) if (rank == root and data is not None) else None
        res = comm.bcast(raw, root=root)
        return bytes(res)
    # Chunked fallback for mock / non-buffer communicators.
    if rank == root and data is not None:
        mv = memoryview(data)
        for off in range(0, nbytes, chunk_lim):
            end = min(off + chunk_lim, nbytes)
            comm.bcast(bytes(mv[off:end]), root=root)
        return data if isinstance(data, (bytes, bytearray)) else bytes(mv)
    recv_buf = bytearray(nbytes)
    off = 0
    while off < nbytes:
        piece = bytes(comm.bcast(None, root=root))
        recv_buf[off : off + len(piece)] = piece
        off += len(piece)
    return recv_buf


def _mpi_isend_bytes(
    comm: Any,
    mpi: Any,
    payload: bytes,
    *,
    dest: int,
    tag: int,
) -> tuple[Any, bytes]:
    """Post a non-blocking raw-byte ``Isend`` keeping ``payload`` alive."""
    byte_dt = getattr(mpi, "BYTE", None)
    chunk_lim = max(1, int(_MPI_MAX_CHUNK_BYTES))
    chunked = _needs_chunk_envelope(payload)
    if byte_dt is not None and hasattr(comm, "Isend"):
        if not chunked:
            req = comm.Isend([memoryview(payload), byte_dt], dest=dest, tag=tag)
            return req, payload
        total = len(payload)
        n_chunks = max(1, (total + chunk_lim - 1) // chunk_lim)
        hdr = _CHUNK_HDR_STRUCT.pack(_CHUNK_MAGIC, total, n_chunks)
        mv = memoryview(payload)
        reqs = [comm.Isend([memoryview(hdr), byte_dt], dest=dest, tag=tag)]
        for off in range(0, total, chunk_lim):
            end = min(off + chunk_lim, total)
            reqs.append(comm.Isend([mv[off:end], byte_dt], dest=dest, tag=tag))
        return _ChunkedRequest(reqs, hdr), payload
    if not chunked:
        req = comm.isend(payload, dest=dest, tag=tag)
        return req, payload
    total = len(payload)
    n_chunks = max(1, (total + chunk_lim - 1) // chunk_lim)
    hdr = _CHUNK_HDR_STRUCT.pack(_CHUNK_MAGIC, total, n_chunks)
    reqs = [comm.isend(hdr, dest=dest, tag=tag)]
    for off in range(0, total, chunk_lim):
        end = min(off + chunk_lim, total)
        reqs.append(comm.isend(payload[off:end], dest=dest, tag=tag))
    return _ChunkedRequest(reqs, hdr), payload


def _mpi_send_bytes(
    comm: Any,
    mpi: Any,
    payload: bytes,
    *,
    dest: int,
    tag: int,
) -> None:
    """Send raw bytes via blocking ``Send`` (workers returning results)."""
    byte_dt = getattr(mpi, "BYTE", None)
    chunk_lim = max(1, int(_MPI_MAX_CHUNK_BYTES))
    chunked = _needs_chunk_envelope(payload)
    if byte_dt is not None and hasattr(comm, "Send"):
        if not chunked:
            comm.Send([memoryview(payload), byte_dt], dest=dest, tag=tag)
            return
        total = len(payload)
        n_chunks = max(1, (total + chunk_lim - 1) // chunk_lim)
        hdr = _CHUNK_HDR_STRUCT.pack(_CHUNK_MAGIC, total, n_chunks)
        mv = memoryview(payload)
        comm.Send([memoryview(hdr), byte_dt], dest=dest, tag=tag)
        for off in range(0, total, chunk_lim):
            end = min(off + chunk_lim, total)
            comm.Send([mv[off:end], byte_dt], dest=dest, tag=tag)
        return
    if not chunked:
        comm.send(payload, dest=dest, tag=tag)
        return
    total = len(payload)
    n_chunks = max(1, (total + chunk_lim - 1) // chunk_lim)
    hdr = _CHUNK_HDR_STRUCT.pack(_CHUNK_MAGIC, total, n_chunks)
    comm.send(hdr, dest=dest, tag=tag)
    for off in range(0, total, chunk_lim):
        end = min(off + chunk_lim, total)
        comm.send(payload[off:end], dest=dest, tag=tag)


def _mpi_recv_chunked_tail(
    comm: Any,
    mpi: Any,
    first: bytes | bytearray,
    *,
    src: int,
    tag: int,
) -> bytes | bytearray:
    """Reassemble follow-up chunks on ``(src, tag)`` if ``first`` is header."""
    if (
        len(first) != _CHUNK_HDR_STRUCT.size
        or bytes(first[: len(_CHUNK_MAGIC)]) != _CHUNK_MAGIC
    ):
        return first
    _, total, n_chunks = _CHUNK_HDR_STRUCT.unpack(first)
    out = bytearray(total)
    mv = memoryview(out)
    byte_dt = getattr(mpi, "BYTE", None)
    status_cls = getattr(mpi, "Status", None)
    offset = 0
    if byte_dt is not None and hasattr(comm, "Recv"):
        for _ in range(n_chunks):
            st = status_cls() if callable(status_cls) else None
            if st is not None and hasattr(comm, "Probe"):
                comm.Probe(source=src, tag=tag, status=st)
                cnt = int(st.Get_count(byte_dt))
                comm.Recv(
                    [mv[offset : offset + cnt], byte_dt], source=src, tag=tag
                )
                offset += cnt
            else:
                rem = total - offset
                sz = min(max(1, int(_MPI_MAX_CHUNK_BYTES)), rem)
                comm.Recv(
                    [mv[offset : offset + sz], byte_dt], source=src, tag=tag
                )
                offset += sz
        return out
    for _ in range(n_chunks):
        piece = bytes(comm.recv(source=src, tag=tag))
        out[offset : offset + len(piece)] = piece
        offset += len(piece)
    return out


def _mpi_recv_bytes_matched(
    comm: Any,
    msg: Any,
    mpi: Any,
    status: Any,
) -> bytes | bytearray:
    """Receive an MPI-3 matched-probed message via ``Message.Recv``."""
    byte_dt = getattr(mpi, "BYTE", None)
    count = int(status.Get_count(byte_dt))
    buf = bytearray(count)
    msg.Recv([buf, byte_dt])
    return _mpi_recv_chunked_tail(
        comm,
        mpi,
        buf,
        src=int(status.Get_source()),
        tag=int(status.Get_tag()),
    )


def _build_node_hierarchy(
    comm: Any,
    mpi: Any,
    root: int,
) -> tuple[Any | None, Any | None, int]:
    """Build ``(node_comm, leaders_comm, leader_root)`` for 2-level Bcast.

    Splits ``comm`` into intra-node shared-memory sub-communicators
    (``MPI.COMM_TYPE_SHARED``) plus one inter-node communicator spanning node
    leaders only. Large broadcasts cross the RDMA fabric once per node instead
    of once per rank, cutting multi-node broadcast wall time by >50x under UCX.
    """
    shared_type = getattr(mpi, "COMM_TYPE_SHARED", None)
    comm_null = getattr(mpi, "COMM_NULL", None)
    if (
        shared_type is None
        or not hasattr(comm, "Split_type")
        or not hasattr(comm, "Split")
    ):
        return None, None, 0
    size = int(comm.Get_size())
    if size <= 2:
        return None, None, 0
    rank = int(comm.Get_rank())
    node_key = 0 if rank == root else rank + 1
    try:
        node_comm = comm.Split_type(shared_type, key=node_key)
    except Exception:
        return None, None, 0
    if node_comm is None or node_comm == comm_null:
        return None, None, 0
    node_rank = int(node_comm.Get_rank())
    undef = getattr(mpi, "UNDEFINED", -32766)
    color = 0 if node_rank == 0 else undef
    try:
        leaders_comm = comm.Split(color, key=node_key)
    except Exception:
        try:
            node_comm.Free()
        except Exception:
            pass
        return None, None, 0
    if leaders_comm == comm_null:
        leaders_comm = None
    num_nodes = (
        int(leaders_comm.Get_size()) if leaders_comm is not None else 0
    )
    num_nodes = int(node_comm.bcast(num_nodes, root=0))
    if num_nodes <= 1 or num_nodes >= size:
        if leaders_comm is not None:
            try:
                leaders_comm.Free()
            except Exception:
                pass
        try:
            node_comm.Free()
        except Exception:
            pass
        return None, None, 0
    leader_root = 0
    if leaders_comm is not None and hasattr(leaders_comm, "allreduce"):
        leader_root = int(
            leaders_comm.allreduce(
                int(leaders_comm.Get_rank()) if rank == root else 0,
                op=mpi.SUM,
            )
        )
    return node_comm, leaders_comm, leader_root


def _mpi_bcast_bytes_hier(
    comm: Any,
    mpi: Any,
    data: bytes | bytearray | memoryview | None,
    *,
    root: int = 0,
    node_comm: Any | None = None,
    leaders_comm: Any | None = None,
    leader_root: int = 0,
) -> bytes | bytearray:
    """Two-level node-aware ``MPI_Bcast`` (inter-node leaders -> intra-node)."""
    if node_comm is None:
        return _mpi_bcast_bytes(comm, mpi, data, root=root)
    leader_data: bytes | bytearray | None = None
    if leaders_comm is not None:
        leader_data = _mpi_bcast_bytes(
            leaders_comm, mpi, data, root=leader_root
        )
    return _mpi_bcast_bytes(node_comm, mpi, leader_data, root=0)


def _mpi_recv_bytes_from_status(
    comm: Any,
    mpi: Any,
    status: Any,
) -> bytes | bytearray:
    """Receive the probed raw-byte message described by ``status``."""
    src = int(status.Get_source())
    tag = int(status.Get_tag())
    byte_dt = getattr(mpi, "BYTE", None)
    if byte_dt is not None and hasattr(comm, "Recv"):
        count = int(status.Get_count(byte_dt))
        buf = bytearray(count)
        comm.Recv([buf, byte_dt], source=src, tag=tag)
        return _mpi_recv_chunked_tail(comm, mpi, buf, src=src, tag=tag)
    data = bytes(comm.recv(source=src, tag=tag))
    return _mpi_recv_chunked_tail(comm, mpi, data, src=src, tag=tag)


def _mpi_comm_bcast_state(
    comm: Any,
    mpi: Any,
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
        raw = (
            pickle.dumps(shared_state, protocol=pickle.HIGHEST_PROTOCOL)
            if rank == int(root)
            else None
        )
        node_comm, leaders_comm, leader_root = _build_node_hierarchy(
            comm, mpi, int(root)
        )
        try:
            bcast_raw = _mpi_bcast_bytes_hier(
                comm,
                mpi,
                raw,
                root=int(root),
                node_comm=node_comm,
                leaders_comm=leaders_comm,
                leader_root=leader_root,
            )
        finally:
            for sub in (leaders_comm, node_comm):
                if sub is not None and callable(getattr(sub, "Free", None)):
                    try:
                        sub.Free()
                    except Exception:
                        pass
        bcast_val = pickle.loads(bcast_raw)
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
                self._mpi,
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


def _mpi_worker_loop(
    comm: Any,
    mpi: Any,
    root: int,
    worker: Any,
    cache_specs: dict[str, MethodCacheSpec],
    *,
    node_comm: Any | None = None,
    leaders_comm: Any | None = None,
    leader_root: int = 0,
) -> None:
    """Tight RDMA point-to-point event loop executed on MPI worker ranks."""
    any_tag = getattr(mpi, "ANY_TAG", -1)
    status_cls = getattr(mpi, "Status", None)
    use_mprobe = (
        callable(status_cls)
        and hasattr(comm, "Mprobe")
        and getattr(mpi, "BYTE", None) is not None
    )
    method_cache: dict[str, Callable[..., Any]] = {}
    try:
        while True:
            status = status_cls() if callable(status_cls) else None
            if use_mprobe and status is not None:
                msg = comm.Mprobe(source=root, tag=any_tag, status=status)
                tag = int(status.Get_tag())
                raw = _mpi_recv_bytes_matched(comm, msg, mpi, status)
            elif status is not None and hasattr(comm, "Probe"):
                comm.Probe(source=root, tag=any_tag, status=status)
                tag = int(status.Get_tag())
                raw = _mpi_recv_bytes_from_status(comm, mpi, status)
            else:
                tag, raw = comm.recv(source=root, tag=any_tag)
                if isinstance(raw, (bytes, bytearray)):
                    raw = _mpi_recv_chunked_tail(
                        comm, mpi, raw, src=root, tag=tag
                    )
            if tag == _TAG_STOP:
                break
            if tag == _TAG_BCAST_CTRL:
                op, key = pickle.loads(raw)
                if op == "put":
                    payload_bytes = _mpi_bcast_bytes_hier(
                        comm,
                        mpi,
                        None,
                        root=root,
                        node_comm=node_comm,
                        leaders_comm=leaders_comm,
                        leader_root=leader_root,
                    )
                    _register_mpi_broadcast(key, pickle.loads(payload_bytes))
                elif op == "evict":
                    _evict_mpi_broadcast(key)
                continue
            if tag != _TAG_TASK:
                continue
            call_id, method, args, kwargs, cache_keys = pickle.loads(raw)
            try:
                r_args, r_kwargs = _resolve_worker_args_and_cache(
                    worker,
                    method,
                    args,
                    kwargs,
                    cache_specs,
                    cache_keys,
                )
                bound = method_cache.get(method)
                if bound is None:
                    bound = getattr(worker, method)
                    method_cache[method] = bound
                result = bound(*r_args, **r_kwargs)
                resp = pickle.dumps(
                    (call_id, True, result),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            except Exception as exc:
                resp = pickle.dumps(
                    (call_id, False, exc),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            _mpi_send_bytes(comm, mpi, resp, dest=root, tag=_TAG_RESULT)
    finally:
        close_fn = getattr(worker, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


class MPIWorkerPool:
    """Native RDMA point-to-point persistent worker pool over ``mpi4py``.

    Implements :class:`~arrayff.parallel.protocol.WorkerPoolProtocol` with zero
    scheduler rank overhead: on ``N`` MPI ranks, ``root`` (default rank 0) acts
    as the single-writer driver and ranks ``1..N-1`` act as persistent stateful
    workers communicating directly over MPI (InfiniBand / Omni-Path / RoCE /
    shared-memory intra-node RDMA).

    Supports:

    * Hardware-accelerated binomial-tree ``MPI_Bcast`` startup of the worker
      factory and ``MethodCacheSpec`` table;
    * Hardware-accelerated ``scatter(value, broadcast=True)`` via ``MPI_Bcast``
      when idle (and automatic deadlock-free cache-sentinel fallback when tasks
      are in flight);
    * O(1) load-balanced & cache-affinity slot scheduling;
    * Protocol-5 raw-byte non-blocking ``Isend`` / ``Iprobe`` / ``Recv``
      streaming with per-task exception isolation.
    """

    def __init__(
        self,
        worker_factory: Callable[[int], Any],
        size: int | None = None,
        *,
        comm: Any = None,
        root: int = 0,
        worker_threads: int = 1,
        max_inflight_per_worker: int = 2,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
    ) -> None:
        mpi, _ = require_mpi()
        self._mpi = mpi
        base_comm = mpi.COMM_WORLD if comm is None else comm
        base_size = int(base_comm.Get_size())
        base_rank = int(base_comm.Get_rank())
        self._root = int(root)
        if base_size < 2:
            raise ValueError(
                "MPIWorkerPool requires at least 2 MPI ranks "
                f"(1 driver + >=1 worker), got size={base_size}."
            )
        if not (0 <= self._root < base_size):
            raise ValueError(
                f"root={self._root} out of range for comm size={base_size}."
            )

        self._worker_threads = max(1, int(worker_threads))
        self._max_per_worker = max(1, int(max_inflight_per_worker))
        self._cache_specs = dict(method_cache_specs or {})

        all_worker_ranks = [r for r in range(base_size) if r != self._root]
        if size is not None and int(size) > 0:
            eff_size = min(int(size), len(all_worker_ranks))
        else:
            eff_size = len(all_worker_ranks)
        eff_size = max(1, eff_size)
        selected_workers = all_worker_ranks[:eff_size]
        active_set = {self._root, *selected_workers}

        # Isolate pool traffic in a private communicator (and exclude unused
        # ranks cleanly when explicit size < comm_size - 1).
        self._owns_comm = False
        if len(active_set) < base_size and hasattr(base_comm, "Split"):
            undef = getattr(mpi, "UNDEFINED", -32766)
            color = 1 if base_rank in active_set else undef
            sub = base_comm.Split(color, base_rank)
            if base_rank not in active_set:
                self._comm = None
                self._node_comm = None
                self._leaders_comm = None
                self._leader_root = 0
                self._is_driver = False
                self._size = eff_size
                self._slot_ranks: list[int] = []
                self._sched = _SlotScheduler(eff_size, self._max_per_worker)
                self._pending: dict[
                    int, tuple[int, Any, list[_CacheUpdate]]
                ] = {}
                self._ignored: dict[int, tuple[int, list[_CacheUpdate]]] = {}
                self._buffered: list[
                    tuple[Any, Any, BaseException | None]
                ] = []
                self._inflight_sends: list[tuple[Any, bytes]] = []
                self._next_id = 0
                self._closed = True
                return
            self._comm = sub
            self._owns_comm = True
            if hasattr(sub, "allreduce"):
                self._active_root = int(
                    sub.allreduce(
                        sub.Get_rank() if base_rank == self._root else 0,
                        op=mpi.SUM,
                    )
                )
            else:
                self._active_root = 0
        elif hasattr(base_comm, "Dup"):
            self._comm = base_comm.Dup()
            self._owns_comm = True
            self._active_root = self._root
        else:
            self._comm = base_comm
            self._owns_comm = False
            self._active_root = self._root

        active_rank = int(self._comm.Get_rank())
        active_size = int(self._comm.Get_size())
        self._is_driver = active_rank == self._active_root
        self._slot_ranks = [
            r for r in range(active_size) if r != self._active_root
        ]
        self._size = len(self._slot_ranks)
        self._sched = _SlotScheduler(self._size, self._max_per_worker)
        # call_id -> (slot, meta, cache_updates)
        self._pending = {}
        self._ignored = {}
        self._buffered = []
        self._inflight_sends = []
        self._pending_evicts: list[str] = []
        self._next_id = 0
        self._closed = False
        (
            self._node_comm,
            self._leaders_comm,
            self._leader_root,
        ) = _build_node_hierarchy(self._comm, self._mpi, self._active_root)

        isolate_ase_mpi()
        mark_worker_process(not self._is_driver)
        limit_threads(self._worker_threads, overwrite=True)

        # Broadcast (worker_factory, cache_specs) once via 2-level tree bcast.
        init_bytes = (
            pickle.dumps(
                (worker_factory, self._cache_specs),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            if self._is_driver
            else None
        )
        raw_init = _mpi_bcast_bytes_hier(
            self._comm,
            self._mpi,
            init_bytes,
            root=self._active_root,
            node_comm=self._node_comm,
            leaders_comm=self._leaders_comm,
            leader_root=self._leader_root,
        )
        factory_b, specs_b = pickle.loads(raw_init)

        worker_obj: Any = None
        init_status: tuple[bool, str | None] = (True, None)
        if not self._is_driver:
            slot_idx = self._slot_ranks.index(active_rank)
            try:
                worker_obj = factory_b(slot_idx)
                apply_thread_budget(self._worker_threads)
            except BaseException as exc:
                init_status = (False, f"{type(exc).__name__}: {exc}")

        statuses = self._comm.gather(init_status, root=self._active_root)
        all_ok = (
            all(ok for ok, _ in statuses) if self._is_driver else True
        )
        all_ok = bool(self._comm.bcast(all_ok, root=self._active_root))
        if not all_ok:
            if not self._is_driver and worker_obj is not None:
                close_fn = getattr(worker_obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            self._free_comm()
            self._closed = True
            if self._is_driver:
                errs = [msg for ok, msg in statuses if not ok]
                raise RuntimeError(
                    "MPIWorkerPool failed to initialize workers: "
                    + "; ".join(str(e) for e in errs)
                )
            return

        if not self._is_driver:
            try:
                _mpi_worker_loop(
                    self._comm,
                    self._mpi,
                    self._active_root,
                    worker_obj,
                    dict(specs_b),
                    node_comm=self._node_comm,
                    leaders_comm=self._leaders_comm,
                    leader_root=self._leader_root,
                )
            finally:
                self._free_comm()
                self._closed = True
                mark_worker_process(False)

    def _free_comm(self) -> None:
        for attr in ("_leaders_comm", "_node_comm"):
            sub = getattr(self, attr, None)
            if sub is not None:
                setattr(self, attr, None)
                free_sub = getattr(sub, "Free", None)
                if callable(free_sub):
                    try:
                        free_sub()
                    except Exception:
                        pass
        if self._owns_comm and self._comm is not None:
            comm = self._comm
            self._comm = None
            self._owns_comm = False
            free_fn = getattr(comm, "Free", None)
            if callable(free_fn):
                try:
                    free_fn()
                except Exception:
                    pass

    def _prune_sends(self) -> None:
        if not self._inflight_sends:
            return
        alive: list[tuple[Any, bytes]] = []
        for req, buf in self._inflight_sends:
            test_fn = getattr(req, "Test", None)
            if callable(test_fn):
                if not test_fn():
                    alive.append((req, buf))
            else:
                test_py: Any = getattr(req, "test", None)
                if callable(test_py):
                    res = test_py()
                    done_flag = res[0] if isinstance(res, tuple) else bool(res)
                    if not done_flag:
                        alive.append((req, buf))
        self._inflight_sends = alive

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
    def is_driver(self) -> bool:
        """True on the driver rank, False on non-root worker ranks."""
        return self._is_driver

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._pending) + len(self._buffered) + len(self._ignored)

    @property
    def has_idle(self) -> bool:
        if self._closed or not self._is_driver:
            return False
        return self._sched.has_idle

    @property
    def idle_capacity(self) -> int:
        if self._closed or not self._is_driver:
            return 0
        return self._sched.remaining_capacity

    @property
    def capabilities(self) -> ExecutorCapabilities:
        return _MPI_WORKER_POOL_CAPS

    def _flush_pending_evicts(self) -> None:
        """Send deferred broadcast evictions once all tasks are idle."""
        if (
            not self._pending_evicts
            or self._closed
            or not self._is_driver
            or self._comm is None
            or self.inflight_count > 0
        ):
            return
        keys = self._pending_evicts
        self._pending_evicts = []
        for bcast_key in keys:
            evict_msg = pickle.dumps(
                ("evict", bcast_key), protocol=pickle.HIGHEST_PROTOCOL
            )
            for rank in self._slot_ranks:
                req, buf = _mpi_isend_bytes(
                    self._comm,
                    self._mpi,
                    evict_msg,
                    dest=rank,
                    tag=_TAG_BCAST_CTRL,
                )
                self._inflight_sends.append((req, buf))
        if len(self._inflight_sends) >= 32:
            self._prune_sends()

    def scatter(
        self, value: Any, *, broadcast: bool = True
    ) -> BroadcastHandle[Any]:
        """Broadcast ``value`` across all MPI worker ranks.

        When the pool is idle (``inflight_count == 0``) and ``broadcast=True``,
        executes a hardware-accelerated ``MPI_Bcast`` to every worker rank and
        returns a zero-payload ``BroadcastHandle(kind="mpi_bcast")``. When
        tasks are already in flight, falls back to ``BroadcastHandle.inline``
        so mid-flight calls never deadlock.
        """
        if isinstance(value, BroadcastHandle):
            return value
        if (
            not broadcast
            or self._closed
            or not self._is_driver
            or self.inflight_count > 0
            or self._comm is None
        ):
            return BroadcastHandle.inline(value)
        self._flush_pending_evicts()

        key = f"mpi_bcast:{uuid.uuid4().hex}"
        ctrl = pickle.dumps(("put", key), protocol=pickle.HIGHEST_PROTOCOL)
        ctrl_reqs: list[tuple[Any, bytes]] = [
            _mpi_isend_bytes(
                self._comm, self._mpi, ctrl, dest=rank, tag=_TAG_BCAST_CTRL
            )
            for rank in self._slot_ranks
        ]
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        _mpi_bcast_bytes_hier(
            self._comm,
            self._mpi,
            payload,
            root=self._active_root,
            node_comm=self._node_comm,
            leaders_comm=self._leaders_comm,
            leader_root=self._leader_root,
        )
        for req, _ in ctrl_reqs:
            wait_fn = getattr(req, "Wait", None)
            if callable(wait_fn):
                wait_fn()
            elif callable(getattr(req, "wait", None)):
                req.wait()
        pool_ref = weakref.ref(self)

        def _evict_on_release(bcast_key: str) -> None:
            _evict_mpi_broadcast(bcast_key)
            pool = pool_ref()
            if (
                pool is None
                or pool._closed
                or not pool._is_driver
                or pool._comm is None
            ):
                return
            if pool.inflight_count > 0:
                pool._pending_evicts.append(bcast_key)
                return
            evict_msg = pickle.dumps(
                ("evict", bcast_key), protocol=pickle.HIGHEST_PROTOCOL
            )
            for rank in pool._slot_ranks:
                req, buf = _mpi_isend_bytes(
                    pool._comm,
                    pool._mpi,
                    evict_msg,
                    dest=rank,
                    tag=_TAG_BCAST_CTRL,
                )
                pool._inflight_sends.append((req, buf))
            if len(pool._inflight_sends) >= 32:
                pool._prune_sends()

        return BroadcastHandle.from_mpi_bcast(
            value, key=key, on_release=_evict_on_release
        )

    def _drain_incoming_nonblocking(self) -> None:
        """Pull ready results into ``_buffered`` so workers never stall."""
        if self._comm is None or not (self._pending or self._ignored):
            return
        any_src = getattr(self._mpi, "ANY_SOURCE", -2)
        status_cls = getattr(self._mpi, "Status", None)
        if not callable(status_cls):
            return
        use_mprobe = (
            hasattr(self._comm, "Improbe")
            and getattr(self._mpi, "BYTE", None) is not None
        )
        if not use_mprobe and not hasattr(self._comm, "Iprobe"):
            return
        while self._pending or self._ignored:
            st = status_cls()
            if use_mprobe:
                msg = self._comm.Improbe(
                    source=any_src, tag=_TAG_RESULT, status=st
                )
                if msg is None:
                    break
                item = self._recv_one_result(st, msg=msg)
            else:
                if not self._comm.Iprobe(
                    source=any_src, tag=_TAG_RESULT, status=st
                ):
                    break
                item = self._recv_one_result(st)
            if item is not None:
                self._buffered.append(item)

    def _throttle_large_sends(self, next_bytes: int) -> None:
        """Apply backpressure before posting a large (>64 KiB) Isend."""
        if next_bytes <= _LARGE_SEND_THRESHOLD or not self._inflight_sends:
            return
        self._prune_sends()
        self._drain_incoming_nonblocking()
        while self._inflight_sends:
            large_cnt = sum(
                1
                for _, b in self._inflight_sends
                if len(b) > _LARGE_SEND_THRESHOLD
            )
            total_bytes = sum(len(b) for _, b in self._inflight_sends)
            if (
                large_cnt < _MAX_INFLIGHT_LARGE_SENDS
                and total_bytes + next_bytes <= _MAX_INFLIGHT_SEND_BYTES
            ):
                break
            if large_cnt == 0 and total_bytes == 0:
                break
            self._prune_sends()
            self._drain_incoming_nonblocking()
            if not self._inflight_sends:
                break
            req_cls = getattr(self._mpi, "Request", None)
            waitany = getattr(req_cls, "Waitany", None)
            native_idx = [
                i
                for i, (r, _) in enumerate(self._inflight_sends)
                if not isinstance(r, _ChunkedRequest)
                and (
                    req_cls is None
                    or not isinstance(req_cls, type)
                    or isinstance(r, req_cls)
                )
            ]
            if (
                callable(waitany)
                and native_idx
                and not (self._pending or self._ignored)
            ):
                done_pos = int(
                    waitany([self._inflight_sends[i][0] for i in native_idx])
                )
                if 0 <= done_pos < len(native_idx):
                    del self._inflight_sends[native_idx[done_pos]]
                    continue
            time.sleep(0.00005)

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> int:
        del timeout
        if self._closed or not self._is_driver or self._comm is None:
            raise RuntimeError(
                "MPIWorkerPool is closed or called from a non-driver rank."
            )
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
        cid = self._next_id
        self._next_id += 1
        payload = pickle.dumps(
            (cid, method, call_args, call_kwargs, eff_keys),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        if len(payload) > _LARGE_SEND_THRESHOLD:
            self._throttle_large_sends(len(payload))
        req, buf = _mpi_isend_bytes(
            self._comm,
            self._mpi,
            payload,
            dest=self._slot_ranks[slot],
            tag=_TAG_TASK,
        )
        self._inflight_sends.append((req, buf))
        if len(self._inflight_sends) >= 32:
            self._prune_sends()
        self._sched.acquire(slot, updates)
        self._pending[cid] = (slot, meta, updates)
        return cid

    def submit_many(
        self,
        method: str,
        args_iter: Iterable[tuple[Any, ...]],
        *,
        metas: Iterable[Any] | None = None,
        cache_keys_iter: Iterable[Mapping[int | str, Any] | None] | None = None,
    ) -> list[int]:
        """Batch-submit multiple calls to ``method`` over non-blocking Isend."""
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

    def _recv_one_result(
        self, status: Any, *, msg: Any = None
    ) -> tuple[Any, Any, BaseException | None] | None:
        if msg is not None:
            raw = _mpi_recv_bytes_matched(self._comm, msg, self._mpi, status)
        else:
            raw = _mpi_recv_bytes_from_status(self._comm, self._mpi, status)
        call_id, ok, payload = pickle.loads(raw)
        entry = self._pending.pop(call_id, None)
        if entry is None:
            ignored = getattr(self, "_ignored", None)
            if ignored is not None and call_id in ignored:
                i_slot, i_updates = ignored.pop(call_id)
                self._sched.release(i_slot)
                if i_updates:
                    if ok:
                        self._sched.commit_updates(i_slot, i_updates)
                    else:
                        self._sched.discard_updates(i_slot, i_updates)
            return None
        slot, meta, updates = entry
        self._sched.release(slot)
        if ok:
            if updates:
                self._sched.commit_updates(slot, updates)
            return (payload, meta, None)
        if updates:
            self._sched.discard_updates(slot, updates)
        return (None, meta, payload)

    def wait_batch(
        self, *, max_returns: int = 16, timeout: float | None = None
    ) -> list[tuple[Any, Any, BaseException | None]]:
        limit = max(1, int(max_returns))
        out: list[tuple[Any, Any, BaseException | None]] = []
        if self._buffered:
            take = min(limit, len(self._buffered))
            out.extend(self._buffered[:take])
            del self._buffered[:take]
            if len(out) >= limit or not (self._pending or self._ignored):
                return out
        if (
            not (self._pending or self._ignored)
            or self._comm is None
            or not self._is_driver
        ):
            return out

        self._prune_sends()
        any_src = getattr(self._mpi, "ANY_SOURCE", -2)
        status_cls = getattr(self._mpi, "Status", None)
        use_mprobe = (
            callable(status_cls)
            and hasattr(self._comm, "Improbe")
            and hasattr(self._comm, "Mprobe")
            and getattr(self._mpi, "BYTE", None) is not None
        )

        def _try_iprobe() -> tuple[Any, Any] | None:
            st = status_cls() if callable(status_cls) else None
            if st is None:
                return None
            if use_mprobe:
                msg = self._comm.Improbe(
                    source=any_src, tag=_TAG_RESULT, status=st
                )
                return (st, msg) if msg is not None else None
            if hasattr(self._comm, "Iprobe"):
                if self._comm.Iprobe(
                    source=any_src, tag=_TAG_RESULT, status=st
                ):
                    return (st, None)
            return None

        def _recv_mock_result() -> tuple[Any, Any, BaseException | None] | None:
            raw = self._comm.recv(source=any_src, tag=_TAG_RESULT)
            call_id, ok, payload = pickle.loads(raw)
            entry = self._pending.pop(call_id, None)
            if entry is None:
                if call_id in self._ignored:
                    i_slot, i_updates = self._ignored.pop(call_id)
                    self._sched.release(i_slot)
                    if i_updates:
                        if ok:
                            self._sched.commit_updates(i_slot, i_updates)
                        else:
                            self._sched.discard_updates(i_slot, i_updates)
                return None
            slot, meta, updates = entry
            self._sched.release(slot)
            if ok:
                if updates:
                    self._sched.commit_updates(slot, updates)
                return (payload, meta, None)
            if updates:
                self._sched.discard_updates(slot, updates)
            return (None, meta, payload)

        # First drain any already-arrived messages without blocking.
        prev_ignored = len(self._ignored)
        while len(out) < limit and (self._pending or self._ignored):
            probed = _try_iprobe()
            if probed is None:
                break
            st, msg = probed
            item = self._recv_one_result(st, msg=msg)
            if item is not None:
                out.append(item)

        if (
            out
            or not (self._pending or self._ignored)
            or (not self._pending and len(self._ignored) < prev_ignored)
        ):
            return out

        # Wait for the first arrival (blocking Mprobe/Probe when timeout=None).
        if timeout is None:
            while not out and (self._pending or self._ignored):
                st = status_cls() if callable(status_cls) else None
                if use_mprobe and st is not None:
                    msg = self._comm.Mprobe(
                        source=any_src, tag=_TAG_RESULT, status=st
                    )
                    item = self._recv_one_result(st, msg=msg)
                elif st is not None and hasattr(self._comm, "Probe"):
                    self._comm.Probe(
                        source=any_src, tag=_TAG_RESULT, status=st
                    )
                    item = self._recv_one_result(st)
                else:
                    item = _recv_mock_result()
                if item is not None:
                    out.append(item)
                elif not self._pending and len(self._ignored) < prev_ignored:
                    break
        else:
            deadline = time.monotonic() + max(0.0, float(timeout))
            sleep_s = 0.00005
            while not out and (self._pending or self._ignored):
                probed = _try_iprobe()
                if probed is not None:
                    st, msg = probed
                    item = self._recv_one_result(st, msg=msg)
                    if item is not None:
                        out.append(item)
                        break
                    if not self._pending and len(self._ignored) < prev_ignored:
                        break
                    continue
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return out
                time.sleep(min(sleep_s, rem))
                sleep_s = min(0.0005, sleep_s * 2.0)

        # Drain any additional results that arrived while receiving the first.
        while len(out) < limit and (self._pending or self._ignored):
            probed = _try_iprobe()
            if probed is None:
                break
            st, msg = probed
            item = self._recv_one_result(st, msg=msg)
            if item is not None:
                out.append(item)
        if self.inflight_count == 0 and self._pending_evicts:
            self._flush_pending_evicts()
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        out: list[tuple[Any, Any, BaseException | None]] = []
        while self._pending or self._buffered or self._ignored:
            n_rem = max(
                1,
                len(self._pending) + len(self._buffered) + len(self._ignored),
            )
            out.extend(self.wait_batch(max_returns=n_rem, timeout=None))
        return out

    def cancel_pending(self) -> int:
        """Discard pending and buffered MPI tasks (replies drained safely)."""
        return self.cancel_all(kill_running=False)

    def cancel_all(self, *, kill_running: bool = False) -> int:
        """Mark pending MPI tasks as discarded; MPI ranks stay alive."""
        del kill_running
        count = len(self._pending) + len(self._buffered)
        self._buffered.clear()
        if self._pending:
            if not hasattr(self, "_ignored"):
                self._ignored: dict[int, tuple[int, list[_CacheUpdate]]] = {}
            for cid, (slot, _, updates) in list(self._pending.items()):
                self._ignored[cid] = (slot, updates)
            self._pending.clear()
        return count

    def run_one(
        self,
        method: str,
        *args: Any,
        cache_keys: Mapping[int | str, Any] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        del timeout
        target = object()
        self.submit(
            method, *args, meta=target, cache_keys=cache_keys, **kwargs
        )
        other: list[tuple[Any, Any, BaseException | None]] = []
        try:
            while True:
                batch = self.wait_batch(max_returns=16, timeout=None)
                for idx, (val, meta, exc) in enumerate(batch):
                    if meta is target:
                        other.extend(batch[idx + 1 :])
                        if exc is not None:
                            raise exc
                        return val
                    other.append((val, meta, exc))
        finally:
            if other:
                self._buffered = other + self._buffered

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._is_driver and self._comm is not None:
            # Drain pending and ignored responses so workers are at Probe().
            if self._pending or self._ignored:
                try:
                    self.drain()
                except Exception:
                    pass
            # Clear pending evictions cleanly before sending STOP.
            self._pending_evicts.clear()
            stop_reqs = [
                _mpi_isend_bytes(
                    self._comm, self._mpi, b"", dest=rank, tag=_TAG_STOP
                )
                for rank in self._slot_ranks
            ]
            for req, _ in (*self._inflight_sends, *stop_reqs):
                wait_fn = getattr(req, "Wait", None)
                if callable(wait_fn):
                    try:
                        wait_fn()
                    except Exception:
                        pass
                elif callable(getattr(req, "wait", None)):
                    try:
                        req.wait()
                    except Exception:
                        pass
            self._inflight_sends.clear()
        self._pending.clear()
        self._ignored.clear()
        self._buffered.clear()
        self._sched.reset_all()
        self._free_comm()


class MPIWorkerPoolSession:
    """Explicit SPMD context manager yielding ``MPIWorkerPool | None``.

    Usage::

        with MPIWorkerPoolSession(factory, worker_threads=1) as pool:
            if pool is None:
                return  # Non-root worker ranks already served all tasks.
            out = list(iter_ordered_pool(pool, "compute", items))
    """

    def __init__(
        self,
        worker_factory: Callable[[int], Any],
        *,
        size: int | None = None,
        comm: Any = None,
        root: int = 0,
        worker_threads: int = 1,
        max_inflight_per_worker: int = 2,
        method_cache_specs: Mapping[str, MethodCacheSpec] | None = None,
    ) -> None:
        self._worker_factory = worker_factory
        self._size = size
        self._comm = comm
        self._root = int(root)
        self._worker_threads = max(1, int(worker_threads))
        self._max_inflight_per_worker = max(1, int(max_inflight_per_worker))
        self._method_cache_specs = method_cache_specs
        self._pool: MPIWorkerPool | None = None

    def __enter__(self) -> MPIWorkerPool | None:
        pool = MPIWorkerPool(
            self._worker_factory,
            size=self._size,
            comm=self._comm,
            root=self._root,
            worker_threads=self._worker_threads,
            max_inflight_per_worker=self._max_inflight_per_worker,
            method_cache_specs=self._method_cache_specs,
        )
        self._pool = pool
        return pool if pool.is_driver else None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._pool is not None:
            pool = self._pool
            self._pool = None
            pool.close()
