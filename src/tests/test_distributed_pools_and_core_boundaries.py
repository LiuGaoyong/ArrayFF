"""Tests for MPI chunking, Ray/Dask/Joblib pools, and core boundaries."""

from __future__ import annotations

import threading
from collections import defaultdict

import numpy as np
import pytest
from ase import Atoms

from arrayff.core.bspline import is_uniform
from arrayff.core.dispatch import do
from arrayff.neighbors._manybody import build_quadruplets
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.cache import NeighborCache, _absorb_wrap
from arrayff.neighbors.container import Neighbors
from arrayff.parallel import (
    BroadcastHandle,
    JoblibExecutor,
    executor_map,
    parallel_map,
)
from arrayff.parallel.backends import mpi as mpi_mod
from arrayff.parallel.backends.dask import (
    DaskExecutor,
    DaskWorkerPool,
    _DaskActorWorker,
    _dask_pool_invoke,
    _is_dask_worker_loss,
    _SlotUninitializedError,
)
from arrayff.parallel.backends.ray import RayWorkerPool, _unwrap_ray_arg


# ---------------------------------------------------------------------------
# Thread-backed mock MPI communicator supporting MPI-3 buffer & Mprobe ops
# ---------------------------------------------------------------------------
class _FakeMPIStatus:
    def __init__(self, source: int = 0, tag: int = 0, count: int = 0) -> None:
        self._source = source
        self._tag = tag
        self._count = count

    def Get_source(self) -> int:
        return self._source

    def Get_tag(self) -> int:
        return self._tag

    def Get_count(self, _dt=None) -> int:
        return self._count


class _FakeMPIMessage:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def Recv(self, bufspec) -> None:
        buf = bufspec[0]
        buf[: len(self._data)] = self._data


class _FakeMPIRequest:
    def Test(self) -> bool:
        return True

    def Wait(self) -> None:
        return None


class _FakeMPI:
    BYTE = "BYTE"
    ANY_SOURCE = -2
    ANY_TAG = -1
    COMM_TYPE_SHARED = 1
    COMM_NULL = None
    UNDEFINED = -32766
    SUM = "SUM"
    Status = _FakeMPIStatus


class _FakeCommHub:
    """Shared synchronization hub connecting N threaded mock MPI ranks."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        # Per-dest (src, tag, bytes) queue preserving (src, dst, tag) FIFO
        self.inboxes: dict[int, list[tuple[int, int, bytes]]] = defaultdict(
            list
        )
        # Collective barriers / mailboxes keyed by sequence id
        self.bcast_seq: dict[int, int] = defaultdict(int)
        self.bcast_vals: dict[int, object] = {}
        self.bcast_barriers: dict[int, threading.Barrier] = {}
        self.gather_seq: dict[int, int] = defaultdict(int)
        self.gather_vals: dict[int, dict[int, object]] = defaultdict(dict)
        self.gather_barriers: dict[int, threading.Barrier] = {}

    def _barrier(self, table: dict[int, threading.Barrier], seq: int):
        with self.lock:
            b = table.get(seq)
            if b is None:
                b = threading.Barrier(self.size)
                table[seq] = b
            return b

    def send(self, src: int, dest: int, tag: int, data: bytes) -> None:
        with self.cond:
            self.inboxes[dest].append((src, tag, bytes(data)))
            self.cond.notify_all()

    def _pop_match(
        self, dest: int, source: int, tag: int
    ) -> tuple[int, int, bytes] | None:
        inbox = self.inboxes[dest]
        for idx, (s, t, _payload) in enumerate(inbox):
            if (source == _FakeMPI.ANY_SOURCE or s == source) and (
                tag == _FakeMPI.ANY_TAG or t == tag
            ):
                return inbox.pop(idx)
        return None

    def _peek_match(
        self, dest: int, source: int, tag: int
    ) -> tuple[int, int, bytes] | None:
        for s, t, payload in self.inboxes[dest]:
            if (source == _FakeMPI.ANY_SOURCE or s == source) and (
                tag == _FakeMPI.ANY_TAG or t == tag
            ):
                return (s, t, payload)
        return None


class _FakeComm:
    def __init__(self, hub: _FakeCommHub, rank: int) -> None:
        self._hub = hub
        self._rank = rank

    def Get_rank(self) -> int:
        return self._rank

    def Get_size(self) -> int:
        return self._hub.size

    def Dup(self) -> _FakeComm:
        return self

    def Free(self) -> None:
        return None

    def bcast(self, obj, root: int = 0):
        with self._hub.lock:
            seq = self._hub.bcast_seq[self._rank]
            self._hub.bcast_seq[self._rank] = seq + 1
        bar = self._hub._barrier(self._hub.bcast_barriers, seq)
        if self._rank == root:
            self._hub.bcast_vals[seq] = obj
        bar.wait()
        val = self._hub.bcast_vals[seq]
        bar.wait()
        return val

    def Bcast(self, bufspec, root: int = 0) -> None:
        buf = bufspec[0]
        raw = bytes(buf) if self._rank == root else None
        out = self.bcast(raw, root=root)
        assert isinstance(out, bytes)
        if self._rank != root:
            buf[: len(out)] = out

    def gather(self, obj, root: int = 0):
        with self._hub.lock:
            seq = self._hub.gather_seq[self._rank]
            self._hub.gather_seq[self._rank] = seq + 1
        bar = self._hub._barrier(self._hub.gather_barriers, seq)
        with self._hub.lock:
            self._hub.gather_vals[seq][self._rank] = obj
        bar.wait()
        res = (
            [self._hub.gather_vals[seq][r] for r in range(self._hub.size)]
            if self._rank == root
            else None
        )
        bar.wait()
        return res

    def Isend(self, bufspec, dest: int, tag: int) -> _FakeMPIRequest:
        self._hub.send(self._rank, dest, tag, bytes(bufspec[0]))
        return _FakeMPIRequest()

    def Send(self, bufspec, dest: int, tag: int) -> None:
        self._hub.send(self._rank, dest, tag, bytes(bufspec[0]))

    def Improbe(self, source: int, tag: int, status: _FakeMPIStatus):
        with self._hub.cond:
            item = self._hub._pop_match(self._rank, source, tag)
            if item is None:
                return None
            s, t, data = item
            status._source = s
            status._tag = t
            status._count = len(data)
            return _FakeMPIMessage(data)

    def Mprobe(self, source: int, tag: int, status: _FakeMPIStatus):
        with self._hub.cond:
            while True:
                item = self._hub._pop_match(self._rank, source, tag)
                if item is not None:
                    s, t, data = item
                    status._source = s
                    status._tag = t
                    status._count = len(data)
                    return _FakeMPIMessage(data)
                self._hub.cond.wait()

    def Probe(self, source: int, tag: int, status: _FakeMPIStatus) -> None:
        with self._hub.cond:
            while True:
                item = self._hub._peek_match(self._rank, source, tag)
                if item is not None:
                    s, t, data = item
                    status._source = s
                    status._tag = t
                    status._count = len(data)
                    return
                self._hub.cond.wait()

    def Recv(self, bufspec, source: int, tag: int) -> None:
        with self._hub.cond:
            while True:
                item = self._hub._pop_match(self._rank, source, tag)
                if item is not None:
                    _, _, data = item
                    bufspec[0][: len(data)] = data
                    return
                self._hub.cond.wait()


class _EchoWorker:
    def __init__(self, slot: int) -> None:
        self.slot = slot

    def echo(self, payload: bytes, shared: bytes) -> tuple[int, bytes, int]:
        return (self.slot, payload[::-1], len(shared))


def test_mpi_chunked_bcast_p2p_magic_and_concurrent_pool(monkeypatch):
    # Shrink chunk threshold to 64 bytes to deterministically exercise
    # multi-chunk (>2 GiB) code paths across Bcast, P2P, and MPIWorkerPool.
    monkeypatch.setattr(mpi_mod, "_MPI_MAX_CHUNK_BYTES", 64)
    monkeypatch.setattr(mpi_mod, "require_mpi", lambda: (_FakeMPI, None))

    # 1. Chunked Bcast across 4 ranks for 0 B, 32 B, 64 B, 300 B
    hub = _FakeCommHub(4)
    comms = [_FakeComm(hub, r) for r in range(4)]
    for payload in (b"", b"small" * 6, b"x" * 64, bytes(range(256)) + b"tail"):
        results: dict[int, bytes] = {}

        def _bcast_rank(r: int, data=payload, res=results) -> None:
            out = mpi_mod._mpi_bcast_bytes(
                comms[r], _FakeMPI, data if r == 0 else None, root=0
            )
            res[r] = bytes(out)

        threads = [
            threading.Thread(target=_bcast_rank, args=(r,)) for r in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()
        for r in range(4):
            assert results[r] == payload

    # 2. Point-to-point chunking including exact _CHUNK_MAGIC collision cases
    hub2 = _FakeCommHub(2)
    c0, c1 = _FakeComm(hub2, 0), _FakeComm(hub2, 1)
    edge_payloads = [
        b"short-msg",
        bytes(i % 251 for i in range(400)),
        mpi_mod._CHUNK_MAGIC,
        mpi_mod._CHUNK_MAGIC + b"0123456789abcdef",  # exact 24 bytes!
        mpi_mod._CHUNK_MAGIC + b"A" * 150,
    ]
    for p in edge_payloads:
        req, _ = mpi_mod._mpi_isend_bytes(c0, _FakeMPI, p, dest=1, tag=77)
        req.Wait()
        st = _FakeMPIStatus()
        msg = c1.Mprobe(source=0, tag=77, status=st)
        got = bytes(mpi_mod._mpi_recv_bytes_matched(c1, msg, _FakeMPI, st))
        assert got == p

    # 3. Full concurrent MPIWorkerPoolSession (1 driver + 3 workers, inflight=4)
    hub4 = _FakeCommHub(4)
    comms4 = [_FakeComm(hub4, r) for r in range(4)]
    shared_blob = bytes(range(200))
    errors: list[BaseException] = []
    out_map: dict[int, tuple[int, bytes, int]] = {}

    def _run_rank(r: int) -> None:
        try:
            with mpi_mod.MPIWorkerPoolSession(
                _EchoWorker,
                comm=comms4[r],
                root=0,
                max_inflight_per_worker=4,
            ) as pool:
                if pool is None:
                    return
                handle = pool.scatter(shared_blob, broadcast=True)
                try:
                    for i in range(24):
                        blob = bytes((i + j) % 256 for j in range(180 + i))
                        pool.submit("echo", blob, handle, meta=(i, blob))
                    for val, meta, exc in pool.drain():
                        assert exc is None
                        idx, blob = meta
                        assert val[1] == blob[::-1]
                        assert val[2] == len(shared_blob)
                        out_map[idx] = val
                finally:
                    handle.release()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert not errors, errors
    assert len(out_map) == 24


def test_dask_and_ray_hardening_unit(monkeypatch):
    import os

    import arrayff.parallel.registry as reg_mod
    import arrayff.parallel.threads as thr_mod

    monkeypatch.setattr(
        reg_mod, "_IN_WORKER_PROCESS", reg_mod._IN_WORKER_PROCESS
    )
    worker_env = os.environ.get(reg_mod.WORKER_ENV_VAR)
    if worker_env is None:
        monkeypatch.setenv(reg_mod.WORKER_ENV_VAR, "")
        monkeypatch.delenv(reg_mod.WORKER_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(reg_mod.WORKER_ENV_VAR, worker_env)
    monkeypatch.setattr(
        thr_mod, "_APPLIED_TPCTL_BUDGET", thr_mod._APPLIED_TPCTL_BUDGET
    )
    for key in thr_mod.DEFAULT_THREAD_ENV:
        val = os.environ.get(key)
        if val is None:
            monkeypatch.setenv(key, "")
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)

    # 1. _unwrap_ray_arg rejects released handle and unwraps inline
    bh_in = BroadcastHandle.inline(42)
    assert _unwrap_ray_arg(bh_in) == 42
    bh_ray = BroadcastHandle.from_ray_ref(object())
    bh_ray.release()
    with pytest.raises(RuntimeError, match="released"):
        _unwrap_ray_arg(bh_ray)

    # 2. RayWorkerPool hosted mode uses max_concurrency=1 & calls _close_worker
    closed_flags: list[int] = []
    spawned_opts: list[dict] = []

    class _FakeActorRef:
        def __init__(self, slot: int) -> None:
            self.slot = slot

        @property
        def _close_worker(self):
            class _Remote:
                def __init__(self, s):
                    self.s = s

                def remote(self):
                    closed_flags.append(self.s)
                    return f"close-{self.s}"

            return _Remote(self.slot)

    class _FakeActorCls:
        def options(self, **kw):
            spawned_opts.append(dict(kw))

            class _B:
                def remote(self, slot, *_a):
                    return _FakeActorRef(slot)

            return _B()

    class _FakeRay:
        def is_initialized(self):
            return True

        def cluster_resources(self):
            return {"CPU": 4}

        def put(self, v):
            return v

        def remote(self, _cls):
            return _FakeActorCls()

        def wait(self, refs, **_kw):
            return list(refs), []

        def kill(self, _a, **_kw):
            return None

    fake_ray = _FakeRay()
    monkeypatch.setattr(
        "arrayff.parallel.backends.ray.require_ray", lambda **_kw: fake_ray
    )
    pool = RayWorkerPool(lambda slot: slot, size=2, max_inflight_per_worker=4)
    assert all(o["max_concurrency"] == 1 for o in spawned_opts)
    pool.close()
    assert sorted(closed_flags) == [0, 1]

    # 3. Dask: _SlotUninitializedError treated as worker loss; actor lock;
    #    DaskWorkerPool.run_one does not leak into _ready_queue; dedup works.
    with pytest.raises(_SlotUninitializedError):
        _dask_pool_invoke("missing-pool", 0, "m", 0, (), None)
    assert _is_dask_worker_loss(_SlotUninitializedError("lost"))

    class _CounterWorker:
        def __init__(self, _slot: int) -> None:
            self.n = 0

        def inc(self) -> int:
            self.n += 1
            return self.n

    actor = _DaskActorWorker(0, (_CounterWorker, {}), 1)
    assert hasattr(actor, "_lock")
    assert actor.invoke("inc", 0, (), None) == 1
    actor.close()

    # Fake Dask client for DaskWorkerPool.run_one() & DaskExecutor.map(cs=1)
    class _FakeDaskFuture:
        def __init__(self, val):
            self._val = val
            self._cbs = []

        def result(self):
            return self._val

        def add_done_callback(self, cb):
            self._cbs.append(cb)
            cb(self)

        def done(self):
            return True

    class _FakeDaskClient:
        def scheduler_info(self):
            return {"workers": {"tcp://w0": {}, "tcp://w1": {}}}

        def scatter(self, vals, **_kw):
            return list(vals)

        def submit(self, fn, *args, **_kw):
            return _FakeDaskFuture(fn(*args))

        def gather(self, futs, **_kw):
            return [f.result() for f in futs]

        def map(self, fn, *seqs, **_kw):
            return [
                _FakeDaskFuture(fn(*row)) for row in zip(*seqs, strict=True)
            ]

        def cancel(self, _f):
            return None

    monkeypatch.setattr(
        "arrayff.parallel.backends.dask.require_dask", lambda **_kw: object()
    )
    fake_client = _FakeDaskClient()
    dpool = DaskWorkerPool(_CounterWorker, size=2, client=fake_client)
    try:
        for _ in range(50):
            assert dpool.run_one("inc") >= 1
        assert len(dpool._ready_queue) == 0
        # Duplicate callback entries are deduplicated
        dummy = _FakeDaskFuture(99)
        dpool._pending[dummy] = (0, 0, None, [])
        dpool._ready_queue.append(dummy)
        dpool._ready_queue.append(dummy)
        popped = dpool._pop_ready_callbacks(limit=10, timeout=0.05)
        assert popped == [dummy]
        dpool._pending.pop(dummy, None)
    finally:
        dpool.close()
        assert len(dpool._ready_queue) == 0

    dex = DaskExecutor(nworkers=2, client=fake_client)
    bh_d = BroadcastHandle.from_dask_future(10)
    res_map = dex.map(lambda a, b: a + b, [1, 2], [bh_d, bh_d], chunksize=1)
    assert res_map == [11, 12]
    dex.shutdown()


def _add_state(item: int, state: dict[str, int]) -> int:
    return item + state["offset"]


def test_joblib_and_dispatch_handle_ownership_and_cancellation():
    # 1. JoblibExecutor.map does not release caller-owned BroadcastHandle
    bh = BroadcastHandle.inline({"offset": 7})
    with JoblibExecutor(nworkers=2, prefer="threads") as ex:
        assert ex.map(_add_state, [1, 2, 3], shared_state=bh) == [8, 9, 10]
    assert not bh.released
    assert bh.resolve() == {"offset": 7}

    bh_file = BroadcastHandle.from_file({"offset": 5})
    try:
        with JoblibExecutor(nworkers=2) as ex:
            assert ex.map(_add_state, [1, 2], shared_state=bh_file) == [6, 7]
        assert not bh_file.released
        assert bh_file.resolve() == {"offset": 5}
    finally:
        bh_file.release()

    # 2. serial & thread parallel_map unwrap BroadcastHandle
    for b in ("serial", "thread"):
        bh_local = BroadcastHandle.inline({"offset": 3})
        out = parallel_map(
            _add_state, [10, 20], backend=b, workers=2, shared_state=bh_local
        )
        assert out == [13, 23]
        assert not bh_local.released

    # 3. executor_map cancels pending futures on exception
    cancelled: list[int] = []

    class _FailExec:
        nworkers = 2

        @property
        def capabilities(self):
            from arrayff.parallel.protocol import ExecutorCapabilities

            return ExecutorCapabilities(
                is_distributed=False,
                supports_cancel=True,
                supports_shared_memory=True,
                supports_dynamic_scatter=True,
            )

        def scatter(self, v, *, broadcast=True):
            del broadcast
            return BroadcastHandle.inline(v)

        def submit(self, fn, *args, **kwargs):
            return (fn, args, kwargs)

        def get(self, fut):
            fn, args, kwargs = fut
            return fn(*args, **kwargs)

        def cancel(self, fut):
            cancelled.append(id(fut))
            return True

    def _boom(x, _shared):
        if x == 0:
            raise ValueError("boom")
        return x

    with pytest.raises(ValueError, match="boom"):
        executor_map(
            _FailExec(),  # type: ignore[arg-type]
            _boom,
            [0, 1, 2],
            shared_args=({"k": 1},),
            chunksize=1,
        )
    assert len(cancelled) == 3


def test_core_dispatch_bspline_and_neighbors_boundaries():
    # 1. do("arange", 5, like=float_arr) returns integer dtype on all backends
    f_np = np.zeros(2, dtype=np.float64)
    a_np = do("arange", 5, like=f_np)
    assert np.issubdtype(a_np.dtype, np.integer)

    torch = pytest.importorskip("torch")
    f_t = torch.zeros(2, dtype=torch.float64)
    a_t = do("arange", 5, like=f_t)
    assert not a_t.is_floating_point()
    assert a_t.device == f_t.device

    # 2. is_uniform rejects degenerate stop <= start knot vectors
    assert not is_uniform(np.zeros(8))
    assert not is_uniform(np.array([5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 4.0]))

    # 3. build_quadruplets with huge periodic shifts (int64 overflow fallback)
    src = np.array([0, 1, 1, 2, 2, 3], dtype=np.int64)
    tgt = np.array([1, 0, 2, 1, 3, 2], dtype=np.int64)
    big = 10**6
    sh = np.array(
        [
            [big, 0, 0],
            [-big, 0, 0],
            [0, big, 0],
            [0, -big, 0],
            [0, 0, big],
            [0, 0, -big],
        ],
        dtype=np.int64,
    )
    quads = build_quadruplets(src, tgt, sh, np.ones(len(src), dtype=bool))
    assert len(quads) == 1
    got = (
        int(quads.i[0]),
        int(quads.j[0]),
        int(quads.k[0]),
        int(quads.l[0]),
    )
    assert got == (0, 1, 2, 3)

    # 4. NeighborCache._memo_get hashes mol_id and sublayer
    cache: NeighborCache[int] = NeighborCache(0.0)
    cache.memoize(8)
    atoms = Atoms("C2", positions=[[0, 0, 0], [0, 0, 3.0]])
    atoms.set_array("mol_id", np.array([0, 1], dtype=int))
    atoms.set_array("sublayer", np.array([0, 0], dtype=int))
    builds = 0

    def _build(_r: float) -> int:
        nonlocal builds
        builds += 1
        return builds

    v1 = cache.get(atoms, 5.0, _build)
    assert v1 == 1
    assert cache.get(atoms, 5.0, _build) == 1
    atoms.arrays["mol_id"][1] = 0
    assert cache.get(atoms, 5.0, _build) == 2
    atoms.arrays["sublayer"][1] = 1
    assert cache.get(atoms, 5.0, _build) == 3

    # 5. _absorb_wrap deduplicates identical table object in pairs & extras
    edge_tbl = NeighborEdgeList(
        source=np.array([0, 1], dtype=np.int64),
        target=np.array([1, 0], dtype=np.int64),
        shift_x=np.array([0, 0], dtype=np.int64),
        shift_y=np.array([0, 0], dtype=np.int64),
        shift_z=np.array([0, 0], dtype=np.int64),
    )
    nbrs = Neighbors(pairs=edge_tbl, extras={"alias": edge_tbl})
    wrap = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.int64)
    assert _absorb_wrap(nbrs, wrap) is True
    # Applied once (+1, -1), NOT twice (+2, -2)!
    np.testing.assert_array_equal(edge_tbl.shift_x, np.array([1, -1]))
