"""Tests for ``arrayff.parallel`` unified parallel execution layer."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import types

import numpy as np
import pytest

from arrayff.core.exceptions import MissingBackendError
from arrayff.parallel import (
    CACHE_SENTINEL,
    DEFAULT_THREAD_ENV,
    BroadcastHandle,
    DaskExecutor,
    DaskMPISession,
    DaskWorkerPool,
    ExecutorCapabilities,
    JoblibExecutor,
    LocalWorkerPool,
    MethodCacheSpec,
    MPIExecutor,
    MPISession,
    ProcessExecutor,
    RayActorPool,
    RayWorkerPool,
    ReorderBuffer,
    SerialExecutor,
    SerialWorkerPool,
    SharedArrayBundle,
    StatelessRayPool,
    ThreadExecutor,
    WorkerCacheMixin,
    WorkerPoolProtocol,
    apply_thread_budget,
    clear_broadcast_cache,
    clear_shared_array_cache,
    compute_worker_slots,
    executor_map,
    get_executor,
    get_thread_budget,
    get_worker_pool,
    get_worker_state,
    in_worker_process,
    iter_ordered,
    iter_ordered_joblib,
    iter_ordered_pool,
    limit_threads,
    mark_worker_process,
    normalize_backend,
    parallel_map,
    resolve_broadcast,
    resolve_engine,
    resolve_shared_arrays,
    thread_limit_context,
)


def _square(x: int) -> int:
    return x * x


def _add_shared(x: int, state: dict[str, int]) -> int:
    return x + state["offset"]


def _use_worker_state(x: int, state: dict[str, int]) -> int:
    assert get_worker_state() == state
    return x + state["offset"]


def _read_shm(ref):
    arrays, meta = resolve_shared_arrays(ref, cache=False)
    return float(arrays["pos"].sum()) + float(meta["shift"])


def _read_shm_zerocopy(ref):
    arrays, meta = resolve_shared_arrays(ref, cache=True, copy=False)
    assert not arrays["pos"].flags.writeable
    out = float(arrays["pos"].sum()) + float(meta["shift"])
    clear_shared_array_cache()
    return out


def _get_pid(_x: int) -> int:
    return os.getpid()


def _fail_on_two(x: int) -> int:
    if x == 2:
        raise ValueError("boom")
    return x


def test_thread_budget_and_context():
    old = {k: os.environ.get(k) for k in DEFAULT_THREAD_ENV}
    try:
        assert limit_threads(2) == 2
        assert get_thread_budget() == 2
        # Repeated call hits memoized fast path.
        assert limit_threads(2) == 2
        for k in DEFAULT_THREAD_ENV:
            assert os.environ[k] == "2"
        assert apply_thread_budget() == 2
        with thread_limit_context(1):
            pass
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_resolve_engine_and_slots():
    assert resolve_engine("auto", 1) == "serial"
    assert resolve_engine("auto", 4) == "multiprocessing"
    assert (
        resolve_engine(
            "auto",
            4,
            default_backend="joblib",
            is_joblib_available=lambda: True,
        )
        == "joblib"
    )
    assert (
        resolve_engine(
            "auto",
            4,
            default_backend="ray",
            is_ray_available=lambda: False,
        )
        == "multiprocessing"
    )
    assert (
        resolve_engine(
            "auto",
            4,
            prefer_ray_in_auto=True,
            is_ray_available=lambda: True,
        )
        == "ray"
    )
    with pytest.raises(MissingBackendError):
        resolve_engine("ray", 2, is_ray_available=lambda: False)
    with pytest.raises(MissingBackendError):
        resolve_engine("joblib", 2, is_joblib_available=lambda: False)
    with pytest.raises(ValueError):
        resolve_engine("unknown_backend", 2)

    assert compute_worker_slots(8) == 7
    assert compute_worker_slots(2) == 2
    assert compute_worker_slots(8, requested_workers=3) == 3
    assert compute_worker_slots(8, total_gpus=2.0, gpus_per_worker=0.5) == 4
    # Floating-point floor edge cases (0.3 / 0.1 == 3, 1.0 / 0.1 == 10).
    assert compute_worker_slots(8, total_gpus=0.3, gpus_per_worker=0.1) == 3
    assert compute_worker_slots(16, total_gpus=1.0, gpus_per_worker=0.1) == 10
    with pytest.raises(ValueError):
        compute_worker_slots(8, total_gpus=0.0, gpus_per_worker=0.5)


def test_serial_executor_lazy_cancel_and_wait():
    called: list[int] = []

    def _rec(v: int) -> int:
        called.append(v)
        return v * 10

    with get_executor("serial") as ex:
        assert isinstance(ex, SerialExecutor)
        f1 = ex.submit(_rec, 1)
        f2 = ex.submit(_rec, 2)
        assert not called
        assert ex.cancel(f2) is True
        # f2 is already done (cancelled); wait returns already-done futures.
        done, pending = ex.wait([f1, f2])
        assert done == [f2]
        assert pending == [f1]
        done2, pending2 = ex.wait_batch([f1])
        assert done2 == [f1] and pending2 == []
        assert ex.get(f1) == 10
        assert called == [1]
        with pytest.raises(ValueError):
            ex.wait([f1], return_when="BAD")


def test_thread_and_process_executors_and_parallel_map():
    data = list(range(12))
    expected = [x * x for x in data]

    assert parallel_map(_square, data, backend="serial", workers=1) == expected
    assert parallel_map(_square, data, backend="thread", workers=3) == expected
    assert (
        parallel_map(_square, data, backend="multiprocessing", workers=2)
        == expected
    )

    state = {"offset": 100}
    expected_shared = [x + 100 for x in data]
    for backend in ("serial", "thread", "multiprocessing"):
        out = parallel_map(
            _add_shared,
            data,
            backend=backend,
            workers=2,
            shared_state=state,
        )
        assert out == expected_shared

    # Single-item & workers=1 serial fallback still honors shared_state & init.
    init_calls: list[int] = []
    out_single = parallel_map(
        _use_worker_state,
        [7],
        backend="multiprocessing",
        workers=2,
        shared_state=state,
        initializer=lambda v: init_calls.append(v),
        initargs=(99,),
    )
    assert out_single == [107]
    assert init_calls == [99]

    with get_executor("thread", nworkers=2) as ex:
        assert isinstance(ex, ThreadExecutor)
        assert executor_map(ex, _square, data) == expected
        futs = [ex.submit(_square, x) for x in range(8)]
        assert [ex.get(f) for f in futs] == [x * x for x in range(8)]

    with ThreadExecutor(nworkers=-1) as ex:
        assert ex.nworkers == max(1, os.cpu_count() or 1)

    with get_executor("multiprocessing", nworkers=2) as ex:
        assert isinstance(ex, ProcessExecutor)
        futs = [ex.submit(_square, x) for x in range(4)]
        done, pending = ex.wait(futs, return_when="ALL_COMPLETED")
        assert len(done) == 4 and pending == []
        assert [ex.get(f) for f in done] == [0, 1, 4, 9]


def test_joblib_executor_and_parallel_map():
    pytest.importorskip("joblib")
    data = list(range(12))
    expected = [x * x for x in data]

    assert parallel_map(_square, data, backend="joblib", workers=2) == expected
    state = {"offset": 100}
    expected_shared = [x + 100 for x in data]
    assert (
        parallel_map(
            _add_shared,
            data,
            backend="joblib",
            workers=2,
            shared_state=state,
        )
        == expected_shared
    )
    # Threaded joblib passes shared_state in memory without temp pickle files.
    assert (
        parallel_map(
            _add_shared,
            data,
            backend="joblib",
            workers=2,
            shared_state=state,
            prefer="threads",
        )
        == expected_shared
    )

    with get_executor("joblib", nworkers=2) as ex:
        assert isinstance(ex, JoblibExecutor)
        assert ex.map(_square, data) == expected
        # submit/wait runs concurrently in loky workers (not driver PID) and
        # captures exceptions inside the future rather than leaking in wait().
        futs = [ex.submit(_get_pid, i) for i in range(4)]
        done, pending = ex.wait(futs, return_when="ALL_COMPLETED")
        assert len(done) == 4 and pending == []
        pids = [ex.get(f) for f in done]
        assert any(pid != os.getpid() for pid in pids)

        err_futs = [ex.submit(_fail_on_two, i) for i in range(4)]
        done_e, _ = ex.wait(err_futs, return_when="ALL_COMPLETED")
        assert len(done_e) == 4
        with pytest.raises(ValueError, match="boom"):
            ex.get(err_futs[2])


def test_reorder_buffer():
    buf: ReorderBuffer[str] = ReorderBuffer()
    buf.push(2, "c")
    assert buf.drain_ready() == []
    buf.push(0, "a")
    assert buf.drain_ready() == ["a"]
    buf.push(1, "b")
    assert buf.drain_ready() == ["b", "c"]
    assert len(buf) == 0
    with pytest.raises(ValueError, match="behind"):
        buf.push(0, "dup")
    buf.push(5, "x")
    with pytest.raises(ValueError, match="Duplicate"):
        buf.push(5, "y")


def test_iter_ordered_joblib():
    pytest.importorskip("joblib")
    out = list(
        iter_ordered_joblib(_square, range(10), workers=2, buffer_limit=4)
    )
    assert out == [x * x for x in range(10)]


def test_shared_array_bundle_across_processes():
    pos = np.arange(30, dtype=np.float64).reshape(10, 3)
    empty = np.empty((0, 2), dtype=np.int32)
    scalar = np.array(3.5, dtype=np.float64)
    with SharedArrayBundle(
        {"pos": pos, "empty": empty, "scalar": scalar}, meta={"shift": 5.0}
    ) as bundle:
        arrays, meta = resolve_shared_arrays(bundle.ref, cache=True)
        np.testing.assert_array_equal(arrays["pos"], pos)
        assert arrays["empty"].shape == (0, 2)
        assert arrays["scalar"].shape == ()
        assert float(arrays["scalar"]) == pytest.approx(3.5)
        assert not arrays["pos"].flags.writeable
        assert meta["shift"] == 5.0
        # Mutating returned dicts must not corrupt cached entries.
        arrays["injected"] = np.zeros(1)
        meta["shift"] = -1.0
        arrays2, meta2 = resolve_shared_arrays(bundle.ref, cache=True)
        assert "injected" not in arrays2
        assert meta2["shift"] == 5.0
        clear_shared_array_cache()

        # Zero-copy read-only view in workers.
        res_zc = parallel_map(
            _read_shm_zerocopy,
            [bundle.ref, bundle.ref],
            backend="multiprocessing",
            workers=2,
        )
        assert res_zc == [float(pos.sum()) + 5.0] * 2

        res = parallel_map(
            _read_shm,
            [bundle.ref, bundle.ref],
            backend="multiprocessing",
            workers=2,
        )
        assert res == [float(pos.sum()) + 5.0] * 2

    with pytest.raises(TypeError, match="object dtype"):
        SharedArrayBundle({"bad": np.array(["a", "b"], dtype=object)})


def test_worker_cache_mixin_and_sentinel_pickle():
    assert pickle.loads(pickle.dumps(CACHE_SENTINEL)) is CACHE_SENTINEL

    with pytest.raises(ValueError, match="both latest_slots and lru_slots"):
        MethodCacheSpec(latest_slots={0: "a"}, lru_slots={0: ("b", 2)})

    class _DummyWorker(WorkerCacheMixin):
        def __init__(self) -> None:
            self._init_worker_cache()

    w = _DummyWorker()
    spec = MethodCacheSpec(
        latest_slots={0: "table"},
        lru_slots={1: ("sys", 2)},
        affinity_arg=1,
    )
    a1 = w._resolve_cached_args(
        ({"k": 1}, "sys_A", 42), spec, cache_keys={0: "v1", 1: "A"}
    )
    assert a1 == ({"k": 1}, "sys_A", 42)
    a2 = w._resolve_cached_args(
        (CACHE_SENTINEL, CACHE_SENTINEL, 99),
        spec,
        cache_keys={0: "v1", 1: "A"},
    )
    assert a2 == ({"k": 1}, "sys_A", 99)


def test_ray_actor_pool_generation_respawn_and_none_key(monkeypatch):
    """Mocked Ray verifies generation-guarded respawn and None cache_keys."""

    class FakeRayActorError(Exception):
        pass

    fake_exc_mod = types.ModuleType("ray.exceptions")
    fake_exc_mod.RayActorError = FakeRayActorError  # type: ignore[attr-defined]

    class FakeRef:
        def __init__(self, value=None, exc=None):
            self.value = value
            self.exc = exc

    killed: list[object] = []

    fake_ray = types.ModuleType("ray")
    fake_ray.kill = lambda actor, no_restart=True: killed.append(actor)  # type: ignore[attr-defined]
    fake_ray.cancel = lambda ref, force=False: None  # type: ignore[attr-defined]

    def _fake_get(obj):
        if isinstance(obj, list):
            return [_fake_get(r) for r in obj]
        if obj.exc is not None:
            raise obj.exc
        return obj.value

    def _fake_wait(refs, num_returns=1, timeout=None, **kw):
        del timeout, kw
        k = min(len(refs), num_returns)
        return list(refs[:k]), list(refs[k:])

    fake_ray.get = _fake_get  # type: ignore[attr-defined]
    fake_ray.wait = _fake_wait  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.exceptions", fake_exc_mod)

    created: list[int] = []
    seen_args: list[tuple] = []

    class FakeActor:
        def __init__(self, slot: int, gen: int):
            self.slot = slot
            self.gen = gen

            class _Method:
                def remote(_self, *args, **kwargs):
                    seen_args.append((self.gen, args, kwargs))
                    if args[0] == "die":
                        return FakeRef(exc=FakeRayActorError("dead"))
                    return FakeRef(value=(self.gen, args[0]))

            self.work = _Method()

    def factory(slot: int):
        gen = len(created)
        created.append(gen)
        return FakeActor(slot, gen)

    spec = MethodCacheSpec(latest_slots={0: "slot0"})
    with RayActorPool(
        factory,
        size=1,
        max_inflight_per_actor=2,
        method_cache_specs={"work": spec},
    ) as pool:
        # cache_key=None on cold mirror must NOT send CACHE_SENTINEL.
        r0 = pool.submit("work", "payload", cache_keys={0: None})
        assert seen_args[-1][1] == ("payload",)
        assert pool.wait_batch() == [(r0, (0, "payload"))]
        # Second call with same None key SHOULD send CACHE_SENTINEL.
        pool.submit("work", "payload", cache_keys={0: None})
        assert seen_args[-1][1] == (CACHE_SENTINEL,)
        pool.wait_batch()

        # Submit two failing tasks on gen 0; first respawns to gen 1, then
        # a healthy task runs on gen 1; stale failure must NOT kill gen 1.
        d1 = pool.submit("work", "die")
        d2 = pool.submit("work", "die")
        res1 = pool.wait_batch(max_returns=1)
        assert res1[0][0] is d1 and isinstance(res1[0][1], FakeRayActorError)
        assert len(created) == 2  # respawned once -> gen 1
        healthy = pool.submit("work", "ok")
        assert pool.inflight_count == 2  # d2 (stale gen 0) + healthy (gen 1)
        res_rest = pool.drain()
        by_ref = dict(res_rest)
        assert isinstance(by_ref[d2], FakeRayActorError)
        assert by_ref[healthy] == (1, "ok")
        assert len(created) == 2  # gen 1 was NOT killed by stale d2!

        # run_one respawns on RayActorError.
        with pytest.raises(FakeRayActorError):
            pool.run_one("work", "die")
        assert len(created) == 3

    assert not pool.has_idle
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit("work", "after_close")

    # StatelessRayPool smoke test with context manager & close.
    class _Task:
        def remote(self, x):
            return FakeRef(value=x + 1)

    with StatelessRayPool({"inc": _Task()}, size=2) as spool:
        assert spool.run_one("inc", 4) == 5
        spool.submit("inc", 10)
    with pytest.raises(RuntimeError, match="closed"):
        spool.submit("inc", 1)


def _add_pair(a: int, b: int) -> int:
    return a + b


def _check_in_worker(_x: int) -> bool:
    return in_worker_process()


def _build_derived_state(raw: dict[str, int]) -> dict[str, int]:
    return {"mult": raw["base"] * 10, "pid": os.getpid()}


def _use_derived_state(x: int, derived: dict[str, int]) -> int:
    return x + derived["mult"]


class _StatefulWorker(WorkerCacheMixin):
    """Picklable persistent worker for LocalWorkerPool / SerialWorkerPool."""

    def __init__(self, slot: int) -> None:
        self._init_worker_cache()
        self.slot = slot
        self.calls = 0

    def compute(
        self,
        payload: dict[str, int],
        x: int,
        *,
        table: dict[str, int] | None = None,
        fail: bool = False,
    ) -> tuple[int, int, int, int]:
        if fail:
            raise ValueError(f"intentional failure on x={x}")
        self.calls += 1
        tval = 0 if table is None else table["bias"]
        return (self.slot, self.calls, payload["v"] + x + tval, os.getpid())

    def crash_now(self, _x: int) -> int:
        os._exit(1)

    def echo(self, x: int) -> int:
        return x * 3


def _make_stateful_worker(slot: int) -> _StatefulWorker:
    return _StatefulWorker(slot)


def test_cold_start_lazy_import_isolation():
    """Importing arrayff.parallel must not eagerly load heavy dependencies."""
    code = (
        "import sys, arrayff.parallel; "
        "from arrayff.parallel import protocol, registry, dispatch, threads; "
        "banned = ('numpy','joblib','ray','dask','distributed','dask_mpi',"
        "'mpi4py','torch','ase','scipy'); "
        "loaded = [m for m in banned if m in sys.modules]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_aliases_capabilities_and_nested_worker_guard():
    assert normalize_backend("process") == "multiprocessing"
    assert normalize_backend("dask_mpi") == "dask-mpi"
    assert normalize_backend("mpi4py") == "mpi"
    assert resolve_engine("process", 4) == "multiprocessing"
    assert (
        resolve_engine("dask", 4, is_dask_available=lambda: True) == "dask"
    )
    assert (
        resolve_engine("dask-mpi", 4, is_dask_mpi_available=lambda: True)
        == "dask-mpi"
    )
    assert resolve_engine("mpi", 4, is_mpi_available=lambda: True) == "mpi"
    with pytest.raises(MissingBackendError):
        resolve_engine("dask", 4, is_dask_available=lambda: False)
    with pytest.raises(MissingBackendError):
        resolve_engine("dask-mpi", 4, is_dask_mpi_available=lambda: False)
    with pytest.raises(MissingBackendError):
        resolve_engine("mpi", 4, is_mpi_available=lambda: False)

    assert not in_worker_process()
    mark_worker_process(True)
    try:
        assert in_worker_process()
        assert (
            resolve_engine("multiprocessing", 4, nested_policy="serial")
            == "serial"
        )
    finally:
        mark_worker_process(False)
    assert not in_worker_process()

    flags = parallel_map(
        _check_in_worker, [0, 1, 2, 3], backend="process", workers=2
    )
    assert flags == [True, True, True, True]

    with get_executor("auto", nworkers=1) as ex:
        assert isinstance(ex, SerialExecutor)
        assert isinstance(ex.capabilities, ExecutorCapabilities)
    with get_executor("thread", nworkers=2, thread_limit=None) as ex:
        assert ex.map(_add_pair, [1, 2, 3], [10, 20, 30]) == [11, 22, 33]


def test_broadcast_handle_state_factory_and_multi_iterable_map():
    arr = np.arange(12, dtype=np.float64)
    with ProcessExecutor(nworkers=2) as ex:
        assert ex.map(_add_pair, [1, 2, 3], [4, 5, 6], timeout=30.0) == [
            5,
            7,
            9,
        ]
        # SHM broadcast for ndarray and file broadcast for dict.
        with ex.scatter(arr) as h_arr, ex.scatter({"offset": 7}) as h_dict:
            assert isinstance(h_arr, BroadcastHandle)
            assert h_arr.kind == "shm"
            assert h_dict.kind == "file"
            assert np.array_equal(resolve_broadcast(h_arr), arr)
            assert resolve_broadcast(h_dict) == {"offset": 7}
            futs = [ex.submit(_add_shared, i, h_dict) for i in range(4)]
            assert [ex.get(f) for f in futs] == [7, 8, 9, 10]
        assert executor_map(
            ex, _add_shared, range(5), shared_args=({"offset": 20},)
        ) == [20, 21, 22, 23, 24]
    clear_broadcast_cache()

    # state_factory runs once per worker across serial/thread/process/joblib.
    for backend in ("serial", "thread", "process", "joblib"):
        out = parallel_map(
            _use_derived_state,
            [1, 2, 3, 4],
            backend=backend,
            workers=2,
            shared_state={"base": 3},
            state_factory=_build_derived_state,
        )
        assert out == [31, 32, 33, 34]


def test_iter_ordered_generic_executors_and_pools():
    items = list(range(12))
    expected = [x * x for x in items]
    for backend in ("serial", "thread", "multiprocessing", "joblib"):
        with get_executor(backend, nworkers=2) as ex:
            got = list(
                iter_ordered(
                    ex, _square, items, inflight_limit=4, buffer_limit=6
                )
            )
            assert got == expected

    # Persistent two-phase reuse on SerialWorkerPool and LocalWorkerPool.
    for backend in ("serial", "multiprocessing"):
        with get_worker_pool(
            _make_stateful_worker, backend=backend, size=2
        ) as pool:
            assert isinstance(pool, WorkerPoolProtocol)
            phase1 = list(iter_ordered_pool(pool, "echo", [1, 2, 3]))
            phase2 = list(iter_ordered_pool(pool, "echo", [4, 5, 6, 7]))
            assert phase1 == [3, 6, 9]
            assert phase2 == [12, 15, 18, 21]


def test_local_worker_pool_affinity_deferred_mirror_and_crash_respawn():
    spec = MethodCacheSpec(
        lru_slots={0: ("payload", 2)},
        kw_latest_slots={"table": "table"},
        affinity_arg=0,
    )
    # 1. Verify SerialWorkerPool deferred mirror on failure + kw cache hit.
    with SerialWorkerPool(
        _make_stateful_worker, method_cache_specs={"compute": spec}
    ) as spool:
        # First call fails: mirror must NOT mark key "k1" as cached!
        spool.submit(
            "compute",
            {"v": 5},
            1,
            meta="m_fail",
            cache_keys={0: "k1", "table": "t1"},
            table={"bias": 10},
            fail=True,
        )
        res_f = spool.wait_batch()
        assert len(res_f) == 1
        assert res_f[0][1] == "m_fail" and isinstance(res_f[0][2], ValueError)
        # Next call with same keys MUST succeed (no KeyError from dirty mirror).
        val = spool.run_one(
            "compute",
            {"v": 5},
            2,
            cache_keys={0: "k1", "table": "t1"},
            table={"bias": 10},
        )
        assert val[:3] == (0, 1, 17)
        # Next call hits BOTH positional LRU and keyword latest cache.
        val2 = spool.run_one(
            "compute",
            {"v": 999},  # ignored because CACHE_SENTINEL is sent
            3,
            cache_keys={0: "k1", "table": "t1"},
            table={"bias": 999},
        )
        assert val2[:3] == (0, 2, 18)

    # 2. Real LocalWorkerPool: affinity, exception isolation & crash respawn.
    with LocalWorkerPool(
        _make_stateful_worker,
        size=2,
        worker_threads=1,
        method_cache_specs={"compute": spec},
    ) as pool:
        r1 = pool.run_one(
            "compute",
            {"v": 10},
            1,
            cache_keys={0: "A", "table": "t1"},
            table={"bias": 2},
        )
        pid_slot0 = r1[3]
        assert r1[:3] == (0, 1, 13)
        # Same affinity key "A" routes back to slot 0 and hits worker cache.
        r2 = pool.run_one(
            "compute",
            {"v": -999},
            4,
            cache_keys={0: "A", "table": "t1"},
            table={"bias": -999},
        )
        assert r2[0] == 0 and r2[2] == 16 and r2[3] == pid_slot0

        # Single-task exception returns (None, meta, exc) without crashing.
        pool.submit(
            "compute",
            {"v": 1},
            1,
            meta="bad_task",
            cache_keys={0: "B"},
            fail=True,
        )
        b_err = pool.wait_batch()
        assert len(b_err) == 1
        assert b_err[0][0] is None and b_err[0][1] == "bad_task"
        assert isinstance(b_err[0][2], ValueError)

        # Hard child process crash (os._exit(1)) is isolated and slot respawns!
        pool.submit("crash_now", 0, meta="killer")
        b_crash = pool.wait_batch()
        assert len(b_crash) == 1
        assert b_crash[0][0] is None and b_crash[0][1] == "killer"
        assert isinstance(b_crash[0][2], RuntimeError)
        # Pool stays fully operational with fresh PIDs on respawned slot.
        r_after = pool.run_one("echo", 7)
        assert r_after == 21


def test_dask_and_dask_mpi_mocked_executor_and_worker_pool(monkeypatch):
    """Mock test for DaskExecutor, DaskWorkerPool & DaskMPISession."""

    class FakeKilledWorker(Exception):
        pass

    class FakeFuture:
        def __init__(self, key: str, value=None, exc=None):
            self.key = key
            self._value = value
            self._exc = exc
            self._done = True
            self.released = False

        def done(self) -> bool:
            return self._done

        def result(self):
            if self._exc is not None:
                raise self._exc
            return self._value

        def release(self) -> None:
            self.released = True

    submitted_calls: list[dict[str, object]] = []
    worker_addrs = ["tcp://10.0.0.1:10001", "tcp://10.0.0.2:10002"]

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.init_args = args
            self.init_kwargs = kwargs
            self.closed = False
            self.shutdown_called = False
            self.plugins: list[object] = []
            self._seq = 0

        def register_plugin(self, plugin, name=None):
            self.plugins.append((name, plugin))

        def scheduler_info(self):
            return {"workers": {a: {} for a in worker_addrs}}

        def wait_for_workers(self, n, timeout=None):
            del n, timeout

        def scatter(self, val, broadcast=False):
            del broadcast
            if isinstance(val, list):
                out = []
                for item in val:
                    self._seq += 1
                    out.append(FakeFuture(f"scat-{self._seq}", value=item))
                return out
            if isinstance(val, dict):
                if not val:
                    raise ValueError("not enough values to unpack")
                out_d = {}
                for k, v in val.items():
                    self._seq += 1
                    out_d[k] = FakeFuture(f"scat-{self._seq}", value=v)
                return out_d
            self._seq += 1
            return FakeFuture(f"scat-{self._seq}", value=val)

        def submit(self, fn, *args, **kwargs):
            self._seq += 1
            submitted_calls.append(
                {"fn": fn, "args": args, "kwargs": dict(kwargs)}
            )
            # Execute immediately in-process to verify _dask_pool_init/invoke!
            r_args = tuple(
                a.result() if isinstance(a, FakeFuture) else a for a in args
            )
            call_kw = {
                k: v.result() if isinstance(v, FakeFuture) else v
                for k, v in kwargs.items()
                if k
                not in (
                    "workers",
                    "allow_other_workers",
                    "pure",
                    "resources",
                )
            }
            if fn.__name__ == "_dask_pool_invoke" and r_args[2] == "die":
                return FakeFuture(
                    f"fut-{self._seq}", exc=FakeKilledWorker("lost")
                )
            try:
                val = fn(*r_args, **call_kw)
                return FakeFuture(f"fut-{self._seq}", value=val)
            except Exception as exc:
                return FakeFuture(f"fut-{self._seq}", exc=exc)

        def gather(self, futs, errors="raise"):
            out = []
            for f in futs:
                try:
                    out.append(f.result())
                except Exception:
                    if errors == "skip":
                        continue
                    raise
            return out

        def map(self, fn, *seqs, pure=False):
            return [
                self.submit(fn, *row, pure=pure)
                for row in zip(*seqs, strict=False)
            ]

        def cancel(self, fut):
            fut._done = True

        def close(self):
            self.closed = True

        def shutdown(self):
            self.shutdown_called = True

    class FakeWaitResult:
        def __init__(self, done, not_done):
            self.done = done
            self.not_done = not_done

    fake_dist = types.ModuleType("distributed")
    fake_dist.Client = FakeClient  # type: ignore[attr-defined]
    fake_dist.Future = FakeFuture  # type: ignore[attr-defined]
    fake_dist.LocalCluster = lambda **kw: types.SimpleNamespace(  # type: ignore[attr-defined]
        kw=kw, close=lambda: None
    )
    fake_dist.wait = lambda futs, timeout=None, return_when="ALL_COMPLETED": (  # type: ignore[attr-defined]
        FakeWaitResult(set(futs[:1]), set(futs[1:]))
        if return_when == "FIRST_COMPLETED"
        else FakeWaitResult(set(futs), set())
    )
    monkeypatch.setitem(sys.modules, "distributed", fake_dist)

    # 1. DaskExecutor verifies pure=False, scatter, capabilities, map.
    with DaskExecutor(nworkers=2) as dex:
        assert dex.capabilities.is_distributed
        assert dex.capabilities.supports_affinity
        assert dex.nworkers == 2
        with dex.scatter({"offset": 5}) as h:
            assert h.kind == "dask"
            f = dex.submit(_add_shared, 10, h)
            assert dex.get(f) == 15
        assert submitted_calls[-1]["kwargs"]["pure"] is False
        assert dex.map(_add_pair, [1, 2], [3, 4]) == [4, 6]

    # 2. DaskWorkerPool verifies worker pinning, kw cache affinity, & recovery.
    spec = MethodCacheSpec(
        lru_slots={0: ("payload", 2)},
        kw_latest_slots={"table": "table"},
        affinity_arg=0,
    )
    with DaskWorkerPool(
        _make_stateful_worker,
        size=2,
        method_cache_specs={"compute": spec},
    ) as dpool:
        assert isinstance(dpool, WorkerPoolProtocol)
        assert dpool.size == 2
        res1 = dpool.run_one(
            "compute",
            {"v": 4},
            1,
            cache_keys={0: "C1", "table": "T1"},
            table={"bias": 6},
        )
        assert res1[:3] == (0, 1, 11)
        # Second call sends CACHE_SENTINEL and stays on slot 0.
        res2 = dpool.run_one(
            "compute",
            {"v": -1},
            2,
            cache_keys={0: "C1", "table": "T1"},
            table={"bias": -1},
        )
        assert res2[:3] == (0, 2, 12)
        # KilledWorker triggers slot recovery without raising from wait_batch.
        dpool.submit("die", 0, meta="dead_meta")
        wres = dpool.wait_batch()
        assert len(wres) == 1
        assert wres[0][1] == "dead_meta"
        assert isinstance(wres[0][2], FakeKilledWorker)

    # 3. DaskMPISession checks MPI size >= 3 and initializes cleanly.
    init_calls: list[dict[str, object]] = []
    fake_dask_mpi = types.ModuleType("dask_mpi")
    fake_dask_mpi.initialize = lambda **kw: init_calls.append(kw)  # type: ignore[attr-defined]
    fake_mpi_mod = types.ModuleType("mpi4py")
    fake_mpi_comm = types.SimpleNamespace(
        Get_size=lambda: 2, Get_rank=lambda: 0
    )
    fake_mpi_mod.MPI = types.SimpleNamespace(COMM_WORLD=fake_mpi_comm)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dask_mpi", fake_dask_mpi)
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi_mod)

    from arrayff.parallel.backends import dask as dask_mod

    monkeypatch.setattr(dask_mod, "_DASK_MPI_CLIENT", None)
    with pytest.raises(ValueError, match="at least 3 MPI ranks"):
        DaskMPISession().start()

    fake_mpi_comm.Get_size = lambda: 4
    with DaskMPISession(
        worker_threads=2, interface="eth0", shutdown_on_exit=True
    ) as sess:
        assert sess.client is not None
        assert init_calls[-1]["nthreads"] == 1
        assert init_calls[-1]["interface"] == "eth0"
    assert sess.owns_init is False


def test_mpi_mocked_comm_and_pool_modes(monkeypatch):
    """Mocked mpi4py tests comm/pool modes, SPMD non-root exit & bcast."""
    import concurrent.futures as cf

    class FakeComm:
        def __init__(self, rank: int, size: int):
            self._rank = rank
            self._size = size
            self.bcast_calls: list[object] = []

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return self._size

        def bcast(self, obj, root=0):
            del root
            self.bcast_calls.append(obj)
            return obj

    class FakeCommExecutor:
        def __init__(self, comm, root=0):
            self._comm = comm
            self._root = root
            self._pool = None

        def __enter__(self):
            if self._comm.Get_rank() != self._root:
                return None
            self._pool = cf.ThreadPoolExecutor(max_workers=2)
            return self._pool

        def __exit__(self, *args):
            if self._pool is not None:
                self._pool.shutdown(wait=True)

    fake_mpi_pkg = types.ModuleType("mpi4py")
    fake_mpi_futures = types.ModuleType("mpi4py.futures")
    fake_mpi_futures.MPICommExecutor = FakeCommExecutor  # type: ignore[attr-defined]
    fake_mpi_futures.MPIPoolExecutor = lambda **kw: cf.ThreadPoolExecutor(  # type: ignore[attr-defined]
        max_workers=kw.get("max_workers") or 2
    )
    comm_root = FakeComm(rank=0, size=4)
    fake_mpi_pkg.MPI = types.SimpleNamespace(COMM_WORLD=comm_root)  # type: ignore[attr-defined]
    fake_mpi_pkg.futures = fake_mpi_futures  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi_pkg)
    monkeypatch.setitem(sys.modules, "mpi4py.futures", fake_mpi_futures)

    # Root rank gets an active MPIExecutor with honest capabilities.
    with MPISession(comm=comm_root, shared_state={"offset": 11}) as mex:
        assert mex is not None
        assert mex.is_driver is True
        assert mex.capabilities.is_distributed is True
        assert mex.capabilities.supports_cancel is False
        assert mex.capabilities.supports_dynamic_scatter is False
        assert mex.capabilities.requires_spmd is True
        assert mex.map(_square, [1, 2, 3]) == [1, 4, 9]
        assert mex.map_shared(_add_shared, [1, 2]) == [12, 13]

    # Non-root rank exits quietly with None.
    comm_worker = FakeComm(rank=1, size=4)
    with MPISession(comm=comm_worker) as mex_w:
        assert mex_w is None

    # Pool mode also works cleanly.
    with MPIExecutor(mode="pool", nworkers=2) as pex:
        assert pex.mode == "pool"
        assert pex.capabilities.requires_spmd is False
        assert pex.map(_add_pair, [1, 2], [10, 20]) == [11, 22]

    # Single-rank comm mode raises clear ValueError.
    with pytest.raises(ValueError, match="at least 2 MPI ranks"):
        MPIExecutor(mode="comm", comm=FakeComm(rank=0, size=1))


def test_ray_worker_pool_mocked_hosted_and_deferred_mirror(monkeypatch):
    """Mocked RayWorkerPool verifies hosted worker_factory & deferred mirror."""

    class FakeRayActorError(Exception):
        pass

    fake_exc_mod = types.ModuleType("ray.exceptions")
    fake_exc_mod.RayActorError = FakeRayActorError  # type: ignore[attr-defined]

    class FakeRef:
        def __init__(self, value=None, exc=None):
            self.value = value
            self.exc = exc

        def hex(self) -> str:
            return f"{id(self):x}"

    fake_ray = types.ModuleType("ray")
    fake_ray.ObjectRef = FakeRef  # type: ignore[attr-defined]
    fake_ray.is_initialized = lambda: True  # type: ignore[attr-defined]
    fake_ray.cluster_resources = lambda: {"CPU": 4.0, "GPU": 0.0}  # type: ignore[attr-defined]
    fake_ray.put = lambda val: FakeRef(value=val)  # type: ignore[attr-defined]
    fake_ray.kill = lambda actor, no_restart=True: None  # type: ignore[attr-defined]
    fake_ray.get = lambda obj: (  # type: ignore[attr-defined]
        [fake_ray.get(r) for r in obj]  # type: ignore[attr-defined]
        if isinstance(obj, list)
        else (
            (_ for _ in ()).throw(obj.exc)
            if obj.exc is not None
            else obj.value
        )
    )
    fake_ray.wait = lambda refs, num_returns=1, timeout=None, **kw: (  # type: ignore[attr-defined]
        list(refs[: min(len(refs), num_returns)]),
        list(refs[min(len(refs), num_returns) :]),
    )

    class _RemoteCls:
        def __init__(self, cls):
            self._cls = cls

        def options(self, **_kw):
            return self

        def remote(self, *args):
            real_args = [
                a.value if isinstance(a, FakeRef) else a for a in args
            ]
            inst = self._cls(*real_args)

            class _Handle:
                def __getattr__(_self, name):
                    fn = getattr(inst, name)

                    class _RemoteMethod:
                        def remote(_m, *m_args, **m_kw):
                            ra = [
                                a.value if isinstance(a, FakeRef) else a
                                for a in m_args
                            ]
                            rkw = {
                                k: (v.value if isinstance(v, FakeRef) else v)
                                for k, v in m_kw.items()
                            }
                            try:
                                return FakeRef(value=fn(*ra, **rkw))
                            except Exception as exc:
                                return FakeRef(exc=exc)

                    return _RemoteMethod()

            return _Handle()

    fake_ray.remote = lambda cls: _RemoteCls(cls)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.exceptions", fake_exc_mod)

    spec = MethodCacheSpec(
        lru_slots={0: ("payload", 2)},
        kw_latest_slots={"table": "table"},
        affinity_arg=0,
    )
    with RayWorkerPool(
        _make_stateful_worker,
        size=2,
        method_cache_specs={"compute": spec},
    ) as rpool:
        assert isinstance(rpool, WorkerPoolProtocol)
        # Failing call must NOT poison mirror.
        rpool.submit(
            "compute",
            {"v": 5},
            1,
            meta="bad",
            cache_keys={0: "R1", "table": "T1"},
            table={"bias": 3},
            fail=True,
        )
        res_bad = rpool.wait_batch()
        assert res_bad[0][1] == "bad" and isinstance(res_bad[0][2], ValueError)
        # Subsequent call with same keys succeeds and caches both pos + kw.
        v1 = rpool.run_one(
            "compute",
            {"v": 5},
            2,
            cache_keys={0: "R1", "table": "T1"},
            table={"bias": 3},
        )
        assert v1[:3] == (0, 1, 10)
        v2 = rpool.run_one(
            "compute",
            {"v": -999},
            4,
            cache_keys={0: "R1", "table": "T1"},
            table={"bias": -999},
        )
        assert v2[:3] == (0, 2, 12)


def test_downstream_import_compatibility_contract():
    """Guard import paths used by GraphAtoms, Adsorption, and RxNetGen."""
    from arrayff.parallel.executors import (
        ProcessExecutor as ExProcess,
        SerialExecutor as ExSerial,
        ThreadExecutor as ExThread,
        _SerialFuture,
        parallel_map as ex_pmap,
    )
    from arrayff.parallel.runtime import (
        compute_worker_slots as rt_slots,
        create_local_actor,
        ensure_ray_initialized,
        ray_available,
        ray_wait_ready,
        resolve_engine as rt_resolve,
    )
    from arrayff.parallel.shm import (
        SharedArrayBundle as ShmBundle,
        SharedArrayRef,
        resolve_shared_arrays as shm_resolve,
    )
    from arrayff.parallel.streaming import ReorderBuffer as StrReorder
    from arrayff.parallel.threads import (
        DEFAULT_THREAD_ENV as ThEnv,
        apply_thread_budget as th_apply,
        limit_threads as th_limit,
    )

    assert all(
        obj is not None
        for obj in (
            ExProcess,
            ExSerial,
            ExThread,
            _SerialFuture,
            ex_pmap,
            rt_slots,
            create_local_actor,
            ensure_ray_initialized,
            ray_available,
            ray_wait_ready,
            rt_resolve,
            ShmBundle,
            SharedArrayRef,
            shm_resolve,
            StrReorder,
            ThEnv,
            th_apply,
            th_limit,
        )
    )
    with ExProcess(nworkers=2) as px:
        assert hasattr(px, "_pool")


def test_isolate_ase_mpi_hook_subprocess():
    """isolate_ase_mpi sets an importable ASE >= 3.30 world hook module."""
    import importlib
    import subprocess

    from arrayff.parallel.threads import ASE_PARALLEL_WORLD_HOOK

    assert ASE_PARALLEL_WORLD_HOOK() is None
    env = dict(os.environ)
    env.pop("ASE_PARALLEL_WORLD_HOOK", None)
    code = (
        "import importlib, os; "
        "from arrayff.parallel.threads import isolate_ase_mpi; "
        "isolate_ase_mpi(); "
        "mod_path = os.environ['ASE_PARALLEL_WORLD_HOOK']; "
        "mod = importlib.import_module(mod_path); "
        "assert mod.ASE_PARALLEL_WORLD_HOOK() is None; "
        "import ase.parallel as ap; "
        "assert ap.world.size == 1"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    # Also verify current process import contract directly.
    mod = importlib.import_module("arrayff.parallel.threads")
    assert mod.ASE_PARALLEL_WORLD_HOOK() is None


class _LargeFactoryWorker:
    def __init__(self, blob: bytes) -> None:
        self._n = len(blob)

    def size(self) -> int:
        return self._n


class _LargeWorkerFactory:
    def __init__(self, nbytes: int) -> None:
        self._blob = b"x" * nbytes

    def __call__(self, slot: int) -> _LargeFactoryWorker:
        del slot
        return _LargeFactoryWorker(self._blob)


def test_local_worker_pool_large_factory_two_phase_boot():
    """Factory pickles larger than OS pipe buffers (>64 KiB) boot cleanly."""
    with LocalWorkerPool(_LargeWorkerFactory(256 * 1024), size=4) as pool:
        for i in range(4):
            pool.submit("size", meta=i)
        out = sorted(val for val, _meta, exc in pool.drain() if exc is None)
        assert out == [256 * 1024] * 4
