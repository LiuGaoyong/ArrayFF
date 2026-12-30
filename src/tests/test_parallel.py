"""Tests for ``arrayff.parallel`` unified parallel execution layer."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import types
from typing import Any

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


def _isolate_mock_worker_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore driver worker-flag and thread env after in-process mocks."""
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
    for key in DEFAULT_THREAD_ENV:
        val = os.environ.get(key)
        if val is None:
            monkeypatch.setenv(key, "")
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)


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
    _isolate_mock_worker_state(monkeypatch)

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
    _isolate_mock_worker_state(monkeypatch)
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
    _isolate_mock_worker_state(monkeypatch)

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


def test_detect_available_cpus_respects_affinity_and_slurm(monkeypatch):
    """detect_available_cpus narrows by Linux sched_getaffinity and Slurm."""
    from arrayff.parallel.registry import detect_available_cpus

    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(12)), raising=False
    )
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("SLURM_CPUS_ON_NODE", raising=False)
    assert detect_available_cpus() == 12

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    assert detect_available_cpus() == 8

    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "6(x2)")
    assert detect_available_cpus() == 6


def test_slot_scheduler_o1_load_balance_and_affinity_index():
    """_SlotScheduler routes by min load + inverted cache-affinity index."""
    from arrayff.parallel.protocol import _SlotScheduler

    spec = MethodCacheSpec(latest_slots={0: "blob"}, affinity_arg=0)
    sched = _SlotScheduler(size=4, max_per_worker=2)
    assert sched.has_idle is True
    s0 = sched.pick_slot(spec, {0: "kA"})
    sched.acquire(s0)
    assert sched.total_inflight == 1
    sched.release(s0)
    sched.commit_updates(s0, [("blob", "kA", True, 1)])
    # With all slots idle, affinity routes back to s0.
    assert sched.pick_slot(spec, {0: "kA"}) == s0
    # Overwrite s0 with kB -> kA evicted from affinity index.
    sched.commit_updates(s0, [("blob", "kB", True, 1)])
    assert sched.pick_slot(spec, {0: "kB"}) == s0
    sched.reset_slot(s0)
    assert sched.inflight[s0] == 0
    for s in range(4):
        sched.acquire(s)
        sched.acquire(s)
    assert sched.has_idle is False
    sched.reset_all()
    assert sched.has_idle is True and sched.total_inflight == 0


def test_broadcast_handle_shm_dict_and_mpi_bcast_cache():
    """BroadcastHandle supports zero-copy shm_dict and mpi_bcast resolution."""
    from arrayff.parallel.protocol import _register_mpi_broadcast

    arrs = {
        "pos": np.arange(12, dtype=np.float64).reshape(4, 3),
        "z": np.array([29, 29, 8, 6], dtype=np.int32),
    }
    with BroadcastHandle.from_shm_dict(arrs) as h:
        assert h.kind == "shm_dict"
        got = h.resolve()
        assert np.array_equal(got["pos"], arrs["pos"])
        assert np.array_equal(got["z"], arrs["z"])
        assert not got["pos"].flags.writeable

    key = "mpi_bcast:unit_test_key"
    _register_mpi_broadcast(key, {"alpha": 42})
    h_mpi = BroadcastHandle(
        kind="mpi_bcast", key=key, payload=None, _owner=False
    )
    assert h_mpi.resolve() == {"alpha": 42}
    clear_broadcast_cache()


def _sum_scaled(x: int, factor: dict[str, int]) -> int:
    return x * factor["k"]


def test_chunked_executor_map_thread_process_joblib():
    """Adaptive chunking across Thread, Process, and Joblib preserves order."""
    items = list(range(120))
    scale = {"k": 3}
    expected = [x * 3 for x in items]

    with ThreadExecutor(nworkers=4) as tx:
        assert tx.map(lambda x: x * 3, items) == expected
        assert (
            executor_map(tx, _sum_scaled, items, shared_args=(scale,))
            == expected
        )

    with ProcessExecutor(nworkers=2, shared_state={"arr": np.ones(6000)}) as px:
        assert (
            executor_map(
                px, _sum_scaled, items, shared_args=(scale,), chunksize=15
            )
            == expected
        )

    with JoblibExecutor(nworkers=2) as jx:
        assert (
            jx.map(_sum_scaled, items, shared_state=scale, chunksize=20)
            == expected
        )
        assert jx.scatter({"a": np.zeros(8)}).kind == "shm_dict"


class _ArraySumWorker(WorkerCacheMixin):
    def __init__(self, slot: int) -> None:
        self._init_worker_cache()
        self.slot = slot

    def dot(self, arr: np.ndarray, idx: int) -> float:
        return float(np.sum(arr)) + float(idx)

    def fail_on(self, x: int) -> int:
        if x < 0:
            raise ValueError("negative")
        return x * 2


def _make_array_sum_worker(slot: int) -> _ArraySumWorker:
    return _ArraySumWorker(slot)


def test_local_worker_pool_selector_submit_many_and_protocol5_arrays():
    """LocalWorkerPool handles submit_many, protocol-5 arrays, and streaming."""
    spec = {"dot": MethodCacheSpec(latest_slots={0: "arr"}, affinity_arg=0)}
    arr = np.arange(1024, dtype=np.float64)
    base = float(np.sum(arr))
    with LocalWorkerPool(
        _make_array_sum_worker,
        size=3,
        max_inflight_per_worker=2,
        method_cache_specs=spec,
    ) as pool:
        cids = pool.submit_many(
            "dot",
            [(arr, i) for i in range(12)],
            metas=range(12),
            cache_keys_iter=[{0: "v1"}] * 12,
        )
        assert len(cids) == 12
        results = dict(
            (meta, val) for val, meta, exc in pool.drain() if exc is None
        )
        assert results == {i: base + i for i in range(12)}
        streamed = list(
            iter_ordered_pool(
                pool,
                "dot",
                range(10),
                args_fn=lambda i: (arr, i),
                cache_keys_fn=lambda _i: {0: "v1"},
            )
        )
        assert streamed == [base + i for i in range(10)]


def test_mpi_worker_pool_end_to_end_multi_thread_mock_comm(monkeypatch):
    """MPIWorkerPool runs real multi-rank SPMD protocol over threaded mock."""
    import queue
    import threading

    from arrayff.parallel.backends.mpi import MPIWorkerPoolSession

    n_ranks = 4
    any_src = -2
    any_tag = -1

    class _FakeReq:
        def Test(self) -> bool:
            return True

        def Wait(self) -> None:
            return None

    class _FakeStatus:
        def __init__(self) -> None:
            self.src = 0
            self.tag = 0
            self.nbytes = 0

        def Get_source(self) -> int:
            return self.src

        def Get_tag(self) -> int:
            return self.tag

        def Get_count(self, _dt: Any) -> int:
            return self.nbytes

    class _Fabric:
        def __init__(self, size: int) -> None:
            self.size = size
            self.inboxes: list[list[tuple[int, int, bytes]]] = [
                [] for _ in range(size)
            ]
            self.conds = [threading.Condition() for _ in range(size)]
            self.bcast_barrier = threading.Barrier(size)
            self.bcast_slot: list[Any] = [None]
            self.gather_barrier = threading.Barrier(size)
            self.gather_slot: list[Any] = [None] * size

    fabric = _Fabric(n_ranks)

    class _RankComm:
        def __init__(self, rank: int) -> None:
            self._rank = rank

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return fabric.size

        def Dup(self) -> _RankComm:
            return self

        def Free(self) -> None:
            return None

        def bcast(self, obj: Any, root: int = 0) -> Any:
            if self._rank == root:
                fabric.bcast_slot[0] = obj
            fabric.bcast_barrier.wait()
            val = fabric.bcast_slot[0]
            fabric.bcast_barrier.wait()
            return val

        def Bcast(self, buf_spec: Any, root: int = 0) -> None:
            buf = buf_spec[0]
            if self._rank == root:
                fabric.bcast_slot[0] = bytes(buf)
            fabric.bcast_barrier.wait()
            data = fabric.bcast_slot[0]
            if self._rank != root:
                buf[: len(data)] = data
            fabric.bcast_barrier.wait()

        def gather(self, obj: Any, root: int = 0) -> Any:
            fabric.gather_slot[self._rank] = obj
            fabric.gather_barrier.wait()
            res = list(fabric.gather_slot) if self._rank == root else None
            fabric.gather_barrier.wait()
            return res

        def _deliver(self, data: bytes, dest: int, tag: int) -> None:
            with fabric.conds[dest]:
                fabric.inboxes[dest].append((self._rank, tag, data))
                fabric.conds[dest].notify_all()

        def Isend(self, buf_spec: Any, dest: int, tag: int) -> _FakeReq:
            self._deliver(bytes(buf_spec[0]), dest, tag)
            return _FakeReq()

        def Send(self, buf_spec: Any, dest: int, tag: int) -> None:
            self._deliver(bytes(buf_spec[0]), dest, tag)

        def _find(self, source: int, tag: int) -> int:
            inbox = fabric.inboxes[self._rank]
            for idx, (s, t, _) in enumerate(inbox):
                if (source == any_src or s == source) and (
                    tag == any_tag or t == tag
                ):
                    return idx
            return -1

        def Iprobe(
            self, source: int, tag: int, status: _FakeStatus
        ) -> bool:
            with fabric.conds[self._rank]:
                idx = self._find(source, tag)
                if idx < 0:
                    return False
                s, t, data = fabric.inboxes[self._rank][idx]
                status.src, status.tag, status.nbytes = s, t, len(data)
                return True

        def Probe(self, source: int, tag: int, status: _FakeStatus) -> None:
            with fabric.conds[self._rank]:
                while True:
                    idx = self._find(source, tag)
                    if idx >= 0:
                        s, t, data = fabric.inboxes[self._rank][idx]
                        status.src, status.tag, status.nbytes = (
                            s,
                            t,
                            len(data),
                        )
                        return
                    fabric.conds[self._rank].wait()

        def Recv(self, buf_spec: Any, source: int, tag: int) -> None:
            buf = buf_spec[0]
            with fabric.conds[self._rank]:
                idx = self._find(source, tag)
                assert idx >= 0
                _, _, data = fabric.inboxes[self._rank].pop(idx)
                buf[: len(data)] = data

    fake_mpi = types.SimpleNamespace(
        COMM_WORLD=_RankComm(0),
        ANY_SOURCE=any_src,
        ANY_TAG=any_tag,
        BYTE=object(),
        SUM=object(),
        UNDEFINED=-32766,
        Status=_FakeStatus,
    )
    fake_mpi_pkg = types.ModuleType("mpi4py")
    fake_mpi_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    fake_mpi_futures = types.ModuleType("mpi4py.futures")
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi_pkg)
    monkeypatch.setitem(sys.modules, "mpi4py.futures", fake_mpi_futures)

    specs = {"dot": MethodCacheSpec(latest_slots={0: "arr"}, affinity_arg=0)}
    errors: queue.Queue[BaseException] = queue.Queue()
    driver_results: dict[str, Any] = {}

    def _run_rank(r: int) -> None:
        try:
            with MPIWorkerPoolSession(
                _make_array_sum_worker,
                comm=_RankComm(r),
                method_cache_specs=specs,
            ) as pool:
                if pool is None:
                    assert r != 0
                    return
                assert r == 0
                assert pool.size == n_ranks - 1
                assert pool.capabilities.supports_stateful_pool is True
                assert pool.capabilities.supports_dynamic_scatter is True

                # Idle hardware-tree MPI_Bcast scatter!
                arr = np.arange(64, dtype=np.float64)
                expected_sum = float(np.sum(arr))
                with pool.scatter(arr, broadcast=True) as bh:
                    assert bh.kind == "mpi_bcast"
                    streamed = list(
                        iter_ordered_pool(
                            pool,
                            "dot",
                            range(9),
                            args_fn=lambda i: (bh, i),
                            cache_keys_fn=lambda _i: {0: bh.key},
                        )
                    )
                    driver_results["streamed"] = streamed
                    assert streamed == [expected_sum + i for i in range(9)]

                # Exception isolation + run_one + mid-flight scatter fallback.
                pool.submit("fail_on", -1, meta="bad")
                h_mid = pool.scatter({"k": 1}, broadcast=True)
                assert h_mid.kind == "inline"
                pool.submit("fail_on", 5, meta="good")
                drained = {
                    meta: (val, exc) for val, meta, exc in pool.drain()
                }
                assert isinstance(drained["bad"][1], ValueError)
                assert drained["good"] == (10, None)
                assert pool.run_one("fail_on", 7) == 14
                driver_results["ok"] = True
        except BaseException as exc:
            errors.put(exc)

    threads = [
        threading.Thread(target=_run_rank, args=(r,)) for r in range(n_ranks)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert errors.empty(), errors.get()
    assert driver_results.get("ok") is True


def test_top_level_and_facade_lazy_exports_include_new_apis():
    """Verify new 0.4.0 exports and lazy facade import hygiene."""
    import subprocess

    import arrayff.parallel as par

    for sym in (
        "ASE_PARALLEL_WORLD_HOOK",
        "MPIWorkerPool",
        "MPIWorkerPoolSession",
        "bootstrap_dask_mpi",
        "detect_available_cpus",
        "isolate_ase_mpi",
    ):
        assert hasattr(par, sym), f"Missing {sym} on arrayff.parallel"

    code = (
        "import sys; "
        "from arrayff.parallel.runtime import "
        "resolve_engine, detect_available_cpus; "
        "assert detect_available_cpus() >= 1; "
        "assert 'dask' not in sys.modules; "
        "assert 'ray' not in sys.modules; "
        "assert 'mpi4py' not in sys.modules; "
        "assert 'joblib' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dask_worker_pool_actors_mode_and_coalescing_mocked(monkeypatch):
    """DaskWorkerPool use_actors=True bypasses registry and supports cache."""
    _isolate_mock_worker_state(monkeypatch)

    class _FakeActorFut:
        def __init__(self, val: Any = None, exc: Exception | None = None):
            self._val = val
            self._exc = exc

        def done(self) -> bool:
            return True

        def add_done_callback(self, fn: Any) -> None:
            fn(self)

        def result(self, timeout: float | None = None) -> Any:
            del timeout
            if self._exc is not None:
                raise self._exc
            return self._val

    class _FakeActorProxy:
        def __init__(self, obj: Any) -> None:
            self._obj = obj

        def invoke(self, *args: Any) -> _FakeActorFut:
            try:
                return _FakeActorFut(self._obj.invoke(*args))
            except Exception as exc:
                return _FakeActorFut(exc=exc)

        def close(self) -> _FakeActorFut:
            self._obj.close()
            return _FakeActorFut(None)

    class _FakeDaskClient:
        def __init__(self) -> None:
            self.scatter_calls = 0

        def scheduler_info(self) -> dict[str, Any]:
            return {"workers": {"tcp://w0:1": {}, "tcp://w1:1": {}}}

        def scatter(self, data: Any, broadcast: bool = False) -> Any:
            del broadcast
            self.scatter_calls += 1
            if isinstance(data, list) and len(data) == 1:
                return [_FakeActorFut(data[0])]
            return _FakeActorFut(data)

        def submit(self, fn: Any, *args: Any, **kw: Any) -> _FakeActorFut:
            resolved = [
                a.result() if isinstance(a, _FakeActorFut) else a for a in args
            ]
            if kw.get("actors"):
                return _FakeActorFut(_FakeActorProxy(fn(*resolved)))
            return _FakeActorFut(fn(*resolved))

        def gather(self, futs: list[_FakeActorFut], **kw: Any) -> list[Any]:
            del kw
            return [f.result() for f in futs]

        def cancel(self, fut: Any) -> None:
            del fut

    fake_dist = types.ModuleType("distributed")
    fake_dist.Future = _FakeActorFut  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "distributed", fake_dist)

    client = _FakeDaskClient()
    spec = {"dot": MethodCacheSpec(latest_slots={0: "arr"}, affinity_arg=0)}
    arr = np.arange(16, dtype=np.float64)
    with DaskWorkerPool(
        _make_array_sum_worker,
        client=client,
        method_cache_specs=spec,
        use_actors=True,
        coalesce_ms=0.5,
    ) as pool:
        # Single bundled scatter for (factory, specs)!
        assert client.scatter_calls == 1
        assert pool.size == 2
        pool.submit_many(
            "dot",
            [(arr, i) for i in range(6)],
            metas=range(6),
            cache_keys_iter=[{0: "v1"}] * 6,
        )
        got = {m: v for v, m, exc in pool.drain() if exc is None}
        assert got == {i: float(np.sum(arr)) + i for i in range(6)}


def test_mpi_hierarchical_bcast_and_mprobe_mocked(monkeypatch):
    """Verify 2-level Bcast, MPI-3 Mprobe/Mrecv, and large-send cap."""
    import queue
    import threading
    from arrayff.parallel import MPIWorkerPoolSession
    from arrayff.parallel.backends import mpi as mpi_mod

    class _FakeStatus:
        def __init__(self) -> None:
            self._src = 0
            self._tag = 0
            self._count = 0

        def Get_source(self) -> int:
            return self._src

        def Get_tag(self) -> int:
            return self._tag

        def Get_count(self, _dt: Any = None) -> int:
            return self._count

    class _FakeMsg:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def Recv(self, buf_spec: Any) -> None:
            buf = buf_spec[0]
            buf[: len(self._data)] = self._data

    class _FakeReq:
        def Test(self) -> bool:
            return True

        def Wait(self) -> None:
            return None

    class _GroupFabric:
        def __init__(self, n: int) -> None:
            self.n = n
            self.bar = threading.Barrier(n)
            self.bcast_val: Any = None
            self.bcast_bytes: bytes = b""
            self.bcast_count = 0
            self.mboxes: list[list[tuple[int, int, bytes]]] = [
                [] for _ in range(n)
            ]
            self.cond = threading.Condition()

    class _FakeComm:
        def __init__(
            self,
            fab: _GroupFabric,
            rank: int,
            node_fab: _GroupFabric | None = None,
            node_rank: int = 0,
            leaders_fab: _GroupFabric | None = None,
            leader_rank: int | None = None,
        ) -> None:
            self._fab = fab
            self._rank = rank
            self._node_fab = node_fab
            self._node_rank = node_rank
            self._leaders_fab = leaders_fab
            self._leader_rank = leader_rank
            self.freed = False

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return self._fab.n

        def Dup(self) -> _FakeComm:
            return _FakeComm(
                self._fab,
                self._rank,
                self._node_fab,
                self._node_rank,
                self._leaders_fab,
                self._leader_rank,
            )

        def Free(self) -> None:
            self.freed = True

        def Split_type(self, _stype: int, key: int = 0) -> _FakeComm:
            del key
            assert self._node_fab is not None
            return _FakeComm(self._node_fab, self._node_rank)

        def Split(self, color: int, key: int = 0) -> Any:
            del key
            if color == -32766 or self._leader_rank is None:
                return _COMM_NULL
            assert self._leaders_fab is not None
            return _FakeComm(self._leaders_fab, self._leader_rank)

        def allreduce(self, val: int, op: Any = None) -> int:
            del op
            self._fab.bar.wait()
            if self._rank == 0:
                self._fab.bcast_val = 0
            self._fab.bar.wait()
            with self._fab.cond:
                self._fab.bcast_val += val
            self._fab.bar.wait()
            return int(self._fab.bcast_val)

        def bcast(self, val: Any, root: int = 0) -> Any:
            if self._rank == root:
                self._fab.bcast_val = val
            self._fab.bar.wait()
            res = self._fab.bcast_val
            self._fab.bar.wait()
            return res

        def Bcast(self, buf_spec: Any, root: int = 0) -> None:
            buf = buf_spec[0]
            if self._rank == root:
                self._fab.bcast_bytes = bytes(buf)
                self._fab.bcast_count += 1
            self._fab.bar.wait()
            if self._rank != root:
                buf[: len(self._fab.bcast_bytes)] = self._fab.bcast_bytes
            self._fab.bar.wait()

        def gather(self, val: Any, root: int = 0) -> Any:
            if self._rank == root:
                self._fab.bcast_val = [None] * self._fab.n
            self._fab.bar.wait()
            with self._fab.cond:
                self._fab.bcast_val[self._rank] = val
            self._fab.bar.wait()
            res = list(self._fab.bcast_val) if self._rank == root else None
            self._fab.bar.wait()
            return res

        def Isend(self, buf_spec: Any, dest: int, tag: int) -> _FakeReq:
            data = bytes(buf_spec[0])
            with self._fab.cond:
                self._fab.mboxes[dest].append((self._rank, tag, data))
                self._fab.cond.notify_all()
            return _FakeReq()

        def Send(self, buf_spec: Any, dest: int, tag: int) -> None:
            self.Isend(buf_spec, dest=dest, tag=tag)

        def _pop_match(
            self, source: int, tag: int, status: _FakeStatus
        ) -> _FakeMsg | None:
            mb = self._fab.mboxes[self._rank]
            for idx, (s, t, d) in enumerate(mb):
                if (source == -2 or s == source) and (tag == -1 or t == tag):
                    mb.pop(idx)
                    status._src = s
                    status._tag = t
                    status._count = len(d)
                    return _FakeMsg(d)
            return None

        def Improbe(
            self, source: int, tag: int, status: _FakeStatus
        ) -> _FakeMsg | None:
            with self._fab.cond:
                return self._pop_match(source, tag, status)

        def Mprobe(
            self, source: int, tag: int, status: _FakeStatus
        ) -> _FakeMsg:
            with self._fab.cond:
                while True:
                    msg = self._pop_match(source, tag, status)
                    if msg is not None:
                        return msg
                    self._fab.cond.wait(timeout=0.05)

    _COMM_NULL = object()
    world_fab = _GroupFabric(4)
    node0_fab = _GroupFabric(2)
    node1_fab = _GroupFabric(2)
    leaders_fab = _GroupFabric(2)

    fake_mpi = types.SimpleNamespace(
        BYTE=1,
        ANY_TAG=-1,
        ANY_SOURCE=-2,
        SUM=0,
        UNDEFINED=-32766,
        COMM_TYPE_SHARED=1,
        COMM_NULL=_COMM_NULL,
        Status=_FakeStatus,
    )
    monkeypatch.setattr(mpi_mod, "require_mpi", lambda: (fake_mpi, None))

    comms = [
        _FakeComm(world_fab, 0, node0_fab, 0, leaders_fab, 0),
        _FakeComm(world_fab, 1, node0_fab, 1, leaders_fab, None),
        _FakeComm(world_fab, 2, node1_fab, 0, leaders_fab, 1),
        _FakeComm(world_fab, 3, node1_fab, 1, leaders_fab, None),
    ]
    out_q: queue.Queue[Any] = queue.Queue()
    spec = {"dot": MethodCacheSpec(latest_slots={0: "arr"}, affinity_arg=0)}
    big_arr = np.ones(16384, dtype=np.float64)  # 128 KiB > 64 KiB cap

    def _run_rank(r: int) -> None:
        try:
            with MPIWorkerPoolSession(
                _make_array_sum_worker,
                comm=comms[r],
                method_cache_specs=spec,
            ) as pool:
                if pool is None:
                    return
                # 1. Exercise large-send backpressure (>64 KiB) + Mprobe/Mrecv.
                raw_res = list(
                    iter_ordered_pool(
                        pool,
                        "dot",
                        range(6),
                        args_fn=lambda i: (big_arr, i),
                    )
                )
                # 2. Exercise 2-level hierarchical Bcast + eviction on exit.
                with pool.scatter(big_arr, broadcast=True) as bh:
                    assert bh.kind == "mpi_bcast"
                    cached_res = list(
                        iter_ordered_pool(
                            pool,
                            "dot",
                            range(6),
                            args_fn=lambda i, h=bh: (h, i),
                            cache_keys_fn=lambda _i, k=bh.key: {0: k},
                        )
                    )
                out_q.put((raw_res, cached_res))
        except BaseException as exc:
            out_q.put(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    res = out_q.get_nowait()
    assert not isinstance(res, BaseException), res
    raw_res, cached_res = res
    expected = [float(big_arr.size) + i for i in range(6)]
    assert raw_res == expected
    assert cached_res == expected
    # Confirm 2-level hierarchical Bcast ran on leaders + each node.
    assert leaders_fab.bcast_count == 2
    assert node0_fab.bcast_count == 2
    assert node1_fab.bcast_count == 2
    assert world_fab.bcast_count == 0


class _SlowCloseSleepWorker:
    """Worker with configurable task latency and slow teardown for close()."""

    def __init__(self, slot: int, close_delay: float = 0.25) -> None:
        self.slot = slot
        self.close_delay = close_delay

    def sleep_echo(self, delay: float, val: int) -> tuple[int, int]:
        import time

        if delay > 0.0:
            time.sleep(delay)
        return self.slot, val

    def close(self) -> None:
        import time

        if self.close_delay > 0.0:
            time.sleep(self.close_delay)


def _make_slow_close_worker(slot: int) -> _SlowCloseSleepWorker:
    return _SlowCloseSleepWorker(slot, close_delay=0.25)


def _add_pos_kw(x: int, a: np.ndarray, *, b: np.ndarray) -> float:
    return float(x) + float(a.sum()) + float(b.sum())


def test_iter_ordered_pool_respects_idle_capacity() -> None:
    """iter_ordered_pool never oversubmits past pool.idle_capacity."""
    from arrayff.parallel.protocol import _SlotScheduler

    class _TrackedPool:
        def __init__(self, size: int, max_per_worker: int) -> None:
            self._size = size
            self._sched = _SlotScheduler(size, max_per_worker)
            self._pending: list[tuple[int, int, Any]] = []
            self.submit_waves: list[int] = []
            self.peak_inflight = 0
            self.peak_per_slot = 0

        @property
        def size(self) -> int:
            return self._size

        @property
        def inflight_count(self) -> int:
            return len(self._pending)

        @property
        def has_idle(self) -> bool:
            return self._sched.has_idle

        @property
        def idle_capacity(self) -> int:
            return self._sched.remaining_capacity

        @property
        def capabilities(self) -> ExecutorCapabilities:
            return ExecutorCapabilities(supports_stateful_pool=True)

        def submit(
            self,
            method: str,
            *args: Any,
            meta: Any = None,
            cache_keys: Any = None,
            **kwargs: Any,
        ) -> int:
            del method, cache_keys, kwargs
            slot = self._sched.pick_slot()
            self._sched.acquire(slot)
            self._pending.append((slot, args[0], meta))
            self.peak_inflight = max(self.peak_inflight, len(self._pending))
            self.peak_per_slot = max(
                self.peak_per_slot, max(self._sched.inflight)
            )
            return len(self._pending)

        def submit_many(
            self,
            method: str,
            args_iter: Any,
            *,
            metas: Any = None,
            cache_keys_iter: Any = None,
        ) -> list[int]:
            args_list = list(args_iter)
            meta_list = (
                list(metas) if metas is not None else [None] * len(args_list)
            )
            del cache_keys_iter
            self.submit_waves.append(len(args_list))
            return [
                self.submit(method, *a, meta=m)
                for a, m in zip(args_list, meta_list, strict=True)
            ]

        def wait_batch(
            self, *, max_returns: int = 16, timeout: float | None = None
        ) -> list[tuple[Any, Any, BaseException | None]]:
            del max_returns, timeout
            if not self._pending:
                return []
            # Return exactly 1 task to simulate skewed completion times.
            slot, val, meta = self._pending.pop(0)
            self._sched.release(slot)
            return [(val * 2, meta, None)]

        def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
            out = []
            while self._pending:
                out.extend(self.wait_batch())
            return out

        def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any:
            del method, kwargs
            return args[0] * 2

        def close(self) -> None:
            self._pending.clear()

        def __enter__(self) -> _TrackedPool:
            return self

        def __exit__(self, *exc: Any) -> None:
            self.close()

    # Case 1: max_inflight_per_worker=1 -> never oversubmits busy slots.
    p1 = _TrackedPool(size=4, max_per_worker=1)
    out1 = list(iter_ordered_pool(p1, "work", range(12)))
    assert out1 == [i * 2 for i in range(12)]
    assert p1.peak_inflight == 4
    assert p1.peak_per_slot == 1
    assert p1.submit_waves[0] == 4
    assert all(w == 1 for w in p1.submit_waves[1:])

    # Case 2: max_inflight_per_worker=2 -> wave 1 fills full 2*size pipeline.
    p2 = _TrackedPool(size=4, max_per_worker=2)
    out2 = list(iter_ordered_pool(p2, "work", range(12)))
    assert out2 == [i * 2 for i in range(12)]
    assert p2.submit_waves[0] == 8
    assert p2.peak_inflight == 8
    assert p2.peak_per_slot == 2


def test_local_worker_pool_idle_crash_wait_and_parallel_close() -> None:
    """Idle-slot crash does not break wait_batch, and close() is parallel."""
    import signal
    import time

    pool = LocalWorkerPool(
        _make_slow_close_worker,
        size=4,
        max_inflight_per_worker=1,
    )
    try:
        assert pool.idle_capacity == 4
        # Submit 1 slow task (slot 0); slots 1..3 remain idle.
        pool.submit("sleep_echo", 0.25, 42, meta="m42")
        assert pool.idle_capacity == 3
        if hasattr(signal, "SIGKILL"):
            idle_proc = pool._procs[1]
            assert idle_proc is not None and idle_proc.pid is not None
            old_pid = idle_proc.pid
            os.kill(old_pid, signal.SIGKILL)
            # wait_batch(timeout=None) must respawn slot 1 and still return m42
            # instead of returning [] prematurely on the idle-slot exit event.
            batch = pool.wait_batch(max_returns=4, timeout=5.0)
            assert len(batch) == 1
            val, meta, exc = batch[0]
            assert exc is None
            assert meta == "m42"
            assert val[1] == 42
            # Slot 1 was cleanly respawned with a fresh PID and works again.
            assert pool._procs[1] is not None
            assert pool._procs[1].pid != old_pid
        else:
            batch = pool.wait_batch(max_returns=4, timeout=5.0)
            assert len(batch) == 1 and batch[0][2] is None

        # Close all 4 workers (each sleeps 0.25s in close()) concurrently.
        t0 = time.monotonic()
        pool.close()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.85, f"close() ran serially: {elapsed:.3f}s"
    finally:
        pool.close()


def test_dask_worker_pool_actors_scatter_and_inner_future_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DaskWorkerPool(use_actors=True) handles scatter + _future callbacks."""
    _isolate_mock_worker_state(monkeypatch)
    import concurrent.futures as cf

    from arrayff.parallel.backends import dask as dask_mod
    from arrayff.parallel.backends.dask import _DaskActorWorker

    monkeypatch.setattr(
        dask_mod, "require_dask", lambda: types.SimpleNamespace()
    )

    class _InnerActorFuture:
        """Mimics distributed.ActorFuture exposing only ._future callbacks."""

        def __init__(self, cf_fut: cf.Future[Any]) -> None:
            self._future = cf_fut

        def done(self) -> bool:
            return self._future.done()

        def result(self, timeout: float | None = None) -> Any:
            return self._future.result(timeout=timeout)

    class _MockActorProxy:
        def __init__(self, obj: _DaskActorWorker) -> None:
            self._obj = obj

        def put_broadcast(self, key: str, value: Any) -> _InnerActorFuture:
            f: cf.Future[Any] = cf.Future()
            f.set_result(self._obj.put_broadcast(key, value))
            return _InnerActorFuture(f)

        def evict_broadcast(self, key: str) -> _InnerActorFuture:
            f: cf.Future[Any] = cf.Future()
            f.set_result(self._obj.evict_broadcast(key))
            return _InnerActorFuture(f)

        def invoke(self, *args: Any) -> _InnerActorFuture:
            # Verify round-trip pickling succeeds (would fail on raw Futures).
            raw = pickle.dumps(args, protocol=pickle.HIGHEST_PROTOCOL)
            unpacked = pickle.loads(raw)
            f: cf.Future[Any] = cf.Future()
            try:
                f.set_result(self._obj.invoke(*unpacked))
            except Exception as exc:
                f.set_exception(exc)
            return _InnerActorFuture(f)

        def close(self) -> _InnerActorFuture:
            f: cf.Future[Any] = cf.Future()
            f.set_result(self._obj.close())
            return _InnerActorFuture(f)

    class _ExternalDaskFuture:
        """Unpicklable mock external distributed.Future."""

        def __init__(self, key: str, val: Any) -> None:
            self.key = key
            self._val = val

        def result(self) -> Any:
            return self._val

        def __reduce__(self) -> tuple[Any, ...]:
            raise TypeError("Raw distributed.Future cannot be sent to Actor")

    class _MockActorClient:
        def __init__(self) -> None:
            self.workers = {
                "tcp://127.0.0.1:4001": {},
                "tcp://127.0.0.1:4002": {},
            }

        def scheduler_info(self) -> dict[str, Any]:
            return {"workers": self.workers}

        def scatter(
            self, values: list[Any], *, broadcast: bool = True
        ) -> list[Any]:
            del broadcast
            return [
                _ExternalDaskFuture(f"k{i}", v) for i, v in enumerate(values)
            ]

        def submit(
            self,
            fn: Any,
            *args: Any,
            actors: bool = False,
            **kwargs: Any,
        ) -> Any:
            del kwargs
            assert actors is True
            resolved = [
                a.result() if isinstance(a, _ExternalDaskFuture) else a
                for a in args
            ]
            actor_obj = fn(*resolved)
            f: cf.Future[Any] = cf.Future()
            f.set_result(_MockActorProxy(actor_obj))
            return _InnerActorFuture(f)

        def gather(self, futs: list[Any]) -> list[Any]:
            return [f.result() for f in futs]

    class _ArrayActorWorker(WorkerCacheMixin):
        def __init__(self, slot: int) -> None:
            super().__init__()
            self.slot = slot

        def dot(self, arr: np.ndarray, scale: int) -> float:
            return float(arr.sum()) * scale

    client = _MockActorClient()
    spec = {"dot": MethodCacheSpec(latest_slots={0: "arr"}, affinity_arg=0)}
    big = np.arange(100, dtype=np.float64)

    with DaskWorkerPool(
        _ArrayActorWorker,
        size=2,
        client=client,
        use_actors=True,
        method_cache_specs=spec,
    ) as pool:
        assert pool.idle_capacity == 2
        # 1. Pool scatter stages into actors with tiny key-only pickle.
        with pool.scatter(big, broadcast=True) as bh:
            assert bh.kind == "dask_actor"
            assert len(pickle.dumps(bh)) < 256
            res = list(
                iter_ordered_pool(
                    pool,
                    "dot",
                    range(1, 5),
                    args_fn=lambda i, h=bh: (h, i),
                    cache_keys_fn=lambda _i, k=bh.key: {0: k},
                )
            )
            assert res == [float(big.sum()) * i for i in range(1, 5)]
            # Inner ._future callback path must be active (no polling sleep).
            assert pool._has_callbacks is True
            assert not pool._no_callback_futs

            # Respawned actor automatically inherits live broadcasts.
            pool._recover_slot(0, pool._generations[0])
            assert pool.run_one("dot", bh, 3) == float(big.sum()) * 3

        # Released handle evicted from actors and pool map.
        assert not pool._actor_broadcasts
        for proxy in pool._actors:
            assert not proxy._obj._broadcasts

        # 2. External BroadcastHandle(kind="dask") is materialized safely.
        ext_bh = BroadcastHandle.from_dask_future(
            _ExternalDaskFuture("ext", big)
        )
        assert pool.run_one("dot", ext_bh, 2) == float(big.sum()) * 2


def test_executor_map_distributed_chunked_flattens_broadcast_handles() -> None:
    """Chunked executor_map unwraps BroadcastHandles at top-level on dist."""
    from arrayff.parallel.protocol import ParallelExecutor

    class _Ref:
        def __init__(self, val: Any) -> None:
            self.val = val

    class _FakeDistExecutor(ParallelExecutor):
        def __init__(self) -> None:
            self.submit_calls = 0
            self.released = 0

        @property
        def nworkers(self) -> int:
            return 2

        @property
        def capabilities(self) -> ExecutorCapabilities:
            return ExecutorCapabilities(
                is_distributed=True,
                supports_dynamic_scatter=True,
            )

        def scatter(
            self, value: Any, *, broadcast: bool = True
        ) -> BroadcastHandle[Any]:
            del broadcast
            ref = _Ref(value)
            return BroadcastHandle(
                kind="ray",
                key=f"fake:{id(ref)}",
                payload=ref,
                cleanup=self._on_release,
                _owner=True,
            )

        def _on_release(self) -> None:
            self.released += 1

        def submit(
            self, fn: Any, /, *args: Any, **kwargs: Any
        ) -> Any:
            self.submit_calls += 1
            # Assert no BroadcastHandle is hidden inside nested containers.
            for a in args:
                if isinstance(a, tuple):
                    assert not any(isinstance(x, BroadcastHandle) for x in a)
                if isinstance(a, dict):
                    assert not any(
                        isinstance(v, BroadcastHandle) for v in a.values()
                    )
            u_args = [
                a.raw_ref.val if isinstance(a, BroadcastHandle) else a
                for a in args
            ]
            u_kw = {
                k: (v.raw_ref.val if isinstance(v, BroadcastHandle) else v)
                for k, v in kwargs.items()
            }
            return fn(*u_args, **u_kw)

        def get(self, future: Any) -> Any:
            return future

        def cancel(self, future: Any) -> bool:
            del future
            return False

        def wait(
            self, futures: Any, **kwargs: Any
        ) -> tuple[list[Any], list[Any]]:
            del kwargs
            return list(futures), []

        def shutdown(self, wait: bool = True) -> None:
            del wait

    ex = _FakeDistExecutor()
    a1 = np.array([1.0, 2.0, 3.0])
    a2 = np.array([10.0, 20.0])
    res = executor_map(
        ex,
        _add_pos_kw,
        range(10),
        shared_args=(a1,),
        shared_kwargs={"b": a2},
        chunksize=3,
    )
    assert res == [float(i) + 36.0 for i in range(10)]
    assert ex.submit_calls == 4  # ceil(10 / 3) chunks
    assert ex.released == 2  # both scattered handles released


class _RotatingCacheWorker(WorkerCacheMixin):
    """Worker exercising latest & LRU caches with controlled exceptions."""

    def __init__(self, slot: int) -> None:
        super().__init__()
        self.slot = slot

    def use_latest(self, payload: np.ndarray, fail: bool = False) -> float:
        if fail:
            raise ValueError("intentional task failure after cache resolve")
        return float(payload.sum())

    def use_lru(self, payload: np.ndarray, fail: bool = False) -> float:
        if fail:
            raise ValueError("intentional lru task failure")
        return float(payload.sum())


def _make_rotating_cache_worker(slot: int) -> _RotatingCacheWorker:
    return _RotatingCacheWorker(slot)


def test_worker_pool_cache_mirror_survives_exception_and_pipelined_rotation():
    """Cache mirrors never emit stale CACHE_SENTINEL on errors or pipelines."""
    from arrayff.parallel.protocol import _DriverSlotMirror

    specs = {
        "use_latest": MethodCacheSpec(latest_slots={0: "lat"}, affinity_arg=0),
        "use_lru": MethodCacheSpec(
            lru_slots={0: ("lru", 2)}, affinity_arg=0
        ),
    }
    a0 = np.array([1.0, 2.0])
    a1 = np.array([10.0, 20.0])
    a2 = np.array([100.0, 200.0])

    # 1. SerialWorkerPool + LocalWorkerPool(max_inflight_per_worker=2)
    pools: list[Any] = [
        SerialWorkerPool(
            _make_rotating_cache_worker, method_cache_specs=specs
        ),
        LocalWorkerPool(
            _make_rotating_cache_worker,
            size=1,
            max_inflight_per_worker=2,
            method_cache_specs=specs,
        ),
    ]
    for pool in pools:
        with pool:
            # --- Case A: worker exception after cache mutation (latest) ---
            assert pool.run_one("use_latest", a0, cache_keys={0: "k0"}) == 3.0
            with pytest.raises(ValueError, match="intentional"):
                pool.run_one("use_latest", a1, True, cache_keys={0: "k1"})
            # Must NOT send stale CACHE_SENTINEL for k0 (worker holds k1!).
            assert pool.run_one("use_latest", a0, cache_keys={0: "k0"}) == 3.0

            # --- Case B: worker exception after LRU eviction ---
            assert pool.run_one("use_lru", a0, cache_keys={0: "k0"}) == 3.0
            assert pool.run_one("use_lru", a1, cache_keys={0: "k1"}) == 30.0
            with pytest.raises(ValueError, match="intentional"):
                pool.run_one("use_lru", a2, True, cache_keys={0: "k2"})
            # k0 was evicted on worker before the error; must re-send full a0.
            assert pool.run_one("use_lru", a0, cache_keys={0: "k0"}) == 3.0

            # --- Case C: pipelined key rotation (k0 cached -> k1 then k0) ---
            assert pool.run_one("use_latest", a0, cache_keys={0: "k0"}) == 3.0
            pool.submit("use_latest", a1, meta="m1", cache_keys={0: "k1"})
            pool.submit("use_latest", a0, meta="m0", cache_keys={0: "k0"})
            res_lat = {m: (v, e) for v, m, e in pool.drain()}
            assert res_lat["m1"] == (30.0, None)
            assert res_lat["m0"] == (3.0, None)

            # --- Case D: pipelined LRU eviction (k0,k1 -> k2 then k0) ---
            assert pool.run_one("use_lru", a0, cache_keys={0: "k0"}) == 3.0
            assert pool.run_one("use_lru", a1, cache_keys={0: "k1"}) == 30.0
            pool.submit("use_lru", a2, meta="l2", cache_keys={0: "k2"})
            pool.submit("use_lru", a0, meta="l0", cache_keys={0: "k0"})
            res_lru = {m: (v, e) for v, m, e in pool.drain()}
            assert res_lru["l2"] == (300.0, None)
            assert res_lru["l0"] == (3.0, None)

    # 2. Steady-state pipelined hits still use CACHE_SENTINEL, while
    #    out-of-order commits invalidate conservatively.
    mirror = _DriverSlotMirror()
    spec_lat = specs["use_latest"]
    c0, _, _, u0 = mirror.prepare_call((a0,), {}, spec_lat, {0: "k0"})
    assert c0[0] is a0
    mirror.begin_updates(u0)
    mirror.commit_updates(u0)

    # Two concurrent hits on k0 both emit CACHE_SENTINEL.
    h1, _, _, uh1 = mirror.prepare_call((a0,), {}, spec_lat, {0: "k0"})
    assert h1[0] is CACHE_SENTINEL and not uh1
    h2, _, _, uh2 = mirror.prepare_call((a0,), {}, spec_lat, {0: "k0"})
    assert h2[0] is CACHE_SENTINEL and not uh2

    # Two concurrent writes (k1, k2) completing out of order invalidate mirror.
    _, _, _, u1 = mirror.prepare_call((a1,), {}, spec_lat, {0: "k1"})
    mirror.begin_updates(u1)
    _, _, _, u2 = mirror.prepare_call((a2,), {}, spec_lat, {0: "k2"})
    mirror.begin_updates(u2)
    mirror.commit_updates(u2)  # newer write finishes first
    mirror.commit_updates(u1)  # older write finishes second -> invalidate
    assert "lat" not in mirror.latest
    assert not mirror._pending_writes

    # 3. Failed LRU read-hit rotates worker LRU order -> mirror must invalidate
    #    so subsequent eviction never diverges and causes worker KeyError.
    with SerialWorkerPool(
        _make_rotating_cache_worker, method_cache_specs=specs
    ) as sp:
        assert sp.run_one("use_lru", a0, cache_keys={0: "k0"}) == 3.0
        assert sp.run_one("use_lru", a1, cache_keys={0: "k1"}) == 30.0
        with pytest.raises(ValueError, match="intentional"):
            sp.run_one("use_lru", a0, True, cache_keys={0: "k0"})
        assert sp.run_one("use_lru", a2, cache_keys={0: "k2"}) == 300.0
        # k1 was evicted by worker (because failed read hit rotated k0 to MRU).
        assert sp.run_one("use_lru", a1, cache_keys={0: "k1"}) == 30.0

    # 4. Out-of-order LRU read hit + write must also invalidate conservatively.
    m_lru = _DriverSlotMirror()
    spec_lru = specs["use_lru"]
    for arr_v, k in ((a0, "k0"), (a1, "k1")):
        _, _, _, u = m_lru.prepare_call((arr_v,), {}, spec_lru, {0: k})
        m_lru.begin_updates(u)
        m_lru.commit_updates(u)
    ca, _, _, ua = m_lru.prepare_call((a0,), {}, spec_lru, {0: "k0"})
    assert ca[0] is CACHE_SENTINEL
    m_lru.begin_updates(ua)
    _, _, _, ub = m_lru.prepare_call((a2,), {}, spec_lru, {0: "k2"})
    m_lru.begin_updates(ub)
    # Write B commits before earlier read-hit A -> mirror LRU invalidated.
    m_lru.commit_updates(ub)
    assert "lru" not in m_lru.lru
    m_lru.commit_updates(ua)
    assert "lru" not in m_lru.lru


def test_local_pool_submit_preserves_pending_on_broken_pipe():
    """If a worker dies before a pipelined submit sends, previously pending
    tasks on that slot must be surfaced via _buffered (not dropped).
    """
    import os
    import signal

    with LocalWorkerPool(
        _make_stateful_worker, size=1, max_inflight_per_worker=2
    ) as pool:
        pool.submit("echo", 1, meta="t0")
        proc = pool._procs[0]
        assert proc is not None and proc.pid is not None
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=5.0)
        pool.submit("echo", 2, meta="t1")
        out = {m: (v, e) for v, m, e in pool.drain()}
        assert set(out) == {"t0", "t1"}
        assert out["t1"] == (6, None)


class _LargeEchoWorker:
    def __init__(self, slot: int) -> None:
        self.slot = slot

    def echo_array(self, arr: np.ndarray, idx: int) -> tuple[int, np.ndarray]:
        return idx, arr + float(idx)


def _make_large_echo_worker(slot: int) -> _LargeEchoWorker:
    return _LargeEchoWorker(slot)


def test_local_pool_large_payload_pipelined_no_deadlock() -> None:
    """Large duplex payloads with max_inflight_per_worker >= 2 must not
    deadlock during submit/wait_batch or abrupt close().
    """
    import time

    payload = np.arange(32768, dtype=np.float64)  # 256 KiB per message
    with LocalWorkerPool(
        _make_large_echo_worker, size=2, max_inflight_per_worker=4
    ) as pool:
        for i in range(12):
            pool.submit("echo_array", payload, i, meta=i)
        results: dict[int, float] = {}
        deadline = time.monotonic() + 15.0
        while pool.inflight_count > 0:
            rem = deadline - time.monotonic()
            assert rem > 0.0, "LocalWorkerPool deadlocked on large payloads"
            batch = pool.wait_batch(max_returns=4, timeout=rem)
            for val, meta, exc in batch:
                assert exc is None
                idx, out_arr = val
                assert idx == meta
                assert out_arr.shape == payload.shape
                results[meta] = float(out_arr[0])
        assert results == {i: float(i) for i in range(12)}

    # Abrupt close() while large payloads are queued must not block.
    pool2 = LocalWorkerPool(
        _make_large_echo_worker, size=1, max_inflight_per_worker=4
    )
    for i in range(6):
        pool2.submit("echo_array", payload, i, meta=i)
    t0 = time.monotonic()
    pool2.close()
    assert time.monotonic() - t0 < 5.0


def test_shared_array_zerocopy_survives_cache_eviction_and_clear() -> None:
    """Active copy=False views must never SIGSEGV after cache clear or LRU
    eviction (tested in an isolated subprocess).
    """
    import subprocess
    import sys

    code = """
import numpy as np
from arrayff.parallel.shm import (
    SharedArrayBundle,
    clear_shared_array_cache,
    resolve_shared_arrays,
)

arr0 = np.arange(4096, dtype=np.float64)
with SharedArrayBundle({"x": arr0}) as b0:
    views, _ = resolve_shared_arrays(b0.ref, cache=True, copy=False)
    v0 = views["x"]
    clear_shared_array_cache()
    assert float(v0.sum()) == float(arr0.sum())

    # Trigger >16 LRU evictions while holding v1 alive.
    views1, _ = resolve_shared_arrays(
        b0.ref, cache=True, max_cache=4, copy=False
    )
    v1 = views1["x"]
    bundles = [
        SharedArrayBundle({"x": np.full(1024, float(i))}) for i in range(12)
    ]
    try:
        for b in bundles:
            resolve_shared_arrays(b.ref, cache=True, max_cache=4, copy=False)
        assert float(v1.sum()) == float(arr0.sum())
    finally:
        clear_shared_array_cache()
        for b in bundles:
            b.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    assert proc.returncode == 0, (
        f"subprocess exited with rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_shm_structured_dtype_fork_guard_and_ray_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured dtypes fall back cleanly from SHM, owner-PID guards prevent
    cross-PID unlink, and released Ray handles raise RuntimeError.
    """
    import os

    from arrayff.parallel.protocol import _unlink_if_owner

    dt = np.dtype([("id", np.int32), ("val", np.float64)])
    s_arr = np.array([(1, 2.5), (2, 3.5)], dtype=dt)
    with pytest.raises(TypeError, match="structured dtype"):
        SharedArrayBundle({"s": s_arr})

    with LocalWorkerPool(_make_stateful_worker, size=1) as pool:
        bh = pool.scatter(s_arr)
        try:
            assert bh.kind == "file"
            np.testing.assert_array_equal(bh.resolve(), s_arr)
        finally:
            bh.release()

    # Cross-PID guard on SharedArrayBundle.close() and file handle cleanup.
    with SharedArrayBundle({"a": np.arange(8, dtype=np.float64)}) as bundle:
        shm_name = bundle.ref.shm_name
        bundle._owner_pid = os.getpid() + 999_999
        bundle.close()
        # Segment must still exist because close() ran under a non-owner PID.
        arrs, _ = resolve_shared_arrays(bundle.ref, cache=False, copy=True)
        np.testing.assert_array_equal(arrs["a"], np.arange(8, dtype=np.float64))
        # Clean up properly as owner.
        from multiprocessing.shared_memory import SharedMemory

        seg = SharedMemory(name=shm_name, create=False)
        seg.close()
        seg.unlink()

    fh = BroadcastHandle.from_file({"k": 1})
    try:
        path = fh._payload
        assert isinstance(path, str) and os.path.exists(path)
        _unlink_if_owner(path, os.getpid() + 999_999)
        assert os.path.exists(path)
    finally:
        fh.release()

    ray_bh = BroadcastHandle.from_ray_ref(object())
    ray_bh.release()
    with pytest.raises(RuntimeError, match="already been released"):
        ray_bh.resolve()


def test_shm_mutable_cache_isolation() -> None:
    from arrayff.parallel import SharedArrayBundle, resolve_shared_arrays

    arr = np.array([1.0, 2.0, 3.0], dtype=float)
    with SharedArrayBundle({"x": arr}) as bundle:
        a1, _ = resolve_shared_arrays(bundle.ref, cache=True, readonly=False)
        a1["x"][:] = -99.0
        a2, _ = resolve_shared_arrays(bundle.ref, cache=True, readonly=False)
        np.testing.assert_allclose(a2["x"], [1.0, 2.0, 3.0])


def test_dask_mpi_session_pins_only_non_driver_ranks(monkeypatch) -> None:
    from arrayff.parallel.backends import dask as dask_mod

    calls: list[tuple[str, Any]] = []

    class _FakeClient:
        def wait_for_workers(self, n: int, timeout: float = 10.0) -> None:
            del n, timeout

    class _FakeComm:
        def __init__(self, rank: int, size: int = 4) -> None:
            self._rank = rank
            self._size = size

        def Get_size(self) -> int:
            return self._size

        def Get_rank(self) -> int:
            return self._rank

    def _run_for_rank(rank: int) -> list[tuple[str, Any]]:
        calls.clear()
        monkeypatch.setattr(dask_mod, "_DASK_MPI_CLIENT", None)
        fake_mpi = types.SimpleNamespace(COMM_WORLD=_FakeComm(rank))
        fake_dm = types.SimpleNamespace(initialize=lambda **_kw: None)
        fake_dist = types.SimpleNamespace(Client=_FakeClient)
        monkeypatch.setattr(
            dask_mod, "require_dask_mpi", lambda: (fake_dm, fake_dist, fake_mpi)
        )
        monkeypatch.setattr(
            dask_mod,
            "limit_threads",
            lambda n, overwrite=True: calls.append(("limit", (n, overwrite))),
        )
        monkeypatch.setattr(
            dask_mod,
            "mark_worker_process",
            lambda flag: calls.append(("mark", flag)),
        )
        monkeypatch.setattr(dask_mod, "isolate_ase_mpi", lambda: None)
        sess = dask_mod.DaskMPISession(worker_threads=2)
        sess.start()
        return list(calls)

    # Rank 1 (driver) must NOT be throttled or marked as worker.
    assert _run_for_rank(1) == []
    # Rank 2 (worker) and Rank 0 (scheduler) MUST be pinned and marked.
    assert _run_for_rank(2) == [("mark", True), ("limit", (2, True))]
    assert _run_for_rank(0) == [("mark", True), ("limit", (2, True))]


def test_parallel_prefer_mpi_worker_cache_validation_and_tpctl_sync(
    monkeypatch,
) -> None:
    from arrayff.parallel import dispatch as disp_mod
    from arrayff.parallel import threads as thr_mod
    from arrayff.parallel.backends.local import _resolve_worker_args_and_cache
    from arrayff.parallel.protocol import MethodCacheSpec

    # 1. parallel_map forwards prefer_mpi_in_auto to resolve_engine.
    captured: dict[str, Any] = {}

    def _fake_resolve(backend: str, workers: int, **kw: Any) -> str:
        del backend, workers
        captured.update(kw)
        return "serial"

    monkeypatch.setattr(disp_mod, "resolve_engine", _fake_resolve)
    out = disp_mod.parallel_map(
        lambda x: x + 1,
        [1, 2, 3],
        backend="auto",
        workers=2,
        prefer_mpi_in_auto=True,
    )
    assert out == [2, 3, 4]
    assert captured.get("prefer_mpi_in_auto") is True

    # 2. Worker without WorkerCacheMixin fails fast when cache_specs configured.
    class _PlainWorker:
        def compute(self, x: Any) -> Any:
            return x

    spec = MethodCacheSpec(latest_slots={0: "slot0"})
    with pytest.raises(TypeError, match="WorkerCacheMixin"):
        _resolve_worker_args_and_cache(
            _PlainWorker(),
            "compute",
            ("val",),
            {},
            {"compute": spec},
            {0: "k0"},
        )

    # 3. _APPLIED_TPCTL_BUDGET stays synchronized across thread_limit_context.
    thr_mod.limit_threads(1)
    assert thr_mod._APPLIED_TPCTL_BUDGET == 1
    with thr_mod.thread_limit_context(4):
        assert thr_mod._APPLIED_TPCTL_BUDGET == 4
        thr_mod.limit_threads(1)
        assert thr_mod._APPLIED_TPCTL_BUDGET == 1
    assert thr_mod._APPLIED_TPCTL_BUDGET is None


def test_joblib_single_item_map_does_not_mark_driver_as_worker() -> None:
    assert not in_worker_process()
    with JoblibExecutor(nworkers=2, worker_threads=1) as ex:
        assert ex.map(_square, [7]) == [49]
        assert not in_worker_process()
    with JoblibExecutor(nworkers=1, worker_threads=1) as ex:
        assert ex.map(_square, [3, 4], shared_state=None) == [9, 16]
        assert not in_worker_process()
