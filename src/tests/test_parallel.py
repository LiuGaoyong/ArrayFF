"""Tests for ``arrayff.parallel`` unified parallel execution layer."""

from __future__ import annotations

import os
import pickle
import sys
import types

import numpy as np
import pytest

from arrayff.core.exceptions import MissingBackendError
from arrayff.parallel import (
    CACHE_SENTINEL,
    DEFAULT_THREAD_ENV,
    JoblibExecutor,
    MethodCacheSpec,
    ProcessExecutor,
    RayActorPool,
    ReorderBuffer,
    SerialExecutor,
    SharedArrayBundle,
    StatelessRayPool,
    ThreadExecutor,
    WorkerCacheMixin,
    apply_thread_budget,
    clear_shared_array_cache,
    compute_worker_slots,
    executor_map,
    get_executor,
    get_thread_budget,
    get_worker_state,
    iter_ordered_joblib,
    limit_threads,
    parallel_map,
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
