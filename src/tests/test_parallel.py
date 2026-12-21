"""Tests for ``arrayff.parallel`` unified parallel execution layer."""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

from arrayff.core.exceptions import MissingBackendError
from arrayff.parallel import (
    CACHE_SENTINEL,
    DEFAULT_THREAD_ENV,
    JoblibExecutor,
    MethodCacheSpec,
    ProcessExecutor,
    ReorderBuffer,
    SerialExecutor,
    SharedArrayBundle,
    ThreadExecutor,
    WorkerCacheMixin,
    apply_thread_budget,
    clear_shared_array_cache,
    compute_worker_slots,
    executor_map,
    get_executor,
    get_thread_budget,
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


def _read_shm(ref):
    arrays, meta = resolve_shared_arrays(ref, cache=False)
    return float(arrays["pos"].sum()) + float(meta["shift"])


def test_thread_budget_and_context():
    old = {k: os.environ.get(k) for k in DEFAULT_THREAD_ENV}
    try:
        assert limit_threads(2) == 2
        assert get_thread_budget() == 2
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
            prefer_ray_in_auto=True,
            is_ray_available=lambda: True,
        )
        == "ray"
    )
    with pytest.raises(MissingBackendError):
        resolve_engine("ray", 2, is_ray_available=lambda: False)
    with pytest.raises(ValueError):
        resolve_engine("unknown_backend", 2)

    assert compute_worker_slots(8) == 7
    assert compute_worker_slots(2) == 2
    assert compute_worker_slots(8, requested_workers=3) == 3
    assert compute_worker_slots(8, total_gpus=2.0, gpus_per_worker=0.5) == 4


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
        done, pending = ex.wait_batch([f1, f2])
        assert done == [f1]
        assert pending == [f2]
        assert ex.get(f1) == 10
        assert called == [1]


def test_thread_and_process_executors_and_parallel_map():
    data = list(range(12))
    expected = [x * x for x in data]

    assert parallel_map(_square, data, backend="serial", workers=1) == expected
    assert parallel_map(_square, data, backend="thread", workers=3) == expected
    assert (
        parallel_map(_square, data, backend="multiprocessing", workers=2)
        == expected
    )
    assert (
        parallel_map(_square, data, backend="joblib", workers=2) == expected
    )

    state = {"offset": 100}
    expected_shared = [x + 100 for x in data]
    for backend in ("serial", "thread", "multiprocessing", "joblib"):
        out = parallel_map(
            _add_shared,
            data,
            backend=backend,
            workers=2,
            shared_state=state,
        )
        assert out == expected_shared

    with get_executor("thread", nworkers=2) as ex:
        assert isinstance(ex, ThreadExecutor)
        assert executor_map(ex, _square, data) == expected

    with get_executor("multiprocessing", nworkers=2) as ex:
        assert isinstance(ex, ProcessExecutor)
        futs = [ex.submit(_square, x) for x in range(4)]
        done, pending = ex.wait(futs, return_when="ALL_COMPLETED")
        assert len(done) == 4 and pending == []
        assert [ex.get(f) for f in done] == [0, 1, 4, 9]

    with get_executor("joblib", nworkers=2) as ex:
        assert isinstance(ex, JoblibExecutor)
        assert ex.map(_square, data) == expected


def test_reorder_buffer_and_iter_ordered_joblib():
    buf: ReorderBuffer[str] = ReorderBuffer()
    buf.push(2, "c")
    assert buf.drain_ready() == []
    buf.push(0, "a")
    assert buf.drain_ready() == ["a"]
    buf.push(1, "b")
    assert buf.drain_ready() == ["b", "c"]
    assert len(buf) == 0

    out = list(iter_ordered_joblib(_square, range(10), workers=2))
    assert out == [x * x for x in range(10)]


def test_shared_array_bundle_across_processes():
    pos = np.arange(30, dtype=np.float64).reshape(10, 3)
    empty = np.empty((0, 2), dtype=np.int32)
    with SharedArrayBundle(
        {"pos": pos, "empty": empty}, meta={"shift": 5.0}
    ) as bundle:
        arrays, meta = resolve_shared_arrays(bundle.ref, cache=True)
        np.testing.assert_array_equal(arrays["pos"], pos)
        assert arrays["empty"].shape == (0, 2)
        assert not arrays["pos"].flags.writeable
        assert meta["shift"] == 5.0
        clear_shared_array_cache()

        res = parallel_map(
            _read_shm,
            [bundle.ref, bundle.ref],
            backend="multiprocessing",
            workers=2,
        )
        assert res == [float(pos.sum()) + 5.0] * 2


def test_worker_cache_mixin_and_sentinel_pickle():
    assert pickle.loads(pickle.dumps(CACHE_SENTINEL)) is CACHE_SENTINEL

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
