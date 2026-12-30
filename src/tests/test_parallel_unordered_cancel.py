"""Tests for MICKDTree extensions, iter_unordered, cancel, timeout, auto-MPI."""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from arrayff.neighbors._mic import MICKDTree, mic_pairs_within
from arrayff.parallel import (
    LocalWorkerPool,
    SerialExecutor,
    SerialWorkerPool,
    iter_ordered_pool,
    iter_unordered,
    iter_unordered_pool,
    mpi_world_size_hint,
    resolve_engine,
)


class _SleepWorker:
    def __init__(self, slot: int) -> None:
        self.slot = slot

    def square(self, x: int) -> int:
        return x * x

    def slow(self, delay: float) -> float:
        time.sleep(delay)
        return delay


def _make_sleep_worker(slot: int) -> _SleepWorker:
    return _SleepWorker(slot)


def test_mickdtree_properties_query_nearest_and_has_any_within():
    rng = np.random.default_rng(42)
    cell = np.array(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 15.0]], dtype=float
    )
    pbc = np.array([True, True, False])
    pts = rng.random((25, 3)) @ cell
    tree = MICKDTree(pts, cell=cell, pbc=pbc, cutoff=4.0)

    assert tree.kdtree is not None
    assert tree.work_cell is not None
    assert not tree.image_owners.flags.writeable
    assert not tree.work_cell.flags.writeable

    # Compare query_nearest(k=3) against brute-force mic_pairs_within
    queries = rng.random((8, 3)) @ cell
    dists, idx = tree.query_nearest(queries, k=3, distance_upper_bound=3.5)
    assert dists.shape == (8, 3)
    assert idx.shape == (8, 3)

    ii, jj, dd = mic_pairs_within(queries, pts, cell, pbc, 3.5)
    for row in range(len(queries)):
        mask = ii == row
        ref_pairs = sorted(
            zip(dd[mask].tolist(), jj[mask].tolist(), strict=True)
        )[:3]
        got_valid = [
            (float(dists[row, c]), int(idx[row, c]))
            for c in range(3)
            if idx[row, c] >= 0
        ]
        assert len(got_valid) == len(ref_pairs)
        for (gd, _), (rd, _) in zip(got_valid, ref_pairs, strict=True):
            assert gd == pytest.approx(rd, abs=1e-10)

    # has_any_within exact check + exclude_indices
    assert tree.has_any_within(pts[0], 0.1) is True
    assert tree.has_any_within(pts[0], 0.01, exclude_indices={0}) is False
    # Periodic boundary shift still detected as clash
    shifted = pts[0] + cell[0]
    assert tree.has_any_within(shifted, 0.1) is True
    assert tree.has_any_within(shifted, 0.01, exclude_indices=[0]) is False
    # Far above slab (non-periodic z) -> no clash
    far_pt = np.array([[0.0, 0.0, 25.0]])
    assert tree.has_any_within(far_pt, 3.0) is False


def test_iter_unordered_and_pool_cancel_and_timeout():
    with SerialExecutor() as ex:
        got = list(iter_unordered(ex, lambda x: x + 1, range(6)))
    assert sorted(got) == [(i, i + 1) for i in range(6)]

    # SerialWorkerPool cancel_pending
    with SerialWorkerPool(_make_sleep_worker) as sp:
        for i in range(5):
            sp.submit("square", i, meta=i)
        assert sp.cancel_pending() == 5
        assert sp.inflight_count == 0

    # LocalWorkerPool iter_unordered_pool, cancel_on_exit, and per-task timeout
    with LocalWorkerPool(_make_sleep_worker, size=2) as pool:
        res = list(iter_unordered_pool(pool, "square", range(8)))
        assert sorted(res) == [(i, i * i) for i in range(8)]

        # Early exit with cancel_on_exit leaves pool clean
        gen = iter_ordered_pool(
            pool, "square", range(10), cancel_on_exit=True
        )
        assert next(gen) == 0
        gen.close()
        assert pool.run_one("square", 7) == 49

        # Per-task timeout self-heals the slot
        pool.submit("slow", 2.0, meta="timed", timeout=0.15)
        batch = pool.wait_batch(max_returns=4, timeout=3.0)
        assert len(batch) == 1
        val, meta, exc = batch[0]
        assert val is None and meta == "timed"
        assert isinstance(exc, TimeoutError)
        # Pool still healthy after slot respawn
        assert pool.run_one("square", 9) == 81


def test_mpi_world_size_hint_and_auto_resolution(monkeypatch):
    # Ensure no MPI env vars are set during local test
    for var in (
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_SIZE",
        "MV2_COMM_WORLD_SIZE",
        "MPI_LOCALNRANKS",
        "SLURM_STEP_NUM_TASKS",
        "SLURM_NTASKS",
    ):
        monkeypatch.delenv(var, raising=False)

    was_imported = "mpi4py.MPI" in sys.modules
    hint = mpi_world_size_hint()
    assert hint in (0, 1)
    if not was_imported:
        # Must NOT have imported mpi4py.MPI (no MPI_Init side effect)
        assert "mpi4py.MPI" not in sys.modules

    # Auto mode with prefer_mpi_in_auto=True
    assert (
        resolve_engine(
            "auto",
            0,
            prefer_mpi_in_auto=True,
            is_mpi_available=lambda: True,
            mpi_world_size_fn=lambda: 4,
        )
        == "mpi"
    )
    assert (
        resolve_engine(
            "auto",
            0,
            prefer_mpi_in_auto=True,
            is_mpi_available=lambda: True,
            mpi_world_size_fn=lambda: 1,
        )
        == "multiprocessing"
    )
    assert (
        resolve_engine(
            "auto",
            0,
            prefer_mpi_in_auto=True,
            is_mpi_available=lambda: False,
        )
        == "multiprocessing"
    )
    assert (
        resolve_engine(
            "auto",
            1,
            prefer_mpi_in_auto=True,
            is_mpi_available=lambda: True,
            mpi_world_size_fn=lambda: 4,
        )
        == "serial"
    )


class _SlowCancelWorker:
    def __init__(self, slot: int) -> None:
        self.slot = slot

    def slow(self, delay: float, value: int) -> int:
        time.sleep(delay)
        return value * 2


def _make_slow_cancel_worker(slot: int) -> _SlowCancelWorker:
    return _SlowCancelWorker(slot)


def test_local_pool_cancel_pending_drain_and_streaming_progress() -> None:
    from arrayff.parallel import iter_ordered_pool, iter_unordered_pool

    with LocalWorkerPool(_make_slow_cancel_worker, size=2) as pool:
        pool.submit("slow", 0.08, 10, meta="a")
        pool.submit("slow", 0.08, 20, meta="b")
        assert pool.cancel_pending() == 2
        assert pool.inflight_count == 2
        assert not pool.has_idle

        # iter_ordered_pool must wait for cancelled slots to free up instead of
        # silently returning [].
        out_ord = list(
            iter_ordered_pool(
                pool,
                "slow",
                [(0.0, i) for i in range(4)],
                args_fn=lambda x: x,
            )
        )
        assert out_ord == [0, 2, 4, 6]

        # Same for iter_unordered_pool.
        pool.submit("slow", 0.05, 1)
        pool.submit("slow", 0.05, 2)
        pool.cancel_pending()
        out_unord = dict(
            iter_unordered_pool(
                pool,
                "slow",
                [(0.0, i) for i in range(3)],
                args_fn=lambda x: x,
            )
        )
        assert out_unord == {0: 0, 1: 2, 2: 4}
        assert pool.drain() == []
        assert pool.inflight_count == 0
