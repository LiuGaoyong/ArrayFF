"""Compiled kernels keep their shapes across Verlet rebuilds.

Under ``jit=True`` the evaluator pads the pair table of pair-type models to
a bucketed size, so a rebuilt table with a few more or fewer pairs reuses
the compiled kernel.  Padding entries must contribute exactly nothing.
"""

from __future__ import annotations

import dataclasses as dc

import numpy as np
import pytest
from ase.build import bulk

from arrayff.core import enable_x64
from arrayff.engine.evaluator import edge_capacity
from arrayff.models import LennardJones
from arrayff.neighbors._table import NeighborMaskedEdgeList

LJ = dict(cutoff=8.0, sigma=3.405, epsilon=0.01032, shift=True)
PROPS = ("energy", "forces", "stress", "energies")


def _argon():
    return bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))


def test_edge_capacity_buckets():
    assert edge_capacity(1) == 64
    assert edge_capacity(64) == 64
    for count in (65, 100, 1000, 4097, 12345):
        bucket = edge_capacity(count)
        assert count <= bucket <= 1.25 * count
    # Hysteresis: a slightly smaller table keeps the previous length.
    first = edge_capacity(4500)
    assert edge_capacity(4400, first) == first
    assert edge_capacity(first + 1, first) > first
    # A table that shrank by much more than one bucket gets a new length.
    assert edge_capacity(1000, first) < first


@pytest.mark.parametrize("backend", ["jax"])
@pytest.mark.parametrize("method", ["analytic", "autodiff"])
def test_lj_rebuilds_reuse_compiled_kernel(backend, method):
    """Rattling across several rebuilds compiles once; matches eager."""
    pytest.importorskip(backend)
    enable_x64()
    atoms = _argon()
    eager = LennardJones(backend=backend, method=method, **LJ)
    jitted = LennardJones(backend=backend, method=method, jit=True, **LJ)
    props = PROPS if method == "analytic" else PROPS[:3]
    rng = np.random.default_rng(3)
    sizes, entries = set(), []
    for _ in range(25):
        atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
        a = eager.evaluate(atoms, properties=props)
        b = jitted.evaluate(atoms, properties=props)
        sizes.add(len(jitted._table(atoms).pairs))
        entries.append(len(jitted._evaluator._cache))
        for name in props:
            np.testing.assert_allclose(b[name], a[name], rtol=0, atol=1e-12)
    assert jitted._neighbors.version >= 4, "no Verlet rebuild happened"
    assert len(sizes) >= 3, "rebuilds did not change the pair count"
    assert entries[0] == 1
    assert entries[-1] == entries[0], "rebuilds recompiled the kernel"
    assert not jitted._evaluator._cache.failed()


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_padding_contributes_nothing(backend):
    """Energy, forces, stress, per-atom energies with and without padding."""
    pytest.importorskip(backend)
    if backend == "jax":
        enable_x64()
    atoms = _argon()
    atoms.rattle(0.05, seed=2)
    calc = LennardJones(backend=backend, **LJ)
    system, nbrs, params = calc._context(atoms)
    pairs = nbrs.pairs.to_backend("numpy")
    count, extra = len(pairs), 37
    fields = {
        name: np.concatenate(
            [np.asarray(getattr(pairs, name)), np.zeros(extra, np.int64)]
        )
        for name in ("source", "target", "shift_x", "shift_y", "shift_z")
    }
    mask = np.arange(count + extra) < count
    padded = NeighborMaskedEdgeList(mask=mask, **fields).to_backend(backend)
    padded_nbrs = dc.replace(nbrs, pairs=padded)
    for method in ("analytic", "autodiff"):
        if backend == "numpy" and method == "autodiff":
            pytest.importorskip("autograd")
        props = PROPS if method == "analytic" else PROPS[:3]
        a = calc.compute(system, nbrs, params, props, method=method)
        b = calc.compute(system, padded_nbrs, params, props, method=method)
        for name in props:
            left = np.asarray(_numpy(a[name]))
            right = np.asarray(_numpy(b[name]))
            assert np.all(np.isfinite(right))
            np.testing.assert_allclose(right, left, rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", ["jax"])
def test_padding_leaves_user_table_alone(backend):
    pytest.importorskip(backend)
    enable_x64()
    atoms = _argon()
    calc = LennardJones(backend=backend, jit=True, **LJ)
    calc.energy_and_forces(atoms)
    table = calc._table(atoms)
    count = len(table.pairs)
    padded = calc._evaluator._jit_nbrs(table)
    assert isinstance(padded.pairs, NeighborMaskedEdgeList)
    assert len(padded.pairs) == edge_capacity(count)
    assert int(np.asarray(padded.pairs.mask).sum()) == count
    # The cached table seen by the caller keeps its type and length.
    assert type(table.pairs).__name__ == "NeighborEdgeList"
    assert len(table.pairs) == count


def _numpy(value):
    from arrayff.core.dispatch import to_numpy

    if hasattr(value, "detach"):
        value = value.detach()
    return to_numpy(value)
