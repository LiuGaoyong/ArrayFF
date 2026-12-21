"""Triplet lists and uniform cubic B-splines."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from scipy.interpolate import BSpline

from arrayff.core.bspline import (
    bspline_basis,
    clamped_knots,
    is_uniform,
    spline_table,
)
from arrayff.core.system import System
from arrayff.neighbors._manybody import build_triplets
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable
from arrayff.neighbors.pairs import pair_view


def _atoms():
    atoms = bulk("Nb", "bcc", a=3.3, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.1, seed=2)
    return atoms


@pytest.mark.parametrize("table_cls", [NeighborEdgeList, NeighborPaddedTable])
def test_triplets_match_brute_force(table_cls):
    atoms = _atoms()
    table = table_cls.from_ase(atoms, 5.0)
    view = pair_view(System.from_atoms(atoms), table)
    r = np.asarray(view.r).reshape(-1)
    vectors = np.asarray(view.vectors).reshape(-1, 3)
    triplets = build_triplets(table, r, 4.0)

    def key(a, b, centre):
        pair = sorted(
            [tuple(np.round(vectors[a], 8)), tuple(np.round(vectors[b], 8))]
        )
        return (int(centre), *pair)

    found = sorted(
        key(a, b, c)
        for a, b, c in zip(
            triplets.edge_first,
            triplets.edge_second,
            triplets.center,
            strict=True,
        )
    )
    if table_cls is NeighborPaddedTable:
        source = np.repeat(np.arange(len(atoms)), table.index.shape[1])
        valid = np.asarray(table.mask).reshape(-1)
    else:
        source, valid = np.asarray(table.source), np.ones(len(r), bool)
    expected = []
    for centre in range(len(atoms)):
        edges = np.flatnonzero(valid & (source == centre) & (r < 4.0))
        for x in range(len(edges)):
            for y in range(x + 1, len(edges)):
                expected.append(key(edges[x], edges[y], centre))
    assert found == sorted(expected)
    np.testing.assert_array_equal(
        np.asarray(view.neighbour).reshape(-1)[triplets.edge_first]
        if table_cls is NeighborPaddedTable
        else np.asarray(table.target)[triplets.edge_first],
        triplets.first,
    )


def test_padded_triplets_are_masked():
    atoms = _atoms()
    table = NeighborEdgeList.from_ase(atoms, 5.0)
    r = np.asarray(pair_view(System.from_atoms(atoms), table).r)
    triplets = build_triplets(table, r, 4.0)
    padded = triplets.padded(len(triplets) + 7)
    assert len(padded) == len(triplets) + 7
    assert padded.mask.sum() == len(triplets)
    with pytest.raises(ValueError, match="max_triplets"):
        triplets.padded(len(triplets) - 1)


def test_bspline_matches_scipy():
    knots = [clamped_knots(0.5, 6.0, 9), clamped_knots(0.001, 8.0, 24)]
    table = spline_table(knots)
    rng = np.random.default_rng(0)
    for row, t in enumerate(knots):
        c = rng.normal(size=len(t) - 4)
        reference = BSpline(t, c, 3, extrapolate=False)
        x = np.linspace(t[3], t[-4] - 1e-9, 1500)
        first, values, slopes = bspline_basis(
            x, table, np.full(x.shape, row), with_derivative=True
        )
        coeff = c[first[:, None] + np.arange(4)]
        np.testing.assert_allclose(
            (coeff * values).sum(-1), reference(x), atol=1e-12
        )
        np.testing.assert_allclose(
            (coeff * slopes).sum(-1), reference.derivative()(x), atol=1e-11
        )
        np.testing.assert_allclose(values.sum(-1), 1.0, atol=1e-13)


def test_bspline_vanishes_beyond_last_knot():
    table = spline_table([clamped_knots(0.0, 5.0, 5)])
    _, values, slopes = bspline_basis(
        np.array([5.0, 7.0]), table, np.zeros(2, int), with_derivative=True
    )
    assert np.all(values == 0.0) and np.all(slopes == 0.0)


def test_non_uniform_knots_are_rejected():
    knots = clamped_knots(0.0, 5.0, 5)
    knots[5] += 0.1
    assert not is_uniform(knots)
    with pytest.raises(ValueError, match="uniform"):
        spline_table([knots])
