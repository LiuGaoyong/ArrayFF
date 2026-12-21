"""Tests for unified mixed-PBC ``arrayff.neighbors`` MIC trees & queries."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.geometry import find_mic

from arrayff.neighbors import (
    MICKDTree,
    PeriodicImageTree,
    aabb_mic_candidates,
    cartesian_lattice_shifts,
    complete_cell,
    displacements_mic,
    distance_pairs,
    is_periodic,
    lattice_shifts,
    mic_pairs_within,
    mic_self_pairs_within,
)


def _pair_dict(i: np.ndarray, j: np.ndarray, d: np.ndarray):
    out: dict[tuple[int, int], list[float]] = {}
    for ii, jj, dd in zip(i.tolist(), j.tolist(), d.tolist(), strict=True):
        out.setdefault((ii, jj), []).append(dd)
    for k in out:
        out[k].sort()
    return out


def test_complete_cell_and_is_periodic():
    assert PeriodicImageTree is MICKDTree
    graphene_cell = np.array(
        [[2.46, 0.0, 0.0], [1.23, 2.13, 0.0], [0.0, 0.0, 0.0]]
    )
    assert is_periodic(graphene_cell, [True, True, False])
    assert not is_periodic(graphene_cell, [False, False, False])
    full = complete_cell(graphene_cell, np.array([True, True, False]))
    assert abs(np.linalg.det(full)) > 1e-6
    np.testing.assert_allclose(full[:2], graphene_cell[:2])


def test_displacements_mic_matches_ase_orthorhombic_and_oblique():
    rng = np.random.default_rng(7)
    vecs = rng.uniform(-12.0, 12.0, size=(40, 3))

    ortho = np.diag([5.0, 6.0, 15.0])
    for pbc in (
        np.array([True, True, True]),
        np.array([True, True, False]),
        np.array([False, False, False]),
    ):
        got = displacements_mic(vecs, ortho, pbc)
        ref, _ = find_mic(vecs, ortho, pbc=pbc)
        np.testing.assert_allclose(got, ref, atol=1e-12)

    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    got_oblique = displacements_mic(vecs, slab.cell.array, slab.pbc)
    ref_oblique, _ = find_mic(vecs, slab.cell.array, pbc=slab.pbc)
    np.testing.assert_allclose(got_oblique, ref_oblique, atol=1e-12)


def test_mickdtree_vector_conventions_and_mixed_pbc():
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    pos = slab.positions
    cell = slab.cell.array
    pbc = slab.pbc
    tree = MICKDTree(pos, cell=cell, pbc=pbc, cutoff=4.5)
    assert tree.periodic

    query = pos[:3] + np.array([0.3, -0.2, 1.8])
    i1, j1, d1, v1 = tree.query_all_images(
        query, cutoff=4.0, vector_convention="target_minus_query"
    )
    i2, j2, d2, v2 = tree.query_all_images(
        query, cutoff=4.0, vector_convention="query_minus_target"
    )
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_array_equal(j1, j2)
    np.testing.assert_allclose(d1, d2, atol=1e-12)
    np.testing.assert_allclose(v1, -v2, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(v1, axis=1), d1, atol=1e-12)

    # Closest-pair query matches mic_pairs_within
    qi, qj, qd = tree.query_points(query, cutoff=4.0)
    mi, mj, md = mic_pairs_within(query, pos, cell=cell, pbc=pbc, cutoff=4.0)
    np.testing.assert_array_equal(qi, mi)
    np.testing.assert_array_equal(qj, mj)
    np.testing.assert_allclose(qd, md, atol=1e-12)


def test_distance_pairs_supports_mixed_pbc_and_singular_slab():
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    p1 = slab.positions[:5]
    p2 = slab.positions
    i, j, S, D, d = distance_pairs(
        "ijSDd",
        p1,
        p2,
        cell=slab.cell,
        cutoff=3.5,
        backend="scipy",
        pbc=slab.pbc,
    )
    assert len(i) > 0
    assert np.all(S[:, 2] == 0)
    np.testing.assert_allclose(
        D, p2[j] - p1[i] + S @ slab.cell.array, atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.norm(D, axis=1), d, atol=1e-12)

    # Compare against MICKDTree query_all_images
    tree = MICKDTree(p2, cell=slab.cell.array, pbc=slab.pbc, cutoff=3.5)
    ti, tj, td, _ = tree.query_all_images(p1, cutoff=3.5)
    got_map = _pair_dict(i, j, d)
    ref_map = _pair_dict(ti, tj, td)
    assert got_map.keys() == ref_map.keys()
    for k in ref_map:
        np.testing.assert_allclose(got_map[k], ref_map[k], atol=1e-11)

    # 2D singular cell (z lattice vector = 0)
    atoms_2d = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [1.23, 0.71, 0.0]],
        cell=[[2.46, 0.0, 0.0], [1.23, 2.13, 0.0], [0.0, 0.0, 0.0]],
        pbc=[True, True, False],
    )
    i2, j2, S2, d2 = distance_pairs(
        "ijSd",
        atoms_2d.positions,
        atoms_2d.positions,
        cell=atoms_2d.cell,
        cutoff=2.0,
        backend="scipy",
        pbc=atoms_2d.pbc,
    )
    assert len(i2) > 0
    assert np.all(S2[:, 2] == 0)
    assert np.all(d2 <= 2.0 + 1e-12)


def test_mic_self_pairs_aabb_and_shifts():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    i, j, d = mic_self_pairs_within(
        cu.positions, cell=cu.cell.array, pbc=cu.pbc, cutoff=3.0
    )
    assert len(i) > 0
    assert np.all(d <= 3.0 + 1e-12)

    cands = aabb_mic_candidates(
        cu.positions, cu.positions[:1], cu.cell.array, cu.pbc, 3.0
    )
    assert 0 in cands

    int_s = lattice_shifts(cu.cell.array, cu.pbc, 3.0)
    cart_s = cartesian_lattice_shifts(cu.cell.array, cu.pbc, 3.0)
    assert int_s.shape[1] == 3 and cart_s.shape[1] == 3
    with pytest.raises(ValueError):
        complete_cell(np.zeros((3, 3)), np.array([True, False, False]))
