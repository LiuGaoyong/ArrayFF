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

    # Partial PBC with an oblique non-periodic axis must match ASE find_mic.
    large_vecs = rng.normal(scale=20.0, size=(32, 3))
    for partial_pbc in ([True, False, False], [False, True, True]):
        got_partial = displacements_mic(
            large_vecs, slab.cell.array, partial_pbc
        )
        ref_partial, _ = find_mic(
            large_vecs, slab.cell.array, pbc=partial_pbc
        )
        np.testing.assert_allclose(got_partial, ref_partial, atol=1e-12)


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
        self_interaction=True,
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


def test_displacements_mic_skewed_cell_matches_exact_shortest():
    """Skewed cell where unreduced 0.5*min(||cell||) bound fails."""
    cell = np.array([[10.0, 0.0, 0.0], [9.9, 0.1, 0.0], [0.0, 0.0, 10.0]])
    v = np.array([[2.02, -0.02, 0.0]])
    got = displacements_mic(v, cell, [True, True, True])
    # True shortest image is v - 10*(a - b) = [1.02, 0.98, 0.0], norm ~1.4145.
    assert float(np.linalg.norm(got[0])) == pytest.approx(
        float(np.linalg.norm([1.02, 0.98, 0.0])), abs=1e-12
    )


def test_mic_self_pairs_half_space_and_inf_cutoff_guards():
    # Single atom in cubic box a=3.0, cutoff=3.5: 3 undirected axes (+x,+y,+z).
    pos = np.array([[0.0, 0.0, 0.0]])
    cell = np.diag([3.0, 3.0, 3.0])
    i, j, d = mic_self_pairs_within(pos, cell=cell, pbc=True, cutoff=3.5)
    assert len(i) == 3
    assert np.all(i == 0) and np.all(j == 0)
    np.testing.assert_allclose(d, 3.0, atol=1e-12)

    # Non-periodic inf cutoff must succeed; periodic inf cutoff must raise.
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    mi, mj, md = mic_pairs_within(pts, pts, cell=None, pbc=False, cutoff=np.inf)
    assert len(mi) == 4
    with pytest.raises(ValueError, match="finite"):
        mic_pairs_within(pts, pts, cell=cell, pbc=None, cutoff=np.inf)
    with pytest.raises(ValueError, match="finite"):
        mic_self_pairs_within(pts, cell=cell, pbc=True, cutoff=np.inf)


def test_distance_pairs_self_interaction_and_empty_indices():
    from arrayff.neighbors import neighbor_list

    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    i_no, j_no, _ = distance_pairs(
        "ijd", pos, pos, cutoff=1.5, backend="scipy", self_interaction=False
    )
    assert not np.any(i_no == j_no)
    assert len(i_no) == 2

    i_yes, j_yes, _ = distance_pairs(
        "ijd", pos, pos, cutoff=1.5, backend="scipy", self_interaction=True
    )
    assert int(np.sum(i_yes == j_yes)) == 2

    atoms = Atoms("H2", positions=pos)
    ei, ej, ed = neighbor_list("ijd", atoms, cutoff=1.5, indices=[])
    assert len(ei) == 0 and len(ej) == 0 and len(ed) == 0
