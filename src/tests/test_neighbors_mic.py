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

    # Partial PBC with an oblique non-periodic axis must return the exact
    # shortest periodic image (better than ASE find_mic on tilted axes).
    large_vecs = rng.normal(scale=20.0, size=(32, 3))
    for partial_pbc in ([True, False, False], [False, True, True]):
        got_partial = displacements_mic(
            large_vecs, slab.cell.array, partial_pbc
        )
        pbc_arr = np.asarray(partial_pbc, dtype=bool)
        # Verify optimality against brute-force shifts over [-12, 12].
        ranges = [range(-12, 13) if p else [0] for p in pbc_arr]
        shifts = np.array(
            [
                [a, b, c]
                for a in ranges[0]
                for b in ranges[1]
                for c in ranges[2]
            ],
            dtype=float,
        )
        cart_s = shifts @ slab.cell.array
        all_imgs = large_vecs[:, None, :] + cart_s[None, :, :]
        true_min_d = np.linalg.norm(all_imgs, axis=-1).min(axis=1)
        np.testing.assert_allclose(
            np.linalg.norm(got_partial, axis=1), true_min_d, atol=1e-12
        )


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


def test_displacements_mic_tilted_slab_steric_clash_and_mickdtree_wrapped():
    # Tilted non-periodic c-axis must not inject periodic offset into MIC.
    cell = np.array([[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [12.0, 0.0, 4.0]])
    v = np.array([[0.0, 0.0, 2.0]])
    got = displacements_mic(v, cell, [True, True, False])
    np.testing.assert_allclose(got, v, atol=1e-12)

    # Skewed 2D cell where MICKDTree reduces _work_cell != cell: passing
    # wrapped=True with coordinates wrapped in original cell must not drop hits.
    skew = np.array([[2.5, 0.0, 0.0], [10.0, 2.0, 0.0], [0.0, 0.0, 10.0]])
    pbc = np.array([True, True, False])
    sub = np.array([[0.5, 0.5, 0.0], [1.5, 1.2, 0.0]])
    ads = np.array([[7.5, 1.5, 1.5]])
    tree = MICKDTree(sub, cell=skew, pbc=pbc, cutoff=3.0)
    i_ref, j_ref, d_ref, _ = tree.query_all_images(ads, wrapped=False)
    frac = ads @ np.linalg.inv(skew)
    frac[:, pbc] -= np.floor(frac[:, pbc])
    ads_orig_wrap = frac @ skew
    i_w, j_w, d_w, _ = tree.query_all_images(ads_orig_wrap, wrapped=True)
    assert len(i_w) == len(i_ref)
    np.testing.assert_allclose(np.sort(d_w), np.sort(d_ref), atol=1e-12)


def test_distance_pairs_distinct_sets_keep_zero_distance_and_boundary_wrap():
    from arrayff.neighbors import neighbor_list
    from arrayff.neighbors._table import NeighborEdgeList
    from arrayff.neighbors.pairs import half_edge_table

    # Distinct sets (p1 != p2): (i==j, d==0) is a real clash, NOT self-pair.
    p1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    p2 = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]])
    i, j, d = distance_pairs("ijd", p1, p2, cutoff=2.0, self_interaction=False)
    assert any(
        (ii == 0 and jj == 0 and dd == 0.0)
        for ii, jj, dd in zip(i, j, d, strict=True)
    )

    # Scalar pbc=True and rank-deficient cell work cleanly.
    i_s, j_s = distance_pairs(
        "ij",
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        cell=np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]]),
        cutoff=2.0,
        pbc=True,
    )
    assert len(i_s) == 2

    # Boundary wrap frac == 1.0 at exact cutoff == L keeps all 6+1 images.
    ib, jb, sb = distance_pairs(
        "ijS",
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[-1e-17, 0.0, 0.0]]),
        cell=np.diag([5.0, 5.0, 5.0]),
        cutoff=5.0,
        pbc=True,
        self_interaction=True,
    )
    assert len(ib) == 7

    # neighbor_list auto handles self_interaction=True, cutoff=0, mixed+indices.
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=6.0)
    si, sj = neighbor_list("ij", slab, cutoff=3.0, self_interaction=True)
    assert int(np.sum(si == sj)) == len(slab)
    mi, mj = neighbor_list("ij", slab, cutoff=3.0, indices=[0, 1])
    assert set(mi.tolist()) == {0, 1}
    zi, zj = neighbor_list("ij", slab, cutoff=0.0, self_interaction=False)
    assert len(zi) == 0 and len(zj) == 0

    # half_edge_table rejects directed cycles and shift-mismatched tables.
    cyc = NeighborEdgeList(
        source=np.array([0, 1, 3, 2]),
        target=np.array([1, 3, 2, 0]),
        shift_x=np.zeros(4, dtype=np.int64),
        shift_y=np.zeros(4, dtype=np.int64),
        shift_z=np.zeros(4, dtype=np.int64),
    )
    assert half_edge_table(cyc) is None
    bad_shift = NeighborEdgeList(
        source=np.array([0, 1, 0, 2]),
        target=np.array([1, 0, 2, 0]),
        shift_x=np.array([1, 0, 0, -1], dtype=np.int64),
        shift_y=np.zeros(4, dtype=np.int64),
        shift_z=np.zeros(4, dtype=np.int64),
    )
    assert half_edge_table(bad_shift) is None


def test_core_system_replace_and_dispatch_autograd_and_active_indices():
    import dataclasses as dc

    from arrayff.core.dispatch import active_indices, do
    from arrayff.core.system import System

    atoms = Atoms(
        "Ar2", positions=[[0, 0, 0], [4.5, 0, 0]], cell=[5, 5, 5], pbc=False
    )
    sys0 = System.from_atoms(atoms)
    assert sys0.has_pbc is False
    sys1 = dc.replace(sys0, pbc=np.array([[True, True, True]]))
    assert sys1.has_pbc is True

    # active_indices returns None under autograd and flat indices on 2D Torch.
    autograd = pytest.importorskip("autograd")
    seen: list[object] = []

    def _ag_fn(x):
        seen.append(active_indices(x > 0.0))
        filled = do("full", (3,), x, like=np.zeros(3))
        maxed = do("maximum", np.array([1.0, 2.0, 3.0]), x)
        return do("sum", filled + maxed)

    g = autograd.grad(_ag_fn)(1.5)
    assert seen == [None]
    assert float(g) == pytest.approx(4.0)

    torch = pytest.importorskip("torch")
    m2d = torch.tensor([[False, True], [True, False]])
    idx = active_indices(m2d)
    assert idx is not None
    assert idx.tolist() == [1, 2]


def test_mic_edge_cases_empty_tree_negative_cutoff_and_tilted_shifts():
    from arrayff.neighbors._mic import lattice_shifts

    # 1. Empty periodic MICKDTree retains validated cell & rejects singular PBC.
    cell = np.diag([5.0, 5.0, 10.0])
    empty_tree = MICKDTree(
        np.empty((0, 3), dtype=float),
        cell=cell,
        pbc=[True, True, False],
        cutoff=3.0,
    )
    assert empty_tree.periodic is True
    assert empty_tree.cell is not None
    np.testing.assert_allclose(empty_tree.cell, cell)

    singular = np.array([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    with pytest.raises(ValueError, match="linearly dependent"):
        MICKDTree(
            np.empty((0, 3), dtype=float),
            cell=singular,
            pbc=[True, True, False],
            cutoff=3.0,
        )

    # 2. Negative / non-finite reach rejected; tilted non-periodic c-axis
    #    stays decoupled in cartesian_lattice_shifts.
    tilted = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [15.0, 0.0, 4.0]])
    pbc_2d = np.array([True, True, False])
    shifts_tilted = cartesian_lattice_shifts(tilted, pbc_2d, 2.0)
    shifts_ortho = cartesian_lattice_shifts(
        np.diag([4.0, 4.0, 4.0]), pbc_2d, 2.0
    )
    np.testing.assert_allclose(shifts_tilted, shifts_ortho, atol=1e-12)
    with pytest.raises(ValueError, match="reach"):
        cartesian_lattice_shifts(tilted, pbc_2d, -1.0)
    with pytest.raises(ValueError, match="reach"):
        lattice_shifts(np.diag([4.0, 4.0, 4.0]), pbc_2d, -0.5)

    # 3. Negative cutoff returns empty candidates; inf cutoff rejected for PBC.
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert len(aabb_mic_candidates(pts, pts[:1], cell, pbc_2d, -1.0)) == 0
    with pytest.raises(ValueError, match="finite"):
        aabb_mic_candidates(pts, pts[:1], cell, pbc_2d, float("inf"))


def test_mickdtree_adaptive_kprobe_and_exact_cutoff_boundary() -> None:
    # 2 atoms in a small 2.0 A cubic cell with cutoff=6.0 A: atom 0 has >20
    # self-images within 6 A, so fixed k_probe=8 previously missed atom 1.
    cell = np.diag([2.0, 2.0, 2.0])
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)
    tree = MICKDTree(pos, cell=cell, pbc=True, cutoff=6.0)
    dists, idx = tree.query_nearest(np.array([0.0, 0.0, 0.0]), k=2)
    assert set(idx.tolist()) == {0, 1}
    assert dists[0] == pytest.approx(0.0, abs=1e-12)
    assert dists[1] == pytest.approx(np.sqrt(3.0), abs=1e-12)

    # Exact distance == cutoff must be detected when strict=False.
    pos_b = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=float)
    tree_b = MICKDTree(
        pos_b, cell=np.diag([10.0, 10.0, 10.0]), pbc=True, cutoff=3.0
    )
    assert tree_b.has_any_within(
        np.array([0.0, 0.0, 0.0]),
        3.0,
        exclude_indices={0},
        strict=False,
    )
    d1, i1 = tree_b.query_nearest(np.array([0.0, 0.0, 0.0]), k=2)
    assert i1[1] == 1
    assert d1[1] == pytest.approx(3.0, abs=1e-12)


def test_mickdtree_slab_cell_matches_work_and_tilted_nonperiodic() -> None:
    slab = fcc111("Cu", size=(3, 3, 2), vacuum=10.0)
    slab.pbc = (True, True, False)
    tree_ortho = MICKDTree(
        slab.positions, cell=slab.cell.array, pbc=slab.pbc, cutoff=5.0
    )
    assert tree_ortho._cell_matches_work is True

    # Tilted non-periodic axis must NOT claim _cell_matches_work=True.
    tilted_cell = slab.cell.array.copy()
    tilted_cell[2, 0] = 2.0
    tree_tilted = MICKDTree(
        slab.positions, cell=tilted_cell, pbc=slab.pbc, cutoff=5.0
    )
    assert tree_tilted._cell_matches_work is False
