"""Regression tests for neighbour-list correctness fixes."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.neighbors._list import neighbor_list, resolve_builder
from arrayff.neighbors._table import NeighborPaddedTable


def test_non_periodic_cell_does_not_use_images():
    atoms = Atoms(
        "H2", positions=[[0, 0, 0], [1, 0, 0]], cell=np.eye(3) * 3, pbc=False
    )
    for backend in ("scipy", "pymatgen"):
        pytest.importorskip(backend)
        i, j, shift = neighbor_list("ijS", atoms, 4.0, backend=backend)
        assert len(i) == 2
        np.testing.assert_array_equal(shift, 0)


def test_single_atom_returns_requested_quantities():
    atoms = Atoms("H", positions=[[0, 0, 0]])
    result = neighbor_list("d", atoms, 2.0, backend="scipy")
    assert len(result) == 1
    assert result[0].shape == (0,)


def test_indices_are_mapped_to_original_atoms():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    for backend in ("scipy", "pymatgen"):
        pytest.importorskip(backend)
        i, _, _ = neighbor_list(
            "ijS", atoms, 4.0, indices=[5], backend=backend
        )
        np.testing.assert_array_equal(np.unique(i), [5])


def test_sorted_by_first_atom():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    i, _, _ = neighbor_list("ijS", atoms, 4.0, backend="scipy")
    assert np.all(i[:-1] <= i[1:])


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_empty_table_stays_on_backend(backend):
    pytest.importorskip(backend)
    table = NeighborPaddedTable.from_ase(Atoms(), 6.0, backend=backend)
    module = type(table.index).__module__
    assert (backend in module) or (
        backend == "jax" and "jaxlib" in module
    )
    assert table.index.shape == (0, 0)
    assert table.n_neighbors_total == 0


def test_neighbor_count_is_backend_independent():
    torch = pytest.importorskip("torch")
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    numpy_table = NeighborPaddedTable.from_ase(atoms, 6.0)
    torch_table = NeighborPaddedTable.from_ase(atoms, 6.0, backend="torch")
    assert torch_table.n_neighbors_total == numpy_table.n_neighbors_total
    _ = torch


def test_builder_auto_prefers_vesin_and_falls_back(monkeypatch):
    import arrayff.neighbors._list as nl

    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    if nl.is_available("vesin"):
        assert resolve_builder("auto", a=atoms) == "vesin"
    assert resolve_builder("auto", a=atoms, indices=[0]) == "scipy"

    partial = atoms.copy()
    partial.pbc = (True, True, False)
    assert resolve_builder("auto", a=partial) == "scipy"

    monkeypatch.setattr(nl, "_VESIN_AVAILABLE", False)
    assert resolve_builder("auto", a=atoms) == "scipy"

    i_auto, j_auto, s_auto = neighbor_list("ijS", atoms, 4.0, backend="auto")
    i_ref, j_ref, s_ref = neighbor_list("ijS", atoms, 4.0, backend="scipy")
    assert len(i_auto) == len(i_ref)
    pairs_auto = sorted(
        zip(i_auto.tolist(), j_auto.tolist(), s_auto.tolist(), strict=True)
    )
    pairs_ref = sorted(
        zip(i_ref.tolist(), j_ref.tolist(), s_ref.tolist(), strict=True)
    )
    assert pairs_auto == pairs_ref


def test_second_pass_neighbor_mic_cache_and_dispatch_regressions():
    """Regressions from second-pass audit:
    - pymatgen periodic cutoff=0.0 shift sign convention;
    - mixed/zero-cell pbc=True normalization in _mixed_pbc_aux_atoms & vesin;
    - mic_pairs_within / mic_self_pairs_within tilted mixed-PBC cell;
    - NeighborPaddedTable unsigned shift rejected by _can_absorb_wrap_table;
    - do() _LIKE_CREATION autograd preserves like.dtype.
    """
    from ase import Atoms

    import arrayff.neighbors._list as nl
    from arrayff.core.dispatch import do
    from arrayff.neighbors._list import distance_pairs
    from arrayff.neighbors._mic import mic_pairs_within, mic_self_pairs_within
    from arrayff.neighbors.cache import _can_absorb_wrap_table

    # 1. pymatgen periodic cutoff=0.0 shift sign matches scipy.
    cell = np.diag([5.0, 5.0, 5.0])
    p1 = np.array([[0.0, 0.0, 0.0]])
    p2 = np.array([[5.0, 0.0, 0.0]])
    s_sc, d_sc = distance_pairs(
        "SD", p1=p1, p2=p2, cell=cell, cutoff=0.0, backend="scipy", pbc=True
    )
    np.testing.assert_array_equal(s_sc, [[-1, 0, 0]])
    np.testing.assert_allclose(d_sc, [[0.0, 0.0, 0.0]], atol=1e-12)
    if nl.is_available("pymatgen"):
        s_pm, d_pm = distance_pairs(
            "SD",
            p1=p1,
            p2=p2,
            cell=cell,
            cutoff=0.0,
            backend="pymatgen",
            pbc=True,
        )
        np.testing.assert_array_equal(s_pm, s_sc)
        np.testing.assert_allclose(d_pm, d_sc, atol=1e-12)

    # 2. Zero-z and zero-cell pbc=True normalization across scipy & vesin.
    slab_z0 = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=True,
    )
    i_sc, j_sc = neighbor_list("ij", slab_z0, 2.0, backend="scipy")
    assert len(i_sc) == 2
    i_idx, _ = neighbor_list("ij", slab_z0, 2.0, backend="scipy", indices=[0])
    assert len(i_idx) == 1
    if nl.is_available("vesin"):
        i_ve, _ = neighbor_list("ij", slab_z0, 2.0, backend="vesin")
        assert len(i_ve) == 2
        mol_z0 = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], pbc=True)
        i_mv, _ = neighbor_list("ij", mol_z0, 2.0, backend="vesin")
        assert len(i_mv) == 2

    # 3. Steeply tilted mixed-PBC cell must not blow up ghost count.
    tilted = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [10.0, 0.0, 0.01]])
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    i_mp, j_mp, d_mp = mic_pairs_within(
        pts, pts, tilted, [True, True, False], cutoff=2.0
    )
    assert len(i_mp) == 4 and np.all(d_mp <= 2.0)
    i_ms, j_ms, d_ms = mic_self_pairs_within(
        pts, tilted, [True, True, False], cutoff=2.0
    )
    assert len(i_ms) == 1 and d_ms[0] == pytest.approx(1.0)

    # 4. Unsigned shift on NeighborPaddedTable is rejected by wrap absorption.
    pad_u = NeighborPaddedTable(
        index=np.zeros((1, 1), dtype=np.int64),
        mask=np.zeros((1, 1), dtype=bool),
        shift=np.zeros((1, 1, 3), dtype=np.uint8),
    )
    assert not _can_absorb_wrap_table(pad_u)

    # 5. do("full", ..., like=np_f32) preserves float32 under autograd.
    ag = pytest.importorskip("autograd")
    like_f32 = np.zeros(3, dtype=np.float32)

    def _f(x):
        arr = do("full", (3,), x, like=like_f32)
        assert arr.dtype == np.float32
        return do("sum", arr)

    assert float(ag.grad(_f)(1.0)) == pytest.approx(3.0)
