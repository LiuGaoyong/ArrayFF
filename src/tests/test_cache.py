"""Neighbour-table caching and alternative builders."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from arrayff.models import EMT
from arrayff.neighbors._table import NeighborPaddedTable


def _atoms():
    return bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))


def test_table_is_cached_for_unchanged_geometry():
    atoms = _atoms()
    calc = EMT()
    first = calc._table(atoms)
    second = calc._table(atoms)
    assert first is second


def test_table_is_rebuilt_after_displacement():
    atoms = _atoms()
    calc = EMT(skin=0.0)
    first = calc._table(atoms)
    atoms.positions[0, 0] += 0.05
    second = calc._table(atoms)
    assert second is not first


def test_wrapping_does_not_rebuild_the_table():
    """A wrap keeps the table object and still returns the right energy."""
    atoms = _atoms()
    atoms.rattle(0.02, seed=1)
    calc = EMT(backend="numpy")
    reference = calc.energy_and_forces(atoms)
    first = calc._table(atoms)
    atoms.positions[0] += atoms.cell.array[0]
    atoms.positions[3, 0] += 0.05
    atoms.wrap()
    assert calc._table(atoms) is first
    cached = calc.energy_and_forces(atoms)
    calc.clear_cache()
    fresh = calc.energy_and_forces(atoms)
    assert cached[0] == pytest.approx(fresh[0], abs=1e-10)
    np.testing.assert_allclose(cached[1], fresh[1], atol=1e-10)
    assert cached[0] != pytest.approx(reference[0], abs=1e-6)


def test_default_skin_reuses_table():
    atoms = _atoms()
    calc = EMT()
    assert calc.skin == 0.5
    first = calc._table(atoms)
    atoms.positions[0, 0] += 0.05
    assert calc._table(atoms) is first


def test_skin_zero_matches_default_skin():
    atoms = _atoms()
    atoms.rattle(0.05, seed=1)
    a = EMT(skin=0.0).energy_and_forces(atoms)
    b = EMT().energy_and_forces(atoms)
    assert a[0] == pytest.approx(b[0], rel=1e-12)
    np.testing.assert_allclose(a[1], b[1], atol=1e-12)


def test_clear_cache():
    atoms = _atoms()
    calc = EMT()
    first = calc._table(atoms)
    calc.clear_cache()
    assert calc._table(atoms) is not first


@pytest.mark.parametrize("builder", ["vesin", "matscipy", "sklearn"])
def test_alternative_builders_match_scipy(builder):
    pytest.importorskip(builder)
    atoms = _atoms()
    reference = NeighborPaddedTable.from_ase(atoms, 6.0, builder="scipy")
    other = NeighborPaddedTable.from_ase(atoms, 6.0, builder=builder)
    assert other.index.shape == reference.index.shape
    assert int(other.mask.sum()) == int(reference.mask.sum())

    def distances(table):
        vectors = atoms.positions[table.index] - atoms.positions[:, None, :]
        vectors = vectors + table.shift @ atoms.cell.array
        return np.sort(np.linalg.norm(vectors, axis=-1)[table.mask])

    np.testing.assert_allclose(
        distances(other), distances(reference), atol=1e-12
    )


def test_potential_with_vesin_builder_matches_default():
    pytest.importorskip("vesin")
    atoms = _atoms()
    reference = EMT().energy(atoms)
    assert EMT(builder="vesin").energy(atoms) == pytest.approx(
        reference, rel=1e-12
    )


def test_skin_does_not_change_the_energy():
    atoms = _atoms()
    for cls in (EMT,):
        reference = cls().energy(atoms)
        assert cls(skin=0.6).energy(atoms) == pytest.approx(
            reference, rel=1e-12
        )


def test_skin_reuses_table_for_small_moves():
    atoms = _atoms()
    calc = EMT(skin=0.6)
    first = calc._table(atoms)
    atoms.positions[0, 0] += 0.05  # below skin / 2
    assert calc._table(atoms) is first


def test_skin_rebuilds_after_large_move():
    atoms = _atoms()
    calc = EMT(skin=0.6)
    first = calc._table(atoms)
    atoms.positions[0, 0] += 0.5  # above skin / 2
    assert calc._table(atoms) is not first


def test_skin_with_kim_lj_per_pair_cutoff():
    pytest.importorskip("ase")
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    from arrayff.models import LennardJones

    reference = LennardJones().energy(atoms)
    assert LennardJones(skin=0.7).energy(atoms) == pytest.approx(
        reference, rel=1e-12
    )


def test_models_clear_cache_keep_compiled() -> None:
    from arrayff.models import DFTD3, MEAM
    from arrayff.models.electrostatics import PQEq, QEq

    pqeq = PQEq(preset="universal")
    pqeq.clear_neighbor_cache()
    pqeq.clear_cache(keep_compiled=True)

    meam = MEAM("library.meam", "Cu.meam")
    meam.clear_neighbor_cache()
    meam.clear_cache(keep_compiled=True)

    qeq = QEq(chi={1: 4.5, 8: 8.7}, J={1: 12.0, 8: 13.0})
    qeq.clear_cache(keep_compiled=True)

    d3 = DFTD3()
    d3.clear_cache(keep_compiled=True)


def test_dftd3_torch_clear_cache_keep_compiled() -> None:
    pytest.importorskip("torch")
    from arrayff.models.dispersion._torch import DFTD3Torch

    d3_t = DFTD3Torch()
    d3_t.clear_cache(keep_compiled=True)
