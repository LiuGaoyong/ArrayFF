"""Additive composite potentials."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from arrayff.models.electrostatics import QEq
from arrayff.models import LennardJones
from arrayff.models.composite import CompositePotential

# The periodic water box uses QEq's default (shielded) kernel.
pytestmark = pytest.mark.filterwarnings(
    "ignore::arrayff.core.exceptions.AccuracyWarning"
)


def _lj():
    return LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032)


def _water():
    return Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
        cell=[6, 6, 6],
        pbc=True,
    )


def test_energy_and_forces_add():
    atoms = _water()
    lj = _lj()
    qeq = QEq(chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0})
    composite = lj + qeq
    assert isinstance(composite, CompositePotential)
    assert composite.supports_charges
    energy, forces = composite.energy_and_forces(atoms)
    ref_energy = lj.energy(atoms) + qeq.energy(atoms)
    ref_forces = (
        lj.energy_and_forces(atoms)[1] + qeq.energy_and_forces(atoms)[1]
    )
    assert energy == pytest.approx(ref_energy, rel=1e-12)
    np.testing.assert_allclose(forces, ref_forces, atol=1e-10)
    np.testing.assert_allclose(composite.charges(atoms), qeq.charges(atoms))
    np.testing.assert_allclose(
        composite.stress(atoms),
        lj.stress(atoms) + qeq.stress(atoms),
        atol=1e-10,
    )


def test_shared_neighbor_table_matches_separate_evaluations():
    from ase.build import bulk

    from arrayff.models import EMT

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=1)
    short = LennardJones(cutoff=5.0, sigma=2.4, epsilon=0.1)
    long = LennardJones(cutoff=8.0, sigma=2.4, epsilon=0.05)
    composite = short + long + EMT()
    energy, forces = composite.energy_and_forces(atoms)
    ref_e = short.energy(atoms) + long.energy(atoms) + EMT().energy(atoms)
    ref_f = (
        short.energy_and_forces(atoms)[1]
        + long.energy_and_forces(atoms)[1]
        + EMT().energy_and_forces(atoms)[1]
    )
    assert energy == pytest.approx(ref_e, rel=1e-12)
    np.testing.assert_allclose(forces, ref_f, atol=1e-8)
    assert composite._shared is not None


def _shared_case(**options):
    from ase.build import bulk

    from arrayff.models import EMT

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=1)
    parts = (
        LennardJones(cutoff=5.0, sigma=2.4, epsilon=0.1, **options),
        EMT(**options),
    )
    return atoms, parts


@pytest.mark.parametrize("layout", ["edges", "padded"])
def test_shared_table_on_torch_backend(layout):
    pytest.importorskip("torch")
    atoms, parts = _shared_case(backend="torch")
    parts[0].layout = layout
    composite = parts[0] + parts[1]
    energy, forces = composite.energy_and_forces(atoms)
    _, reference = _shared_case()
    ref_e = sum(part.energy(atoms) for part in reference)
    ref_f = sum(part.energy_and_forces(atoms)[1] for part in reference)
    assert energy == pytest.approx(ref_e, rel=1e-10)
    np.testing.assert_allclose(forces, ref_f, atol=1e-8)


def test_shared_views_follow_wraps_and_rebuilds():
    atoms, parts = _shared_case()
    composite = parts[0] + parts[1]
    composite.energy(atoms)
    view = composite._views[id(parts[0])]
    composite.energy(atoms)
    assert composite._views[id(parts[0])] is view  # reused, not refiltered
    for moved in (
        # A wrap fixes the shared shifts in place: views must be refreshed.
        lambda a: (a.positions.__setitem__(0, a.positions[0] + a.cell[0])),
        # A real move beyond skin/2 rebuilds the shared table.
        lambda a: a.positions.__setitem__((1, 0), a.positions[1, 0] + 0.6),
    ):
        moved(atoms)
        atoms.wrap()
        _, fresh = _shared_case()
        expected = sum(part.energy(atoms) for part in fresh)
        assert composite.energy(atoms) == pytest.approx(expected, rel=1e-12)


def test_composite_flatten_and_sum():
    lj = _lj()
    qeq = QEq(chi=4.5, J=12.0)
    composite = lj + qeq + lj
    assert len(composite.components) == 3
    summed = sum([lj, qeq])
    assert isinstance(summed, CompositePotential)
    assert len(summed.components) == 2


def test_charge_component_constraint():
    q1 = QEq(chi=4.5, J=12.0)
    q2 = QEq(chi=4.5, J=12.0)
    with pytest.raises(ValueError, match="at most one charge"):
        _ = q1 + q2


def test_backend_mismatch_rejected():
    pytest.importorskip("torch")
    lj = _lj()
    qeq = QEq(chi=4.5, J=12.0, backend="torch")
    with pytest.raises(TypeError, match="backend"):
        _ = lj + qeq


def test_calculator_drives_composite():
    from arrayff.models import ArrayFFCalculator

    atoms = _water()
    atoms.calc = ArrayFFCalculator(
        _lj() + QEq(chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0})
    )
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    assert atoms.calc.results["charges"].shape == (3,)
    assert atoms.get_forces().shape == (3, 3)


def test_shared_table_with_mixed_skins_stays_exact():
    """The shared table follows the smallest skin of the components.

    With the largest skin, MEAM (skin 0.2) kept pruned triplets after moves
    far beyond its own skin and its energy went wrong by ~100 eV.
    """
    from ase.build import bulk

    from arrayff.models.meam import MEAM
    from arrayff.models.pairwise.lj import LennardJones

    data = "src/tests/data/meam/"
    lib, cu = data + "library.meam", data + "Cu.meam"
    props = ("energy", "forces", "stress")
    atoms = bulk("Cu", "fcc", a=3.4, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.35, seed=1)
    both = MEAM(lib, cu, ("Cu",), skin=0.2) + LennardJones(
        epsilon=0.0, sigma=2.3, cutoff=3.0, skin=2.0
    )
    both.evaluate(atoms, properties=props)
    start = atoms.positions.copy()
    rng = np.random.default_rng(5)
    for _ in range(3):
        step = rng.normal(size=start.shape)
        step *= 0.99 / np.linalg.norm(step, axis=1)[:, None]
        atoms.positions = start + step
        got = both.evaluate(atoms, properties=props)
        ref = MEAM(lib, cu, ("Cu",), skin=0.0).evaluate(atoms, properties=props)
        for name in props:
            np.testing.assert_allclose(got[name], ref[name], atol=1e-10)
