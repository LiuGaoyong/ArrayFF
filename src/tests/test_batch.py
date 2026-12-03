"""Per-atom energies and batched evaluation."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from arrayff import ArrayFFCalculator
from arrayff.core.exceptions import ScopeError
from arrayff.models import EMT, LennardJones
from arrayff.models.electrostatics import QEq

PROPS = ("energy", "forces", "stress", "energies")


def _cu():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.02, seed=1)
    return atoms


def _ni():
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 1, 1))
    atoms.rattle(0.03, seed=2)
    return atoms


def _ar():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=3)
    return atoms


def _matches(batch, index, atoms, reference, offset, count):
    sl = slice(offset, offset + count)
    assert batch["energy"][index] == pytest.approx(reference["energy"])
    np.testing.assert_allclose(
        batch["forces"][sl], reference["forces"], atol=1e-10
    )
    np.testing.assert_allclose(
        batch["stress"][index], reference["stress"], atol=1e-10
    )
    np.testing.assert_allclose(
        batch["energies"][sl], reference["energies"], atol=1e-10
    )
    assert batch["energies"][sl].sum() == pytest.approx(batch["energy"][index])
    assert len(atoms) == count


@pytest.mark.parametrize("layout", ["edges", "padded"])
def test_lj_per_atom_energies_sum(layout):
    atoms = _ar()
    calc = LennardJones(layout=layout)
    energies = calc.energies(atoms)
    assert energies.shape == (len(atoms),)
    assert energies.sum() == pytest.approx(calc.energy(atoms))


def test_emt_per_atom_energies_sum():
    atoms = _cu()
    calc = EMT()
    assert calc.energies(atoms).sum() == pytest.approx(calc.energy(atoms))


def test_qeq_has_no_per_atom_energy():
    atoms = _cu()
    with pytest.raises(ScopeError, match="energies"):
        QEq(chi=4.5, J=12.0).evaluate(atoms, properties=("energies",))


def test_composite_energies_add():
    atoms = _cu()
    first, second = EMT(), EMT(asap_cutoff=True)
    composite = first + second
    energies = composite.evaluate(atoms, properties=("energies",))["energies"]
    np.testing.assert_allclose(
        energies, first.energies(atoms) + second.energies(atoms), atol=1e-12
    )


def test_batch_matches_separate_emt_evaluations():
    structures = (_cu(), _ni())
    calc = EMT()
    batch = calc.evaluate_batch(structures, properties=PROPS)
    assert batch["energy"].shape == (2,)
    assert batch["forces"].shape == (sum(map(len, structures)), 3)
    assert batch["stress"].shape == (2, 3, 3)
    offset = 0
    for index, atoms in enumerate(structures):
        reference = calc.evaluate(atoms, properties=PROPS)
        _matches(batch, index, atoms, reference, offset, len(atoms))
        offset += len(atoms)


def test_batch_matches_separate_lj_evaluations():
    structures = (_ar(), bulk("Ar", "fcc", a=5.4, cubic=True))
    calc = LennardJones(layout="edges")
    batch = calc.evaluate_batch(structures, properties=PROPS)
    offset = 0
    for index, atoms in enumerate(structures):
        reference = calc.evaluate(atoms, properties=PROPS)
        _matches(batch, index, atoms, reference, offset, len(atoms))
        offset += len(atoms)


def test_calculator_exposes_per_atom_energies():
    atoms = _cu()
    atoms.calc = ArrayFFCalculator("emt")
    energies = atoms.calc.get_property("energies", atoms)
    assert energies.shape == (len(atoms),)
    assert energies.sum() == pytest.approx(atoms.get_potential_energy())
    assert "energies" in atoms.calc.implemented_properties
