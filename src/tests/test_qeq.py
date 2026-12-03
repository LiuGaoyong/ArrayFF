"""QEq: charge conservation, symmetry, forces and backends."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.models.electrostatics import QEq
from arrayff.models.electrostatics.qeq import KE
from arrayff.core.exceptions import AccuracyWarning

# Shielded-kernel periodic tests exercise the approximation on purpose.
pytestmark = pytest.mark.filterwarnings(
    "ignore::arrayff.core.exceptions.AccuracyWarning"
)

PARAMS = dict(
    chi={8: 8.5, 1: 4.5},
    J={8: 10.0, 1: 12.0},
    shielding=1.0,
)


def _water():
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


def test_charge_conservation():
    charges = QEq(**PARAMS).charges(_water())
    assert charges.sum() == pytest.approx(0.0, abs=1e-10)


def test_symmetric_dimer_has_equal_charges():
    dimer = Atoms("H2", positions=[[0, 0, 0], [1.4, 0, 0]])
    charges = QEq(chi=4.5, J=12.0, shielding=1.0).charges(dimer)
    assert charges[0] == pytest.approx(charges[1], abs=1e-12)
    assert charges.sum() == pytest.approx(0.0, abs=1e-12)


def test_total_charge_constraint():
    charges = QEq(**PARAMS, q_total=1.0).charges(_water())
    assert charges.sum() == pytest.approx(1.0, abs=1e-10)


def test_forces_match_finite_differences():
    atoms = _water()
    calc = QEq(**PARAMS)
    _, forces = calc.energy_and_forces(atoms)
    step = 1e-5
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            moved = atoms.copy()
            moved.positions[atom, axis] += step
            plus = calc.energy(moved)
            moved.positions[atom, axis] -= 2 * step
            minus = calc.energy(moved)
            numeric[atom, axis] = -(plus - minus) / (2 * step)
    np.testing.assert_allclose(forces, numeric, atol=1e-6)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backends_agree(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _water()
    reference = QEq(**PARAMS).charges(atoms)
    charges = QEq(**PARAMS, backend=backend).charges(atoms)
    np.testing.assert_allclose(charges, reference, atol=1e-9)


# -- periodic (Ewald) ---------------------------------------------------------
MADELUNG_NACL = 1.747564594633
SALT = dict(chi={11: 2.8, 17: 8.3}, J={11: 6.0, 17: 9.4})


def _salt(rattle=0.0):
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    if rattle:
        atoms.rattle(rattle, seed=3)
    return atoms


def _point_charge_energy(calc, atoms, charges):
    arrays, static = calc._setup(atoms)
    matrix, _ = calc._matrix(arrays.positions, arrays.cell, arrays, static)
    return 0.5 * charges @ np.asarray(matrix) @ charges


def test_shielded_periodic_warns_once():
    calc = QEq(**SALT)
    with pytest.warns(AccuracyWarning, match="gaussian"):
        calc.energy(_salt())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calc.energy(_salt())
        QEq(**SALT, kernel="gaussian").energy(_salt())
        QEq(**PARAMS).energy(_water())


@pytest.mark.parametrize("kernel,lam", [("gaussian", 0.05), ("shielded", 1e-4)])
@pytest.mark.parametrize("ewald_cutoff", [6.0, 9.0, 12.0])
def test_madelung_constant(kernel, lam, ewald_cutoff):
    """Point charges (lambda -> 0) reproduce the rock-salt Madelung sum."""
    a = 5.64
    atoms = _salt()
    charges = np.where(atoms.numbers == 11, 1.0, -1.0)
    calc = QEq(
        chi=0.0,
        J=0.0,
        shielding=lam,
        kernel=kernel,
        ewald_cutoff=ewald_cutoff,
        ewald_accuracy=1e-8,
    )
    energy = _point_charge_energy(calc, atoms, charges)
    madelung = -energy / 4 / (KE / (a / 2))
    assert madelung == pytest.approx(MADELUNG_NACL, abs=1e-7)


def test_ewald_independent_of_splitting():
    atoms = _salt(rattle=0.1)
    results = [
        QEq(
            **SALT, kernel="gaussian", ewald_cutoff=rc, ewald_accuracy=1e-10
        ).evaluate(atoms, properties=("energy", "forces", "charges"))
        for rc in (7.0, 11.0)
    ]
    assert results[0]["energy"] == pytest.approx(
        results[1]["energy"], abs=1e-7
    )
    np.testing.assert_allclose(
        results[0]["charges"], results[1]["charges"], atol=1e-8
    )
    np.testing.assert_allclose(
        results[0]["forces"], results[1]["forces"], atol=1e-6
    )


@pytest.mark.parametrize("kernel", ["gaussian", "shielded"])
def test_periodic_forces_match_finite_differences(kernel):
    atoms = _salt(rattle=0.1)
    calc = QEq(**SALT, kernel=kernel)
    _, forces = calc.energy_and_forces(atoms)
    step = 1e-5
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            moved = atoms.copy()
            moved.positions[atom, axis] += step
            plus = calc.energy(moved)
            moved.positions[atom, axis] -= 2 * step
            minus = calc.energy(moved)
            numeric[atom, axis] = -(plus - minus) / (2 * step)
    np.testing.assert_allclose(forces, numeric, atol=1e-5)


@pytest.mark.parametrize("kernel", ["gaussian", "shielded"])
@pytest.mark.parametrize("response", ["frozen", "relaxed"])
def test_periodic_analytic_autodiff_and_fd_agree(kernel, response):
    pytest.importorskip("autograd")
    atoms = _salt(rattle=0.1)
    atoms.set_cell(atoms.cell.array @ [[1, 0.05, 0], [0, 1, 0], [0, 0.1, 1]],
                   scale_atoms=True)
    calc = QEq(**SALT, kernel=kernel, charge_response=response)
    analytic = calc.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="analytic"
    )
    autodiff = calc.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    numeric = calc.stress(atoms, method="finite-difference")
    assert analytic["energy"] == pytest.approx(autodiff["energy"], rel=1e-12)
    for name in ("forces", "stress"):
        np.testing.assert_allclose(analytic[name], autodiff[name], atol=1e-8)
    np.testing.assert_allclose(analytic["stress"], numeric, atol=1e-6)


def test_charged_cell_uses_background_and_conserves_charge():
    atoms = _salt(rattle=0.1)
    calc = QEq(**SALT, kernel="gaussian", q_total=1.0)
    result = calc.evaluate(atoms, properties=("charges", "stress"))
    assert result["charges"].sum() == pytest.approx(1.0, abs=1e-10)
    numeric = calc.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(result["stress"], numeric, atol=1e-6)


def test_shielded_periodic_converges_with_cutoff():
    """The approximate shielding remainder converges for fixed charges."""
    atoms = _salt(rattle=0.1)
    charges = np.where(atoms.numbers == 11, 0.5, -0.5)
    energies = [
        _point_charge_energy(
            QEq(chi=0.0, J=0.0, shielded_cutoff=rc), atoms, charges
        )
        for rc in (24.0, 36.0)
    ]
    assert energies[0] == pytest.approx(energies[1], abs=1e-3)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_periodic_backends_agree(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _salt(rattle=0.1)
    props = ("energy", "forces", "stress", "charges")
    reference = QEq(**SALT, kernel="gaussian").evaluate(atoms, properties=props)
    other = QEq(**SALT, kernel="gaussian", backend=backend).evaluate(
        atoms, properties=props
    )
    assert other["energy"] == pytest.approx(reference["energy"], rel=1e-10)
    for name in ("forces", "stress", "charges"):
        np.testing.assert_allclose(other[name], reference[name], atol=1e-8)


def test_gaussian_kernel_cluster():
    pytest.importorskip("autograd")
    atoms = _water()
    calc = QEq(**PARAMS, kernel="gaussian")
    charges = calc.charges(atoms)
    assert charges.sum() == pytest.approx(0.0, abs=1e-10)
    analytic = calc.energy_and_forces(atoms, method="analytic")
    autodiff = calc.energy_and_forces(atoms, method="autodiff")
    np.testing.assert_allclose(analytic[1], autodiff[1], atol=1e-9)


def test_invalid_kernel():
    with pytest.raises(ValueError, match="kernel"):
        QEq(**PARAMS, kernel="coulomb")
