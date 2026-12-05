"""PQEq: conservation, shell balance, forces, the QEq limit, induced dipoles."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.models.electrostatics import QEq
from arrayff.models.electrostatics.pqeq import (
    PQEq,
    _kernel_derivatives,
    _pair_beta,
)

_OH = dict(
    chi={1: 4.5, 8: 8.5},
    J={1: 12.0, 8: 10.0},
    radius={1: 0.35, 8: 0.30},
    spring={1: 300.0, 8: 400.0},
    charge={1: 1.0, 8: 6.0},
)


def _hydroxyl() -> Atoms:
    return Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])


def test_charge_conservation_and_shell_balance():
    atoms = _hydroxyl()
    model = PQEq(**_OH)
    charges, displacement = model.relax(atoms)
    assert charges.sum() == pytest.approx(0.0, abs=1e-10)
    gradient, _ = model._shell_step(atoms, displacement, charges)
    assert np.max(np.abs(gradient)) < 1e-8


def test_forces_match_finite_differences():
    atoms = _hydroxyl()
    model = PQEq(**_OH, solver_method="dense")
    forces = model.energy_and_forces(atoms)[1]
    step = 1e-5
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            plus = atoms.copy()
            minus = atoms.copy()
            plus.positions[atom, axis] += step
            minus.positions[atom, axis] -= step
            numeric[atom, axis] = -(model.energy(plus) - model.energy(minus))
            numeric[atom, axis] /= 2.0 * step
    np.testing.assert_allclose(forces, numeric, atol=1e-6)


def test_cg_matches_dense():
    atoms = _hydroxyl()
    dense = PQEq(**_OH, solver_method="dense").charges(atoms)
    iterative = PQEq(**_OH, solver_method="cg").charges(atoms)
    np.testing.assert_allclose(iterative, dense, atol=1e-8)


def test_infinite_spring_matches_gaussian_qeq():
    atoms = _hydroxyl()
    radius = 0.4
    params = dict(
        chi={1: 4.0, 8: 7.0},
        J={1: 10.0, 8: 10.0},
        radius={1: radius, 8: radius},
        spring={1: 1.0e8, 8: 1.0e8},
        charge={1: 1.0, 8: 1.0},
        lam=0.5,
    )
    model = PQEq(**params, solver_method="dense")
    alpha = params["lam"] / (2.0 * radius**2)
    beta = _pair_beta(alpha, alpha)
    reference = QEq(
        chi=params["chi"],
        J=params["J"],
        kernel="gaussian",
        shielding=1.0 / beta,
    )
    np.testing.assert_allclose(
        model.charges(atoms), reference.charges(atoms), atol=1e-5
    )
    energy = model.energy(atoms)
    assert energy == pytest.approx(reference.energy(atoms), abs=1e-5)


def test_induced_dipole_matches_polarizability():
    field = 0.02
    model = PQEq(
        chi=2.0,
        J=10.0,
        radius=0.4,
        spring=200.0,
        charge=1.0,
        field=(field, 0.0, 0.0),
    )
    atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    _charges, displacement = model.relax(atom)
    alpha_i = model.lam / (2.0 * 0.4**2)
    pair = _pair_beta(alpha_i, alpha_i)
    curvature = _kernel_derivatives(pair, 0.0)[2]
    stiffness = 200.0 - model.ke * curvature
    polarizability = 1.0 / stiffness
    # p = -Z u, parallel to the field.
    dipole = -displacement[0, 0]
    assert dipole == pytest.approx(polarizability * field, rel=1e-6)


def test_pqeq_torch_parameter_gradient():
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _hydroxyl()
    module = PQEqTorch(
        [1, 8],
        chi=_OH["chi"],
        J=_OH["J"],
        spring=_OH["spring"],
        radius=_OH["radius"],
        charge=_OH["charge"],
    )
    energy = module.energy(atoms)
    energy.backward()
    parameters = (module.chi_param, module.raw_J, module.raw_spring)
    analytic = [p.grad.detach().clone() for p in parameters]
    step = 1e-5
    with torch.no_grad():
        for parameter, gradient in zip(parameters, analytic):
            assert float(gradient.abs().sum()) > 0.0
            for index in range(parameter.numel()):
                original = float(parameter[index])
                parameter[index] = original + step
                high = float(module.energy(atoms))
                parameter[index] = original - step
                low = float(module.energy(atoms))
                parameter[index] = original
                numeric = (high - low) / (2.0 * step)
                assert float(gradient[index]) == pytest.approx(
                    numeric, rel=1e-5, abs=1e-7
                )


def _rattled_cell() -> Atoms:
    """Mixed O/H cell: shells are pulled off their cores by neighbours."""
    crystal = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms = Atoms(
        "OH2H", positions=crystal.positions, cell=crystal.cell, pbc=True
    )
    atoms.rattle(0.1, seed=2)
    return atoms


def test_periodic_relax_converges_with_balanced_shells():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    charges, displacement = model.relax(atoms)
    assert charges.sum() == pytest.approx(0.0, abs=1e-8)
    assert np.max(np.linalg.norm(displacement, axis=1)) > 1e-4
    gradient, _ = model._shell_step(atoms, displacement, charges)
    assert np.max(np.abs(gradient)) < 1e-8


def test_periodic_forces_match_finite_differences():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    forces = model.energy_and_forces(atoms)[1]
    step = 1e-5
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            plus = atoms.copy()
            minus = atoms.copy()
            plus.positions[atom, axis] += step
            minus.positions[atom, axis] -= step
            numeric[atom, axis] = -(model.energy(plus) - model.energy(minus))
            numeric[atom, axis] /= 2.0 * step
    np.testing.assert_allclose(forces, numeric, atol=1e-6)


def test_periodic_stress_matches_finite_differences():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    stress = model.evaluate(atoms, properties=("stress",))["stress"]
    numeric = model.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(
        np.reshape(stress, (3, 3)), np.reshape(numeric, (3, 3)), atol=1e-5
    )
