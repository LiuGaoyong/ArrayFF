"""ASE calculator adapters."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT as AseEMT

from arrayff import ArrayFFCalculator
from arrayff.models import EMT, LennardJones


def test_lj_calculator_matches_potential():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    reference = LennardJones()
    atoms.calc = ArrayFFCalculator("lj")
    assert atoms.get_potential_energy() == pytest.approx(
        reference.energy(atoms), rel=1e-12
    )
    np.testing.assert_allclose(
        atoms.get_forces(), reference.energy_and_forces(atoms)[1], atol=1e-12
    )


def test_emt_calculator_matches_ase():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    atoms.calc = ArrayFFCalculator("emt")
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert energy == pytest.approx(EMT().energy(atoms), abs=1e-12)
    atoms.calc = AseEMT()
    assert energy == pytest.approx(atoms.get_potential_energy(), abs=1e-10)
    np.testing.assert_allclose(forces, atoms.get_forces(), atol=1e-10)


def test_qeq_calculator_exposes_charges():
    from ase import Atoms

    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    atoms.calc = ArrayFFCalculator(
        "qeq", chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0}
    )
    atoms.get_potential_energy()
    charges = atoms.calc.results["charges"]
    assert charges.shape == (3,)
    assert charges.sum() == pytest.approx(0.0, abs=1e-10)


def test_calculator_runs_optimizer_step():
    from ase.optimize import FIRE

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.05, seed=1)
    atoms.calc = ArrayFFCalculator("emt")
    initial = atoms.get_potential_energy()
    FIRE(atoms, logfile=None).run(steps=3)
    assert atoms.get_potential_energy() < initial


def test_calculator_properties_are_dynamic():
    from ase.build import bulk

    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    atoms.calc = ArrayFFCalculator("lj")
    assert "charges" not in atoms.calc.implemented_properties
    atoms.get_potential_energy()
    assert "forces" not in atoms.calc.results


def test_calculator_free_energy_reset_external_ase_and_composite_caps():
    """Regressions: ArrayFFCalculator exposes free_energy and clears cache on
    reset(); ExternalASEPotential preserves initial_charges/arrays without
    mutating calculator.atoms in place; CompositePotential computes
    capabilities from its components.
    """
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from arrayff.models.composite import CompositePotential
    from arrayff.models.electrostatics import QEq
    from arrayff.models.external import ExternalASEPotential
    from arrayff.models.pairwise import LennardJones

    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    calc = ArrayFFCalculator("lj")
    atoms.calc = calc
    assert "free_energy" in calc.implemented_properties
    e_fc = atoms.get_potential_energy(force_consistent=True)
    assert e_fc == pytest.approx(atoms.get_potential_energy())
    assert calc.potential._neighbors._value is not None
    calc.reset()
    assert calc.potential._neighbors._value is None

    # ExternalASEPotential: calculator storing self.atoms by reference must
    # still detect position & initial_charge updates on subsequent steps!
    class _RefCalc(Calculator):
        implemented_properties = ("energy", "forces")

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=None
        ):
            self.atoms = atoms  # deliberately stores reference without copy
            q = atoms.get_initial_charges()
            pos = atoms.positions
            self.results = {
                "energy": float(np.sum(pos**2) + np.sum(q)),
                "forces": -2.0 * pos,
            }

    ext = ExternalASEPotential(_RefCalc())
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mol.set_initial_charges([0.5, -0.2])
    mol.set_array("mol-id", np.array([1, 2], dtype=int))
    e0 = ext.energy(mol)
    assert e0 == pytest.approx(1.0 + 0.3)
    mol.positions[1, 0] = 2.0
    mol.set_initial_charges([0.8, 0.2])
    e1 = ext.energy(mol)
    assert e1 == pytest.approx(4.0 + 1.0)

    # CompositePotential capabilities reflect its components.
    lj = LennardJones(sigma=3.4, epsilon=0.01, cutoff=8.0, backend="numpy")
    qeq = QEq(chi={1: 4.5, 8: 8.5}, J={1: 12.0, 8: 10.0}, backend="numpy")
    comp = CompositePotential([lj, qeq])
    assert comp.capabilities.analytic_forces is True
    assert comp.capabilities.analytic_stress is True
    assert comp.capabilities.per_atom_energy is False
    assert comp.capabilities.produces_charges is True
    assert comp.capabilities.batched is False
