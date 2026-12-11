"""String potential specs: registry, ASE calculator and optimize helpers."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.interfaces.ase import ArrayFFCalculator, LJCalculator
from arrayff.models import EMT, CompositePotential, LennardJones
from arrayff.models.electrostatics import QEq
from arrayff.models.registry import build_potential, parse_spec

QEQ = {"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}}
LJ = {"sigma": 3.0, "epsilon": 0.01, "cutoff": 6.0}


def _water():
    return Atoms(
        "OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]
    )


def test_parse_spec_normalises_names():
    assert parse_spec("EMT + QEq") == ("emt", "qeq")
    assert parse_spec("lennard-jones") == ("lj",)


@pytest.mark.parametrize(
    "spec,error",
    [
        ("emt+", ValueError),
        ("lj+lj", ValueError),
        ("nope", KeyError),
    ],
)
def test_parse_spec_rejects_bad_specs(spec, error):
    with pytest.raises(error):
        parse_spec(spec)


def test_single_component_takes_flat_options():
    calc = build_potential("lj", **LJ)
    assert isinstance(calc, LennardJones)
    assert calc.cutoff == 6.0


def test_composite_spec_matches_manual_sum():
    atoms = _water()
    built = build_potential("lj+qeq", lj=LJ, qeq=QEQ)
    assert isinstance(built, CompositePotential)
    manual = LennardJones(**LJ) + QEq(**QEQ)
    assert built.energy(atoms) == pytest.approx(manual.energy(atoms))


def test_shared_options_follow_signatures():
    built = build_potential(
        "lj+qeq", lj=LJ, qeq=QEQ, skin=0.3, max_neighbors=32
    )
    lj, qeq = built.components
    assert lj.skin == 0.3
    assert qeq.skin == 0.3
    assert lj.max_neighbors == 32
    # QEq's constructor has no ``max_neighbors``: the option is not routed.
    assert qeq.max_neighbors is None


def test_flat_options_are_ambiguous_for_composites():
    with pytest.raises(TypeError, match="per component"):
        build_potential("lj+qeq", sigma=3.0)


def test_unknown_option_lists_accepted_ones():
    with pytest.raises(TypeError, match="accepted options"):
        build_potential("emt", sigma=3.0)


def test_calculator_from_spec_matches_potential():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.02, seed=3)
    atoms.calc = ArrayFFCalculator("emt", skin=0.0)
    np.testing.assert_allclose(
        atoms.get_forces(), EMT().energy_and_forces(atoms)[1], atol=1e-12
    )
    assert atoms.calc.parameters["potential"] == "emt"
    assert atoms.calc.parameters["skin"] == 0.0


def test_calculator_composite_spec_exposes_charges():
    atoms = _water()
    atoms.calc = ArrayFFCalculator("lj+qeq", lj=LJ, qeq=QEQ)
    atoms.get_potential_energy()
    assert atoms.calc.results["charges"].sum() == pytest.approx(0.0, abs=1e-10)


def test_calculator_rejects_unknown_options():
    with pytest.raises(TypeError):
        ArrayFFCalculator("emt", not_an_option=1)


def test_deprecated_calculator_warns():
    with pytest.warns(DeprecationWarning, match="ArrayFFCalculator"):
        LJCalculator()


def test_neb_builds_one_calculator_per_image():
    from arrayff.optimize._neb import call_neb_raw

    images = [
        Atoms("Ar2", positions=[[0, 0, 0], [3.8 + 0.1 * k, 0, 0]])
        for k in range(3)
    ]
    factory = functools.partial(ArrayFFCalculator, "lj", **LJ)
    call_neb_raw(images, factory, climb=False, max_steps=1, fmax=1.0)
    calcs = {id(image.calc) for image in images}
    assert len(calcs) == 3
    assert all(isinstance(image.calc, ArrayFFCalculator) for image in images)


def test_optimization_accepts_spec_string():
    from arrayff.optimize import call_optimization

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.05, seed=1)
    result = call_optimization(atoms, "emt", max_steps=5, fmax=0.5)
    assert isinstance(result.latest.calc.results["energy"], float)
