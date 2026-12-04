"""ReaxFF against LAMMPS ``pair_style reaxff`` (term by term)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from ase import Atoms

from arrayff.models.reaxff import TERMS, ReaxFF
from arrayff.models.registry import build_potential

DATA = pathlib.Path(__file__).parent / "data" / "reaxff"
FFIELD = DATA / "ffield.reax.cho"
REFERENCE = np.load(DATA / "reference.npz")
LAMMPS_TERMS = list(REFERENCE["term_names"])
CASES = (
    "ch3ch2oh",
    "co",
    "co2",
    "c2h2",
    "h2co",
    "hcooh",
    "ch3oh",
    "c2",
    "water_dimer",
    "mixture",
)
#: The implementation stages of the plan and the terms they cover.
STAGES = {
    "bonds_vdw_coulomb": ("bond", "vdw", "coulomb", "polarization"),
    "coordination": ("lone_pair", "atom"),
    "angles": ("angle", "penalty", "coalition"),
    "torsions": ("torsion", "conjugation"),
    "hbonds": ("hbond",),
}


def _atoms(name: str) -> Atoms:
    return Atoms(
        numbers=REFERENCE[f"{name}_numbers"],
        positions=REFERENCE[f"{name}_positions"],
        cell=REFERENCE[f"{name}_cell"],
        pbc=True,
    )


@pytest.fixture(scope="module")
def calc():
    return ReaxFF(FFIELD)


def test_stages_cover_every_term():
    covered = {term for terms in STAGES.values() for term in terms}
    assert covered == set(TERMS)


@pytest.mark.parametrize("stage", sorted(STAGES))
@pytest.mark.parametrize("name", CASES)
def test_terms_match_lammps(calc, name, stage):
    components = calc.components(_atoms(name))
    reference = dict(zip(LAMMPS_TERMS, REFERENCE[f"{name}_terms"]))
    for term in STAGES[stage]:
        assert components[term] == pytest.approx(reference[term], abs=1e-9), (
            term
        )


def test_reference_exercises_every_term():
    """The fixtures are only useful if every term is non-zero somewhere."""
    for term in TERMS:
        values = [
            dict(zip(LAMMPS_TERMS, REFERENCE[f"{n}_terms"]))[term]
            for n in CASES
        ]
        assert max(abs(v) for v in values) > 1e-6, term


@pytest.mark.parametrize("name", CASES)
def test_energy_forces_stress_and_charges_match_lammps(calc, name):
    pytest.importorskip("autograd")
    atoms = _atoms(name)
    result = calc.evaluate(
        atoms, properties=("energy", "forces", "stress", "charges")
    )
    assert result["energy"] == pytest.approx(
        float(REFERENCE[f"{name}_energy"]), abs=1e-9
    )
    np.testing.assert_allclose(
        result["forces"], REFERENCE[f"{name}_forces"], atol=1e-9
    )
    np.testing.assert_allclose(
        result["stress"], REFERENCE[f"{name}_stress"], atol=1e-7
    )
    np.testing.assert_allclose(
        result["charges"], REFERENCE[f"{name}_charges"], atol=1e-10
    )


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backends_agree(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _atoms("mixture")
    result = ReaxFF(FFIELD, backend=backend).evaluate(
        atoms, properties=("energy", "forces")
    )
    assert result["energy"] == pytest.approx(
        float(REFERENCE["mixture_energy"]), abs=1e-9
    )
    np.testing.assert_allclose(
        result["forces"], REFERENCE["mixture_forces"], atol=1e-9
    )


def test_analytic_method_is_rejected(calc):
    from arrayff.core.exceptions import ScopeError

    with pytest.raises(ScopeError, match="analytic"):
        calc.evaluate(_atoms("co"), properties=("forces",), method="analytic")


def test_calculator_and_registry():
    from arrayff.interfaces.ase import ArrayFFCalculator

    atoms = _atoms("water_dimer")
    atoms.calc = ArrayFFCalculator("reaxff", ffield=str(FFIELD))
    assert atoms.get_potential_energy() == pytest.approx(
        float(REFERENCE["water_dimer_energy"]), abs=1e-9
    )
    np.testing.assert_allclose(
        atoms.calc.results["charges"],
        REFERENCE["water_dimer_charges"],
        atol=1e-10,
    )


def test_external_charge_model():
    """``charges="none"`` drops Coulomb/polarization for an external model."""
    atoms = _atoms("water_dimer")
    bare = ReaxFF(FFIELD, charges="none")
    components = bare.components(atoms)
    assert components["coulomb"] == components["polarization"] == 0.0
    reference = dict(zip(LAMMPS_TERMS, REFERENCE["water_dimer_terms"]))
    expected = sum(
        v for k, v in reference.items() if k not in ("coulomb", "polarization")
    )
    assert bare.energy(atoms) == pytest.approx(expected, abs=1e-9)
    composite = build_potential(
        "reaxff+qeq",
        reaxff={"ffield": str(FFIELD), "charges": "none"},
        qeq={
            "chi": {8: 8.5, 1: 4.5},
            "J": {8: 10.0, 1: 12.0},
            "kernel": "gaussian",
        },
    )
    assert composite.supports_charges
    assert composite.charges(atoms).shape == (6,)
    with pytest.raises(ValueError, match="at most one charge"):
        build_potential(
            "reaxff+qeq",
            reaxff={"ffield": str(FFIELD)},
            qeq={"chi": 4.5, "J": 12.0},
        )


def test_topology_follows_species_changes(calc):
    """Swapping elements must rebuild the bonded topology."""
    atoms = _atoms("ch3oh")
    calc.energy(atoms)
    swapped = atoms.copy()
    numbers = swapped.numbers.copy()
    o = int(np.flatnonzero(numbers == 8)[0])
    c = int(np.flatnonzero(numbers == 6)[0])
    numbers[[o, c]] = numbers[[c, o]]
    swapped.numbers = numbers
    fresh = ReaxFF(FFIELD).energy(swapped)
    assert calc.energy(swapped) == pytest.approx(fresh, abs=1e-12)


def test_torch_module_matches_and_trains():
    torch = pytest.importorskip("torch")
    from arrayff.interfaces.torch import TorchModel

    atoms = _atoms("water_dimer")
    model = TorchModel("reaxff", species=[1, 8], reaxff={"ffield": str(FFIELD)})
    model.train()
    out = model(atoms)
    assert float(out["energy"].detach()) == pytest.approx(
        float(REFERENCE["water_dimer_energy"]), abs=1e-9
    )
    np.testing.assert_allclose(
        out["forces"].detach().numpy(),
        REFERENCE["water_dimer_forces"],
        atol=1e-9,
    )
    loss = out["energy"].sum() ** 2 + (out["forces"] ** 2).sum()
    loss.backward()
    module = model.component("reaxff")
    assert float(module.tables["pair"]["De_s"].grad.abs().sum()) > 0.0
    assert float(module.tables["atom"]["chi"].grad.abs().sum()) > 0.0
    assert float(module.general.grad.abs().sum()) > 0.0
    _ = torch
