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


@pytest.mark.parametrize("method", ["analytic", "autodiff"])
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backends_agree(backend, method):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _atoms("mixture")
    result = ReaxFF(FFIELD, backend=backend).evaluate(
        atoms, properties=("energy", "forces", "stress"), method=method
    )
    assert result["energy"] == pytest.approx(
        float(REFERENCE["mixture_energy"]), abs=1e-9
    )
    np.testing.assert_allclose(
        result["forces"], REFERENCE["mixture_forces"], atol=1e-9
    )
    np.testing.assert_allclose(
        result["stress"], REFERENCE["mixture_stress"], atol=1e-7
    )


#: Terms that share one kernel (their derivatives are computed together).
GROUPS = (
    ("bond",),
    ("atom",),
    ("lone_pair",),
    ("angle", "penalty", "coalition"),
    ("torsion", "conjugation"),
    ("hbond",),
    ("vdw",),
    ("coulomb",),
)


def _perturbed(name: str, scale: float, seed: int) -> Atoms:
    atoms = _atoms(name)
    centre = atoms.positions.mean(axis=0)
    atoms.positions = centre + (atoms.positions - centre) * scale
    atoms.rattle(0.08, seed=seed)
    return atoms


@pytest.mark.parametrize("name", CASES)
def test_analytic_terms_match_autodiff(calc, name):
    """Each term's closed-form ``dE/dR`` against autograd of that term."""
    from arrayff.core import ad
    from arrayff.models.reaxff.model import KCAL

    pytest.importorskip("autograd")
    system, nbrs, params = calc._context(_atoms(name))
    for only in GROUPS:
        _, gradient, view = calc.energy_gradient(system, nbrs, params, only)
        forces = np.asarray(view.to_atoms(gradient)) - np.stack(
            [
                np.bincount(view.neighbour, gradient[:, k], system.n_atoms)
                for k in range(3)
            ],
            axis=-1,
        )

        def energy(positions, only=only):
            terms = calc.energy_terms(
                system.replace(positions=positions), nbrs, params, only
            )
            return KCAL * sum(terms.values())

        expected = -np.asarray(ad.grad(energy)(system.positions))
        np.testing.assert_allclose(forces, expected, atol=1e-9, err_msg=only)


@pytest.mark.parametrize("scale", [0.85, 1.0, 1.15])
@pytest.mark.parametrize("name", ["ch3ch2oh", "hcooh", "mixture", "c2"])
def test_analytic_forces_and_stress_match_autodiff(calc, name, scale):
    pytest.importorskip("autograd")
    props = ("energy", "forces", "stress")
    for seed in range(2):
        atoms = _perturbed(name, scale, seed)
        analytic = calc.evaluate(atoms, properties=props, method="analytic")
        autodiff = calc.evaluate(atoms, properties=props, method="autodiff")
        assert analytic["energy"] == pytest.approx(
            autodiff["energy"], abs=1e-10
        )
        for key in ("forces", "stress"):
            np.testing.assert_allclose(
                analytic[key], autodiff[key], atol=1e-9, err_msg=key
            )


def test_analytic_forces_and_stress_match_finite_differences():
    """Without charges (their response is frozen, as in LAMMPS)."""
    calc = ReaxFF(FFIELD, charges="none")
    atoms = _perturbed("hcooh", 1.0, 3)
    atoms.set_cell(np.eye(3) * 7.0, scale_atoms=False)
    atoms.center()
    result = calc.evaluate(
        atoms, properties=("forces", "stress"), method="analytic"
    )
    step = 1e-5
    for atom in range(len(atoms)):
        for axis in range(3):
            moved = []
            for sign in (1.0, -1.0):
                trial = atoms.copy()
                trial.positions[atom, axis] += sign * step
                moved.append(calc.energy(trial))
            numeric = -(moved[0] - moved[1]) / (2.0 * step)
            assert result["forces"][atom, axis] == pytest.approx(
                numeric, abs=1e-6
            )
    volume = atoms.get_volume()
    cell = atoms.cell.array.copy()
    for i in range(3):
        for j in range(3):
            moved = []
            for sign in (1.0, -1.0):
                deform = np.eye(3)
                deform[i, j] += sign * step
                trial = atoms.copy()
                trial.set_cell(cell @ deform, scale_atoms=True)
                moved.append(calc.energy(trial))
            numeric = (moved[0] - moved[1]) / (2.0 * step) / volume
            assert result["stress"][i, j] == pytest.approx(
                numeric, abs=1e-7
            ), (i, j)


def test_analytic_is_the_default_path(calc, monkeypatch):
    from arrayff.models.reaxff import model as reaxff_model

    calls = {"n": 0}
    original = reaxff_model.bond_order_backward

    def counted(*args):
        calls["n"] += 1
        return original(*args)

    monkeypatch.setattr(reaxff_model, "bond_order_backward", counted)
    calc.evaluate(_atoms("co"), properties=("energy", "forces", "stress"))
    assert calls["n"] == 1
    with pytest.raises(ValueError, match="computed together"):
        system, nbrs, params = calc._context(_atoms("co"))
        calc.energy_gradient(system, nbrs, params, ("angle",))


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
    for section in ("general", "atom", "bond", "angle"):
        gradient = module.ffield_params[section].grad
        assert float(gradient.abs().sum()) > 0.0, section
    _ = torch


def test_ffield_write_read_round_trip(tmp_path):
    from arrayff.io.reaxff_ffield import read_ffield, write_ffield

    original = read_ffield(FFIELD)
    path = tmp_path / "ffield.out"
    write_ffield(original, path)
    again = read_ffield(path)
    np.testing.assert_array_equal(again.general, original.general)
    assert again.elements == original.elements
    for name in ("atoms", "bonds", "offdiagonal", "torsions", "hbonds"):
        assert getattr(again, name) == getattr(original, name), name
    assert again.angles == original.angles
    reference = ReaxFF(FFIELD).energy(_atoms("ch3ch2oh"))
    assert ReaxFF(path).energy(_atoms("ch3ch2oh")) == pytest.approx(
        reference, rel=1e-14, abs=1e-12
    )


def _perturbed_module(**kwargs):
    torch = pytest.importorskip("torch")
    from arrayff.models.reaxff._torch import ReaxFFTorch

    module = ReaxFFTorch(FFIELD, [1, 6, 8], **kwargs)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in module.ffield_params.values():
            noise = torch.randn(
                parameter.shape, generator=generator, dtype=parameter.dtype
            )
            parameter.mul_(1.0 + 1e-3 * noise)
    return module


def test_reaxff_torch_untrained_matches_reaxff():
    pytest.importorskip("torch")
    from arrayff.models.reaxff._torch import ReaxFFTorch

    atoms = _atoms("ch3ch2oh")
    props = ("energy", "forces", "charges")
    reference = ReaxFF(FFIELD).evaluate(atoms, properties=props)
    result = ReaxFFTorch(FFIELD, [1, 6, 8]).evaluate(atoms, properties=props)
    assert result["energy"] == pytest.approx(reference["energy"], abs=1e-10)
    for name in props[1:]:
        np.testing.assert_allclose(result[name], reference[name], atol=1e-10)


def test_reaxff_torch_export_reproduces_module(tmp_path):
    """A trained state written to ffield and read back gives the same model."""
    from arrayff.io.reaxff_ffield import write_ffield

    module = _perturbed_module()
    path = tmp_path / "trained.ffield"
    write_ffield(module.as_parameters(), path)
    for name in ("ch3ch2oh", "water_dimer", "mixture"):
        atoms = _atoms(name)
        expected = module.evaluate(atoms, properties=("energy", "forces"))
        exported = ReaxFF(path).evaluate(atoms, properties=("energy", "forces"))
        assert exported["energy"] == pytest.approx(
            expected["energy"], rel=1e-12, abs=1e-10
        ), name
        np.testing.assert_allclose(
            exported["forces"], expected["forces"], atol=1e-9, err_msg=name
        )


def test_reaxff_torch_steps_leave_its_force_field_untouched():
    """In-place parameter updates must not rewrite ``module.forcefield``.

    Regression: the general parameters once shared memory with the parsed
    file, so a step silently moved the frozen taper radius ``swb`` too.
    """
    from arrayff.io.reaxff_ffield import read_ffield

    pristine = read_ffield(FFIELD)
    module = _perturbed_module()
    np.testing.assert_array_equal(module.forcefield.general, pristine.general)
    for symbol in ("C", "H", "O"):
        assert module.forcefield.atoms[symbol] == pristine.atoms[symbol]
    assert module.forcefield.bonds == pristine.bonds


def test_reaxff_torch_parameter_gradients_match_finite_differences():
    import torch

    module = _perturbed_module(charges="none")
    atoms = _atoms("ch3ch2oh")

    def energy() -> torch.Tensor:
        return module(atoms)

    names = list(module.ffield_params)
    grads = torch.autograd.grad(
        energy(), [module.ffield_params[n] for n in names]
    )
    checked = 0
    for name, gradient in zip(names, grads):
        flat = module.ffield_params[name].view(-1)
        order = torch.argsort(gradient.view(-1).abs(), descending=True)
        for index in order[:3].tolist():
            original = float(flat[index].detach())
            step = 1e-6 * max(1.0, abs(original))
            with torch.no_grad():
                flat[index] = original + step
            high = float(energy().detach())
            with torch.no_grad():
                flat[index] = original - step
            low = float(energy().detach())
            with torch.no_grad():
                flat[index] = original
            numeric = (high - low) / (2.0 * step)
            assert float(gradient.view(-1)[index]) == pytest.approx(
                numeric, rel=1e-5, abs=1e-6
            ), (name, index)
            checked += abs(numeric) > 1e-6
    assert checked >= 15
