"""ReaxFF against LAMMPS ``pair_style reaxff`` (term by term)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from ase import Atoms

from arrayff.data import resolve_potential
from arrayff.models.reaxff import TERMS, ReaxFF
from arrayff.models.registry import build_potential

FFIELD = resolve_potential("ffield.reax.cho", "reaxff")
with np.load(pathlib.Path(__file__).with_suffix(".npz")) as _ref:
    REFERENCE = {k: _ref[k] for k in _ref.files}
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
    reference = dict(zip(LAMMPS_TERMS, REFERENCE[f"{name}_terms"], strict=True))
    for term in STAGES[stage]:
        assert components[term] == pytest.approx(reference[term], abs=1e-9), (
            term
        )


def test_reference_exercises_every_term():
    """The fixtures are only useful if every term is non-zero somewhere."""
    for term in TERMS:
        values = [
            dict(zip(LAMMPS_TERMS, REFERENCE[f"{n}_terms"], strict=True))[term]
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
    reference = dict(
        zip(LAMMPS_TERMS, REFERENCE["water_dimer_terms"], strict=True)
    )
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


def test_reaxff_torch_rejects_unknown_elements():
    pytest.importorskip("torch")
    from arrayff.models.reaxff._torch import ReaxFFTorch

    module = ReaxFFTorch(FFIELD, [1, 8])
    with pytest.raises(ValueError, match="built for elements"):
        module.evaluate(_atoms("ch3ch2oh"), properties=("energy",))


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
    torch = pytest.importorskip("torch")

    module = _perturbed_module(charges="none")
    atoms = _atoms("ch3ch2oh")

    def energy() -> torch.Tensor:
        return module(atoms)

    names = list(module.ffield_params)
    grads = torch.autograd.grad(
        energy(), [module.ffield_params[n] for n in names]
    )
    checked = 0
    for name, gradient in zip(names, grads, strict=True):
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


def _finite_difference(calc, atoms, step=1e-5):
    """Forces and stress of ``calc.energy`` by central differences."""
    forces = np.zeros((len(atoms), 3))
    for atom in range(len(atoms)):
        for axis in range(3):
            moved = []
            for sign in (1.0, -1.0):
                trial = atoms.copy()
                trial.positions[atom, axis] += sign * step
                moved.append(calc.energy(trial))
            forces[atom, axis] = -(moved[0] - moved[1]) / (2.0 * step)
    stress = np.zeros((3, 3))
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
            stress[i, j] = (moved[0] - moved[1]) / (2.0 * step)
    return forces, stress / atoms.get_volume()


def test_full_charge_response_matches_finite_differences():
    """``charge_response="relaxed"``: exact derivatives of the energy."""
    calc = ReaxFF(FFIELD, charge_response="relaxed", skin=0.0)
    atoms = _perturbed("ch3ch2oh", 1.0, 4)
    atoms.set_cell(np.eye(3) * 9.0, scale_atoms=False)
    atoms.center()
    result = calc.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="analytic"
    )
    forces, stress = _finite_difference(calc, atoms)
    np.testing.assert_allclose(result["forces"], forces, atol=1e-6)
    np.testing.assert_allclose(result["stress"], stress, atol=1e-6)
    frozen = ReaxFF(FFIELD, skin=0.0).evaluate(
        atoms, properties=("energy", "forces")
    )
    # Same energy; the frozen forces miss the charge response.
    assert frozen["energy"] == pytest.approx(result["energy"], abs=1e-12)
    assert np.abs(frozen["forces"] - forces).max() > 1e-4


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_full_charge_response_analytic_matches_autodiff(backend):
    pytest.importorskip("autograd" if backend == "numpy" else backend)
    calc = ReaxFF(FFIELD, charge_response="relaxed", backend=backend)
    atoms = _perturbed("mixture", 1.0, 1)
    props = ("energy", "forces", "stress", "charges")
    analytic = calc.evaluate(atoms, properties=props, method="analytic")
    autodiff = calc.evaluate(atoms, properties=props, method="autodiff")
    for key in props:
        np.testing.assert_allclose(
            analytic[key], autodiff[key], atol=1e-9, err_msg=key
        )


def test_frozen_charge_response_is_the_default():
    atoms = _perturbed("hcooh", 1.0, 2)
    props = ("energy", "forces", "stress", "charges")
    default = ReaxFF(FFIELD).evaluate(atoms, properties=props)
    frozen = ReaxFF(FFIELD, charge_response="frozen").evaluate(
        atoms, properties=props
    )
    for key in props:
        np.testing.assert_array_equal(default[key], frozen[key])
    with pytest.raises(ValueError, match="charge_response"):
        ReaxFF(FFIELD, charge_response="partial")


def test_full_charge_response_through_the_registry():
    atoms = _atoms("water_dimer")
    model = build_potential(
        "reaxff", ffield=str(FFIELD), charge_response="relaxed"
    )
    assert model.charge_response == "relaxed"
    assert model.energy(atoms) == pytest.approx(
        float(REFERENCE["water_dimer_energy"]), abs=1e-9
    )


def test_reaxff_torch_full_charge_response():
    pytest.importorskip("torch")
    from arrayff.models.reaxff._torch import ReaxFFTorch

    atoms = _atoms("water_dimer")
    props = ("energy", "forces")
    expected = ReaxFF(FFIELD, charge_response="relaxed").evaluate(
        atoms, properties=props
    )
    module = ReaxFFTorch(FFIELD, [1, 8], charge_response="relaxed")
    for method in ("analytic", "autodiff"):
        result = module.evaluate(atoms, properties=props, method=method)
        assert result["energy"] == pytest.approx(
            expected["energy"], abs=1e-10
        )
        np.testing.assert_allclose(
            result["forces"], expected["forces"], atol=1e-9
        )


def _moved_module(changes, **kwargs):
    """A ReaxFFTorch module with ``changes`` applied to its parameters."""
    torch = pytest.importorskip("torch")
    from arrayff.models.reaxff._torch import _ATOM_TRAINED, ReaxFFTorch

    module = ReaxFFTorch(FFIELD, [1, 6, 8], **kwargs)
    with torch.no_grad():
        for section, column, factor, shift in changes:
            parameter = module.ffield_params[section]
            if section == "atom":
                column = _ATOM_TRAINED.index(column)
                parameter[:, column] = parameter[:, column] * factor + shift
            else:
                parameter[column] = parameter[column] * factor + shift
    return module


@pytest.mark.parametrize(
    "case, changes",
    [
        # Longer sigma bonds: the bond radius grows past its first value.
        ("ch3ch2oh", [("atom", "r_s", 1.3, 0.0)]),
        # A lower bond-order cutoff also reaches further.
        ("ch3ch2oh", [("general", 29, 0.2, 0.0)]),
        # A wider taper needs a longer neighbour table.
        ("mixture", [("general", 12, 1.0, 1.0), ("general", 11, 1.0, 0.5)]),
    ],
    ids=["r_s", "bo_cut", "swa_swb"],
)
def test_reaxff_torch_follows_moved_parameters(tmp_path, case, changes):
    """After a large move the module equals a model built from the file."""
    from arrayff.io.reaxff_ffield import write_ffield

    # No skin: every pair that the move turns into a bond candidate lies
    # outside the first tables, so a stale cache would show.
    module = _moved_module([], skin=0.0)
    atoms = _perturbed(case, 1.0, 5)
    props = ("energy", "forces")
    module.evaluate(atoms, properties=props)  # caches the first tables
    module.load_state_dict(_moved_module(changes).state_dict())
    path = tmp_path / "moved.ffield"
    write_ffield(module.as_parameters(), path)
    expected = ReaxFF(path, skin=0.0).evaluate(atoms, properties=props)
    result = module.evaluate(atoms, properties=props)
    assert result["energy"] == pytest.approx(
        expected["energy"], rel=1e-12, abs=1e-10
    )
    np.testing.assert_allclose(result["forces"], expected["forces"], atol=1e-9)
    fresh = ReaxFF(FFIELD).evaluate(atoms, properties=("energy",))
    assert abs(fresh["energy"] - expected["energy"]) > 1e-3


def test_reaxff_torch_cutoff_gradients_match_finite_differences():
    """``bo_cut``, ``swa`` and ``swb`` are trainable.

    ``swa``/``swb`` also move the equilibrated charges, so the exact
    parameter gradient needs ``charge_response="relaxed"``.
    """
    torch = pytest.importorskip("torch")

    from arrayff.models.reaxff.params import GP

    module = _moved_module(
        [("general", GP.swa, 1.0, 0.5)], charge_response="relaxed"
    )
    atoms = _perturbed("mixture", 1.0, 6)
    general = module.ffield_params["general"]

    def energy() -> torch.Tensor:
        return module(atoms)

    (gradient,) = torch.autograd.grad(energy(), [general])
    for index in (GP.bo_cut, GP.swa, GP.swb):
        original = float(general[index].detach())
        step = 1e-5 * max(1.0, abs(original))
        values = []
        for sign in (1.0, -1.0):
            with torch.no_grad():
                general[index] = original + sign * step
            values.append(float(energy().detach()))
        with torch.no_grad():
            general[index] = original
        numeric = (values[0] - values[1]) / (2.0 * step)
        assert abs(numeric) > 1e-6, index
        assert float(gradient[index]) == pytest.approx(
            numeric, rel=1e-5, abs=1e-7
        ), index


def test_solver_method_cg_and_auto_match_dense_and_lammps():
    """Matrix-free CG and ``solver_method='auto'`` match dense and LAMMPS."""
    atoms = _atoms("water_dimer")
    props = ("energy", "forces", "stress", "charges")
    dense = ReaxFF(FFIELD, backend="numpy", solver_method="dense").evaluate(
        atoms, properties=props
    )
    cg = ReaxFF(FFIELD, backend="numpy", solver_method="cg").evaluate(
        atoms, properties=props
    )
    auto_cg = ReaxFF(
        FFIELD, backend="numpy", solver_method="auto", cg_threshold=4
    ).evaluate(atoms, properties=props)
    for out in (cg, auto_cg):
        assert out["energy"] == pytest.approx(dense["energy"], abs=1e-9)
        np.testing.assert_allclose(out["forces"], dense["forces"], atol=1e-9)
        np.testing.assert_allclose(out["stress"], dense["stress"], atol=1e-9)
        np.testing.assert_allclose(out["charges"], dense["charges"], atol=1e-10)
        np.testing.assert_allclose(
            out["charges"], REFERENCE["water_dimer_charges"], atol=1e-9
        )
    # Also check relaxed charge_response matches between dense (Cholesky reuse)
    # and matrix-free CG.
    r_dense = ReaxFF(
        FFIELD,
        backend="numpy",
        solver_method="dense",
        charge_response="relaxed",
    ).evaluate(atoms, properties=("energy", "forces", "stress"))
    r_cg = ReaxFF(
        FFIELD,
        backend="numpy",
        solver_method="cg",
        charge_response="relaxed",
    ).evaluate(atoms, properties=("energy", "forces", "stress"))
    assert r_cg["energy"] == pytest.approx(r_dense["energy"], abs=1e-9)
    np.testing.assert_allclose(r_cg["forces"], r_dense["forces"], atol=1e-9)
    np.testing.assert_allclose(r_cg["stress"], r_dense["stress"], atol=1e-9)


@pytest.mark.parametrize("name", ("ch3ch2oh", "water_dimer", "mixture"))
def test_reaxff_matches_lammps_live(calc, name: str):
    from _lammps_snapshot import require_lammps, run_lammps_single_point
    from ase import units

    cmd = require_lammps(pair_styles=("reaxff",), fix_styles=("qeq/reaxff",))
    atoms = _atoms(name)
    out = calc.evaluate(atoms, properties=("energy", "forces", "charges"))
    kcal = units.kcal / units.mol
    pe, fl, ql = run_lammps_single_point(
        cmd,
        atoms,
        (
            "pair_style reaxff NULL checkqeq yes\n"
            f"pair_coeff * * {FFIELD} C H O\n"
            "neighbor 2.0 bin\n"
            "fix q all qeq/reaxff 1 0.0 10.0 1.0e-14 reaxff maxiter 4000"
        ),
        specorder=["C", "H", "O"],
        atom_style="charge",
        units="real",
        pre_read="atom_modify map array sort 0 0.0",
    )
    assert ql is not None
    assert float(out["energy"]) == pytest.approx(pe * kcal, abs=1e-8)
    np.testing.assert_allclose(out["forces"], fl * kcal, atol=1e-8)
    np.testing.assert_allclose(out["charges"], ql, atol=1e-9)


@pytest.mark.parametrize(
    "ffield_name",
    [
        "AgZnO.ff",
        "AuCSOH.ff",
        "CuCHO.ff",
        "CuSCHO.ff",
        "PtO.ff",
        "ffield.CHOSMoNiLiBFPN",
        "ffield.CeO",
        "ffield.reax.CH.ci",
        "ffield.reax.NiYSZCHO",
    ],
)
def test_bundled_catalysis_reaxff_files_parse(ffield_name: str) -> None:
    """Ported from MetropolisMC: all 9 extra ReaxFF force fields load."""
    from arrayff.data import resolve_potential
    from arrayff.io.reaxff_ffield import read_ffield

    path = resolve_potential(ffield_name, "reaxff")
    if ffield_name == "ffield.reax.NiYSZCHO":
        with pytest.warns(UserWarning, match="duplicate"):
            params = read_ffield(path)
    else:
        params = read_ffield(path)
    assert len(params.elements) >= 2


def test_reaxff_cucho_cu_octahedron_matches_reference() -> None:
    """Ported from MetropolisMC/calculator/_gulp.py & _jaxmd.py: CuCHO.ff."""
    from ase.cluster import Octahedron

    atoms = Octahedron("Cu", 3, 1)
    pot = ReaxFF("CuCHO.ff", backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    # Reference recorded in MetropolisMC (_gulp.py / _jaxmd.py): ~ -36.132 eV
    assert e == pytest.approx(-36.132, abs=0.05)
    f_fd = pot.energy_and_forces(atoms, method="finite-difference")[1]
    np.testing.assert_allclose(f, f_fd, rtol=1e-5, atol=1e-5)


def test_reaxff_skin_only_qeq_and_torch_element_map() -> None:
    """ReaxFF QEq handles 0 active pairs inside a skin-only table without
    int64 bincount crash, and ReaxFFTorch honors element_map consistently.
    """
    from ase import Atoms

    # Distance 10.3 A > swb (10.0) but < swb + skin (10.5) -> skin-only table.
    far = Atoms("OH", positions=[[0.0, 0.0, 0.0], [10.3, 0.0, 0.0]])
    pot = ReaxFF("CuCHO.ff", skin=0.5, backend="numpy")
    res = pot.evaluate(far, properties=("energy", "forces", "charges"))
    assert np.isfinite(res["energy"])
    assert np.all(np.isfinite(res["forces"]))
    assert res["charges"].shape == (2,)

    pytest.importorskip("torch")
    from arrayff.models.reaxff._torch import ReaxFFTorch

    # Map ffield Cu (29) -> atom Au (79) in ReaxFFTorch built for species=[29].
    au2 = Atoms("Au2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    cu2 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    mod = ReaxFFTorch(
        "CuCHO.ff", species=[29], charges="none", element_map={29: 79}
    )
    assert mod.energy(au2) == pytest.approx(mod.energy(cu2), rel=1e-12)


def test_reaxff_collinear_f32_overflow_and_large_dboc() -> None:
    """Linear molecules stay finite in float32 (analytic & autodiff), and
    large delta_boc in ffield.reax.NiYSZCHO never overflows f8/df8 to NaN.
    """
    from ase import Atoms
    from ase.build import molecule

    pytest.importorskip("autograd")
    for name in ("C2H2", "CO2"):
        mol = molecule(name)
        pot32 = ReaxFF(
            FFIELD, charges="none", backend="numpy", dtype=np.float32
        )
        res_a = pot32.evaluate(
            mol, properties=("energy", "forces"), method="analytic"
        )
        res_ad = pot32.evaluate(
            mol, properties=("energy", "forces"), method="autodiff"
        )
        assert np.isfinite(res_a["energy"])
        assert np.all(np.isfinite(res_a["forces"]))
        assert np.all(np.isfinite(res_ad["forces"]))
        np.testing.assert_allclose(res_a["forces"], res_ad["forces"], atol=1e-3)

    # Compressed YSZ/Ni-O cluster triggers huge p_val6 * delta_boc (>355).
    cluster = Atoms(
        "Ni2O2H4",
        positions=[
            [0.0, 0.0, 0.0],
            [1.6, 0.0, 0.0],
            [0.8, 1.1, 0.1],
            [0.8, -1.1, -0.1],
            [0.2, 1.7, 0.2],
            [1.4, 1.7, -0.2],
            [0.2, -1.7, -0.2],
            [1.4, -1.7, 0.2],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    with pytest.warns(UserWarning, match="duplicate"):
        pot_ni = ReaxFF(
            "ffield.reax.NiYSZCHO", charges="none", backend="numpy"
        )
    res_ni = pot_ni.evaluate(
        cluster,
        properties=("energy", "forces", "stress"),
        method="analytic",
    )
    assert np.isfinite(res_ni["energy"])
    assert np.all(np.isfinite(res_ni["forces"]))
    assert np.all(np.isfinite(res_ni["stress"]))
    res_fd = pot_ni.evaluate(
        cluster, properties=("forces",), method="finite-difference"
    )
    np.testing.assert_allclose(res_ni["forces"], res_fd["forces"], atol=1e-5)


@pytest.mark.slow
def test_reaxff_explicit_jax_enables_x64() -> None:
    """Explicit backend='jax' enables float64 so ReaxFF never overflows f32."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("autoray")
    from ase.cluster import Octahedron

    atoms = Octahedron("Cu", 3, 1)
    pot = ReaxFF("CuCHO.ff", backend="jax")
    assert bool(jax.config.read("jax_enable_x64"))
    e, f = pot.energy_and_forces(atoms)
    assert np.isfinite(e) and np.all(np.isfinite(f))


def test_reaxff_float32_finite_energy_and_forces() -> None:
    # ReaxFF in float32 produces finite energy and forces (no f1/f2 overflow).
    h2o = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    reax32 = ReaxFF("ffield.reax.cho", backend="numpy", dtype=np.float32)
    res = reax32.evaluate(h2o, properties=("energy", "forces"))
    assert np.isfinite(res["energy"])
    assert np.all(np.isfinite(res["forces"]))
