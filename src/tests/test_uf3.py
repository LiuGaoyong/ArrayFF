"""UF2 / UF3: LAMMPS reference, derivatives, backends, I/O, fitting."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.data import resolve_potential
from arrayff.io.uf3 import (
    read_uf3_json,
    read_uf3_lammps,
    write_uf3_json,
    write_uf3_lammps,
)
from arrayff.models.registry import build_potential
from arrayff.models.uf import UF2, UF3
from arrayff.models.uf.fit import design_matrix, ridge_fit, template

HERE = pathlib.Path(__file__).parent
NB = resolve_potential("Nb.uf3", "uf3")
NBMO = pathlib.Path(__file__).with_suffix(".uf3")
with np.load(pathlib.Path(__file__).with_suffix(".npz")) as _ref:
    REFERENCE = {k: _ref[k] for k in _ref.files}
CASES = {
    "nb_uf2": (UF2, NB),
    "nb_uf3": (UF3, NB),
    "nb_triclinic_uf3": (UF3, NB),
    "nbmo_uf3": (UF3, NBMO),
}
PROPS = ("energy", "forces", "stress")


def _case(name: str) -> Atoms:
    return Atoms(
        numbers=REFERENCE[f"{name}_numbers"],
        positions=REFERENCE[f"{name}_positions"],
        cell=REFERENCE[f"{name}_cell"],
        pbc=True,
    )


def _alloy(seed: int) -> Atoms:
    atoms = bulk("Nb", "bcc", a=3.25, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=seed)
    rng = np.random.default_rng(seed)
    atoms.numbers[rng.choice(len(atoms), 5, replace=False)] = 42
    return atoms


@pytest.mark.parametrize("layout", ["edges", "padded"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_lammps(name, layout):
    cls, potential = CASES[name]
    atoms = _case(name)
    result = cls(potential, layout=layout).evaluate(atoms, properties=PROPS)
    assert result["energy"] == pytest.approx(
        float(REFERENCE[f"{name}_energy"]), abs=1e-8
    )
    np.testing.assert_allclose(
        result["forces"], REFERENCE[f"{name}_forces"], atol=1e-8
    )
    np.testing.assert_allclose(
        result["stress"], REFERENCE[f"{name}_stress"], atol=1e-7
    )


def test_analytic_matches_autodiff():
    pytest.importorskip("autograd")
    atoms = _alloy(1)
    calc = UF3(NBMO)
    analytic = calc.evaluate(atoms, properties=PROPS, method="analytic")
    autodiff = calc.evaluate(atoms, properties=PROPS, method="autodiff")
    assert analytic["energy"] == pytest.approx(autodiff["energy"], rel=1e-12)
    for name in ("forces", "stress"):
        np.testing.assert_allclose(analytic[name], autodiff[name], atol=1e-10)


def test_per_atom_energies_sum_to_total():
    atoms = _alloy(2)
    calc = UF3(NBMO)
    assert calc.energies(atoms).sum() == pytest.approx(calc.energy(atoms))


def test_same_element_rows_do_not_depend_on_neighbour_order():
    parameters = read_uf3_lammps(NB)
    key = ("Nb", "Nb", "Nb")
    knots, coeff = parameters.threebody[key]
    rng = np.random.default_rng(3)
    asymmetric = coeff + rng.normal(scale=1e-3, size=coeff.shape)
    asymmetric[-3:] = asymmetric[:, -3:] = asymmetric[:, :, -3:] = 0.0
    parameters.threebody[key] = (knots, asymmetric)
    atoms = _case("nb_uf3")
    edges = UF3(parameters).energy(atoms)
    padded = UF3(parameters, layout="padded").energy(atoms)
    assert edges == pytest.approx(padded, rel=1e-12)


def test_batch_matches_separate_evaluations():
    structures = [_alloy(4), _case("nb_triclinic_uf3")]
    calc = UF3(NBMO)
    batch = calc.evaluate_batch(structures, properties=PROPS + ("energies",))
    offset = 0
    for index, atoms in enumerate(structures):
        single = calc.evaluate(atoms, properties=PROPS + ("energies",))
        n = len(atoms)
        assert batch["energy"][index] == pytest.approx(single["energy"])
        np.testing.assert_allclose(
            batch["forces"][offset : offset + n], single["forces"], atol=1e-12
        )
        np.testing.assert_allclose(
            batch["stress"][index], single["stress"], atol=1e-12
        )
        offset += n


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backends_agree(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _alloy(5)
    reference = UF3(NBMO).evaluate(atoms, properties=PROPS)
    other = UF3(NBMO, backend=backend).evaluate(atoms, properties=PROPS)
    assert other["energy"] == pytest.approx(reference["energy"], rel=1e-10)
    for name in ("forces", "stress"):
        np.testing.assert_allclose(other[name], reference[name], atol=1e-9)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_jit_compiles_with_static_shapes(backend):
    import warnings

    module = pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    else:
        warnings.filterwarnings("ignore", category=module.jit.TracerWarning)
        warnings.filterwarnings(
            "ignore", message=r"`torch.jit.trace` is deprecated"
        )
    atoms = _alloy(6)
    options = dict(layout="padded", max_neighbors=200, max_triplets=12000)
    eager = UF3(NBMO, backend=backend, **options)
    jitted = UF3(NBMO, backend=backend, jit=True, **options)
    a = eager.evaluate(atoms, properties=PROPS)
    b = jitted.evaluate(atoms, properties=PROPS)
    assert b["energy"] == pytest.approx(a["energy"], rel=1e-12)
    for name in ("forces", "stress"):
        np.testing.assert_allclose(b[name], a[name], atol=1e-10)
    cache = jitted._evaluator._cache
    assert len(cache) >= 1 and not cache.failed()


def test_registry_and_calculator():
    from arrayff.interfaces.ase import ArrayFFCalculator

    atoms = _case("nb_uf3")
    atoms.calc = ArrayFFCalculator("uf3", potential=str(NB))
    assert atoms.get_potential_energy() == pytest.approx(
        float(REFERENCE["nb_uf3_energy"]), abs=1e-8
    )
    assert isinstance(build_potential("uf2", potential=str(NB)), UF2)


def test_lammps_file_round_trip(tmp_path):
    parameters = read_uf3_lammps(NBMO)
    write_uf3_lammps(parameters, tmp_path / "copy.uf3")
    again = read_uf3_lammps(tmp_path / "copy.uf3")
    assert again.elements == parameters.elements
    for key, (knots, coeff) in parameters.threebody.items():
        np.testing.assert_array_equal(again.threebody[key][1], coeff)
        for a, b in zip(again.threebody[key][0], knots, strict=True):
            np.testing.assert_array_equal(a, b)
    for key, (_knots, coeff) in parameters.twobody.items():
        np.testing.assert_array_equal(again.twobody[key][1], coeff)


def test_json_round_trip(tmp_path):
    parameters = read_uf3_lammps(NBMO)
    parameters.onebody = {"Nb": -1.5, "Mo": -2.0}
    write_uf3_json(parameters, tmp_path / "model.json")
    atoms = _alloy(7)
    reference = UF3(parameters).energy(atoms)
    assert UF3(tmp_path / "model.json").energy(atoms) == pytest.approx(
        reference, rel=1e-14
    )
    assert read_uf3_json(tmp_path / "model.json").onebody == parameters.onebody


def test_design_matrix_reproduces_the_model():
    truth = UF3(NBMO)
    structures = [_alloy(s) for s in range(3)]
    matrix = design_matrix(truth, structures, stress=True)
    coefficients = []
    for label in matrix.columns:
        if label[0] == "2b":
            coefficients.append(truth.parameters.twobody[label[1]][1][label[2]])
        else:
            key, a, b, c = label[1:]
            coefficients.append(truth.parameters.threebody[key][1][a, b, c])
    theta = np.asarray(coefficients)
    references = [truth.evaluate(a, properties=PROPS) for a in structures]
    np.testing.assert_allclose(
        matrix.energy @ theta, [r["energy"] for r in references], atol=1e-10
    )
    np.testing.assert_allclose(
        matrix.forces @ theta,
        np.concatenate([r["forces"].ravel() for r in references]),
        atol=1e-10,
    )


def test_ridge_fit_recovers_a_two_body_potential():
    truth = UF2(NB)

    def sample(seed):
        atoms = bulk("Nb", "bcc", a=3.3, cubic=True).repeat((2, 2, 2))
        atoms.rattle(0.15, seed=seed)
        return atoms

    train = [sample(s) for s in range(8)]
    labels = [truth.evaluate(a, properties=PROPS) for a in train]
    start = UF2(template(["Nb"], 0.001, 8.0, 24))
    fitted = ridge_fit(
        start,
        train,
        [r["energy"] for r in labels],
        [r["forces"] for r in labels],
        alpha=1e-12,
    )
    test = sample(99)
    expected = truth.evaluate(test, properties=PROPS)
    got = fitted.evaluate(test, properties=PROPS)
    assert got["energy"] == pytest.approx(expected["energy"], abs=1e-4)
    np.testing.assert_allclose(got["forces"], expected["forces"], atol=1e-4)


def test_ridge_fit_three_body_interpolates_training_data():
    truth = UF3(NBMO)
    train = [_alloy(s) for s in range(4)]
    labels = [truth.evaluate(a, properties=PROPS) for a in train]
    start = UF3(
        template(["Nb", "Mo"], 0.001, 8.0, 24, r_cut_3b=4.0, n_intervals_3b=8)
    )
    fitted = ridge_fit(
        start,
        train,
        [r["energy"] for r in labels],
        [r["forces"] for r in labels],
        [r["stress"] for r in labels],
        alpha=1e-10,
    )
    for atoms, label in zip(train, labels, strict=True):
        got = fitted.evaluate(atoms, properties=PROPS)
        np.testing.assert_allclose(got["forces"], label["forces"], atol=1e-5)
        assert got["energy"] == pytest.approx(label["energy"], abs=1e-4)


def test_uf3_torch_matches_and_trains():
    torch = pytest.importorskip("torch")
    from arrayff.interfaces.torch import TorchModel
    from arrayff.models.uf import UF3Torch

    atoms = _alloy(8)
    module = UF3Torch(NBMO)
    reference = UF3(NBMO).evaluate(atoms, properties=("energy", "forces"))
    assert float(module(atoms).detach()) == pytest.approx(
        reference["energy"], rel=1e-12
    )
    model = TorchModel("uf3", uf3={"potential": str(NBMO)})
    model.train()
    out = model(atoms)
    np.testing.assert_allclose(
        out["forces"].detach().numpy(), reference["forces"], atol=1e-10
    )
    (out["forces"] ** 2).sum().backward()
    component = model.component("uf3")
    pair_grad = component.pair_param.grad
    assert float(pair_grad.abs().sum()) > 0.0
    assert float(component.triple_param.grad.abs().sum()) > 0.0
    # The trailing (cutoff) coefficients never move.
    masked = component.pair_mask == 0
    assert torch.all(pair_grad[masked] == 0)

    with torch.no_grad():
        component.pair_param.mul_(1.1)
    exported = UF3(component.as_parameters())
    assert exported.energy(atoms) == pytest.approx(
        float(model(atoms, forces=False)["energy"].detach()), rel=1e-12
    )


def test_analytic_uniform_bspline_matches_deboor():
    import dataclasses as dc

    from arrayff.core.bspline import bspline_basis, clamped_knots, spline_table

    for n_intervals in (4, 5, 10, 16):
        fast_tbl = spline_table([clamped_knots(1.0, 5.5, n_intervals)])
        ref_tbl = dc.replace(fast_tbl, poly=np.empty((0, 4, 4), dtype=float))
        x = np.linspace(0.8, 5.7, 300)
        rows = np.zeros(len(x), dtype=np.int64)
        f_fast, b_fast, s_fast = bspline_basis(
            x, fast_tbl, rows, with_derivative=True
        )
        f_ref, b_ref, s_ref = bspline_basis(
            x, ref_tbl, rows, with_derivative=True
        )
        np.testing.assert_array_equal(f_fast, f_ref)
        np.testing.assert_allclose(b_fast, b_ref, atol=1e-13)
        np.testing.assert_allclose(s_fast, s_ref, atol=1e-12)


@pytest.mark.parametrize(("cls", "case"), [(UF2, "uf2_nb"), (UF3, "uf3_nb")])
def test_uf2_and_uf3_multiframe_snapshot(cls, case):
    from _lammps_snapshot import assert_frames_match, unpack_frames

    frames = unpack_frames(REFERENCE, case)
    pot = cls(NB, backend="numpy")
    assert_frames_match(pot, frames, energy_atol=1e-8, force_atol=1e-8)


@pytest.mark.parametrize(
    ("cls", "bodies", "case"),
    [(UF2, 2, "uf2_nb"), (UF3, 3, "uf3_nb")],
)
def test_uf2_and_uf3_match_lammps_live(cls, bodies: int, case: str):
    from _lammps_snapshot import (
        require_lammps,
        run_lammps_single_point,
        unpack_frames,
    )

    cmd = require_lammps(pair_styles=("uf3",))
    atoms = unpack_frames(REFERENCE, case)[0]["atoms"]
    pot = cls(NB, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    pe, fl, _ = run_lammps_single_point(
        cmd,
        atoms,
        f"pair_style uf3 {bodies}\npair_coeff * * {NB} Nb",
        specorder=["Nb"],
    )
    assert np.isclose(float(e), pe, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(f, fl, atol=1e-8)
