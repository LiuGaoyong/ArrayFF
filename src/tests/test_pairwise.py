"""Generic pairwise layer: forms, layout equivalence and new potentials."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.models import LJ93, LennardJones, Morse, get_potential
from arrayff.models.pairwise.forms import GeneralizedLJ, Morse as MorseForm

R = np.linspace(2.0, 6.0, 400)


def _params(r0, depth):
    return {
        "r0": np.full_like(R, r0),
        "depth": np.full_like(R, depth),
    }


def test_generalized_lj_has_minimum_at_r0():
    form = GeneralizedLJ(12, 6)
    values = form.energy(R, _params(3.5, 0.12))
    index = int(np.argmin(values))
    assert R[index] == pytest.approx(3.5, abs=0.05)
    assert values[index] == pytest.approx(-0.12, rel=1e-3)


def test_generalized_lj_reproduces_the_usual_12_6_form():
    sigma, epsilon = 3.405, 0.01032
    r0 = 2.0 ** (1.0 / 6.0) * sigma
    form = GeneralizedLJ(12, 6)
    value = form.energy(R, _params(r0, epsilon))
    reference = 4.0 * epsilon * ((sigma / R) ** 12 - (sigma / R) ** 6)
    np.testing.assert_allclose(value, reference, rtol=1e-12)


def test_lj93_minimum():
    form = GeneralizedLJ(9, 3)
    values = form.energy(R, _params(3.2, 0.2))
    index = int(np.argmin(values))
    assert R[index] == pytest.approx(3.2, abs=0.05)
    assert values[index] == pytest.approx(-0.2, rel=1e-3)


def test_morse_form_minimum():
    form = MorseForm()
    r0, depth, a = 3.8, 0.01, 1.5
    params = {
        "r0": np.full_like(R, r0),
        "depth": np.full_like(R, depth),
        "a": np.full_like(R, a),
    }
    values = form.energy(R, params)
    index = int(np.argmin(values))
    assert R[index] == pytest.approx(r0, abs=0.05)
    assert values[index] == pytest.approx(-depth, rel=1e-3)


def test_morse_energy_and_forces_finite_differences():
    atoms = Atoms(
        "Ar4",
        positions=[[0, 0, 0], [3.8, 0, 0], [0, 3.9, 0], [3.7, 3.8, 0]],
        cell=None,
        pbc=False,
    )
    calc = Morse(r0=3.8, depth=0.01, a=1.5, cutoff=10.0)
    energy, forces = calc.energy_and_forces(atoms)
    assert np.isfinite(energy)
    step = 1e-6
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            moved = atoms.copy()
            moved.positions[atom, axis] += step
            plus = calc.energy(moved)
            moved.positions[atom, axis] -= 2 * step
            minus = calc.energy(moved)
            numeric[atom, axis] = -(plus - minus) / (2 * step)
    np.testing.assert_allclose(forces, numeric, atol=1e-7)


def test_lj93_potential_runs():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    calc = LJ93(r0=3.8, depth=0.01, cutoff=10.0)
    assert np.isfinite(calc.energy(atoms))


def test_edges_and_padded_layouts_agree():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    edges = LennardJones()
    padded = LennardJones(layout="padded")
    assert padded.energy(atoms) == pytest.approx(edges.energy(atoms), rel=1e-12)
    np.testing.assert_allclose(
        padded.energy_and_forces(atoms)[1],
        edges.energy_and_forces(atoms)[1],
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_morse_backends_agree(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    reference = Morse(r0=3.8, depth=0.01, a=1.5).energy_and_forces(atoms)
    other = Morse(r0=3.8, depth=0.01, a=1.5, backend=backend).energy_and_forces(
        atoms
    )
    assert other[0] == pytest.approx(reference[0], rel=1e-10)
    np.testing.assert_allclose(other[1], reference[1], atol=1e-9)


def test_potentials_are_registered():
    assert get_potential("morse", r0=3.8, depth=0.01).name == "morse"
    assert get_potential("lj93", r0=3.8, depth=0.01).name == "lj93"


def test_morse_torch_matches_morse():
    torch = pytest.importorskip("torch")
    from arrayff.models import MorseTorch

    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    model = MorseTorch(
        species=[18], initial={18: {"r0": 3.8, "depth": 0.01, "a": 1.5}}
    )
    reference = Morse(r0=3.8, depth=0.01, a=1.5).energy(atoms)
    assert model(atoms).detach().item() == pytest.approx(reference, rel=1e-12)

    loss = (model(atoms) - (-1.0)) ** 2
    loss.backward()
    assert model.raw["r0"].grad is not None
    _ = torch


def test_lj93_forces_and_stress_match_finite_differences_and_autodiff():
    pytest.importorskip("autograd")
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=3)
    calc = LJ93(r0=3.8, depth=0.015, cutoff=9.0, shift=True, backend="numpy")
    ana = calc.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="analytic"
    )
    ad = calc.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert ana["energy"] == pytest.approx(ad["energy"], rel=1e-12)
    np.testing.assert_allclose(ana["forces"], ad["forces"], atol=1e-12)
    np.testing.assert_allclose(ana["stress"], ad["stress"], atol=1e-12)
    step = 1e-6
    for axis in range(3):
        moved = atoms.copy()
        moved.positions[0, axis] += step
        plus = calc.energy(moved)
        moved.positions[0, axis] -= 2 * step
        minus = calc.energy(moved)
        assert ana["forces"][0, axis] == pytest.approx(
            -(plus - minus) / (2 * step), abs=1e-6
        )


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_lj93_backends_agree(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.06, seed=4)
    ref = LJ93(r0=3.8, depth=0.015, cutoff=9.0, shift=True, backend="numpy")
    other = LJ93(r0=3.8, depth=0.015, cutoff=9.0, shift=True, backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = other.energy_and_forces(atoms)
    assert e == pytest.approx(e_ref, rel=1e-10)
    np.testing.assert_allclose(f, f_ref, atol=1e-9)


def test_lj93_matches_lammps_snapshot():
    from _lammps_snapshot import (
        assert_frames_match,
        load_snapshot,
        unpack_frames,
    )

    frames = unpack_frames(load_snapshot(__file__), "lj93")
    pot = LJ93(r0=3.8, depth=0.015, cutoff=9.0, shift=True, backend="numpy")
    assert_frames_match(pot, frames, energy_atol=1e-12, force_atol=1e-12)


def test_morse_matches_lammps_snapshot():
    from _lammps_snapshot import (
        assert_frames_match,
        load_snapshot,
        unpack_frames,
    )

    frames = unpack_frames(load_snapshot(__file__), "morse")
    pot = Morse(
        r0=3.8, depth=0.02, a=1.5, cutoff=9.0, shift=True, backend="numpy"
    )
    assert_frames_match(pot, frames, energy_atol=1e-12, force_atol=1e-12)


def test_lj93_matches_lammps():
    from _lammps_snapshot import (
        load_snapshot,
        require_lammps,
        run_lammps_single_point,
        unpack_frames,
    )

    cmd = require_lammps(pair_styles=("mie/cut",))
    atoms = unpack_frames(load_snapshot(__file__), "lj93")[0]["atoms"]
    r0, depth, rc = 3.8, 0.015, 9.0
    sigma = r0 / (3.0 ** (1.0 / 6.0))
    pot = LJ93(r0=r0, depth=depth, cutoff=rc, shift=True, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    e_lmp, f_lmp, _ = run_lammps_single_point(
        cmd,
        atoms,
        (
            f"pair_style mie/cut {rc}\n"
            f"pair_coeff 1 1 {depth} {sigma:.15g} 9 3\n"
            "pair_modify shift yes"
        ),
        specorder=["Ar"],
    )
    assert np.isclose(float(e), e_lmp, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(f, f_lmp, atol=1e-12)


def test_morse_matches_lammps():
    from _lammps_snapshot import (
        load_snapshot,
        require_lammps,
        run_lammps_single_point,
        unpack_frames,
    )

    cmd = require_lammps(pair_styles=("morse",))
    atoms = unpack_frames(load_snapshot(__file__), "morse")[0]["atoms"]
    pot = Morse(
        r0=3.8, depth=0.02, a=1.5, cutoff=9.0, shift=True, backend="numpy"
    )
    e, f = pot.energy_and_forces(atoms)
    e_lmp, f_lmp, _ = run_lammps_single_point(
        cmd,
        atoms,
        (
            "pair_style morse 9.0\n"
            "pair_coeff 1 1 0.02 1.5 3.8\n"
            "pair_modify shift yes"
        ),
        specorder=["Ar"],
    )
    assert np.isclose(float(e), e_lmp, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(f, f_lmp, atol=1e-12)


def test_pairwise_zero_distance_guard_avoids_nan_and_silent_zero() -> None:
    overlap = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    for layout in ("edges", "padded"):
        lj = LennardJones(
            sigma=3.4, epsilon=0.01, cutoff=6.0, backend="numpy", layout=layout
        )
        res = lj.evaluate(overlap, properties=("energy", "energies", "forces"))
        assert np.isposinf(res["energy"])
        assert np.all(np.isposinf(res["energies"]))
        assert np.all(np.isfinite(res["forces"]))
        assert np.all(res["forces"] == 0.0)

        morse = Morse(
            r0=2.5,
            depth=0.5,
            a=1.5,
            cutoff=6.0,
            shift=False,
            backend="numpy",
            layout=layout,
        )
        mres = morse.evaluate(overlap, properties=("energy", "forces"))
        expected_e = 0.5 * (np.exp(2.0 * 1.5 * 2.5) - 2.0 * np.exp(1.5 * 2.5))
        assert float(mres["energy"]) == pytest.approx(expected_e, rel=1e-12)
        assert np.all(np.isfinite(mres["forces"]))
        assert np.all(mres["forces"] == 0.0)
