"""Tests for fixed-charge Coulomb potentials (direct, Ewald, PME, Wolf, DSF)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _lammps_snapshot import (
    assert_frames_match,
    load_snapshot,
    require_lammps,
    run_lammps_single_point,
    unpack_frames,
)
from ase import Atoms
from ase.build import bulk

from arrayff import build_potential
from arrayff.io.export import export, read_parameters_json
from arrayff.models.electrostatics import Coulomb


def _rattled_nacl() -> Atoms:
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    atoms.set_initial_charges(
        [1.0 if s == "Na" else -1.0 for s in atoms.get_chemical_symbols()]
    )
    rng = np.random.default_rng(19)
    atoms.positions += rng.normal(scale=0.07, size=atoms.positions.shape)
    return atoms


def _cluster_nacl() -> Atoms:
    atoms = Atoms(
        "NaClNaCl",
        positions=[
            [0.0, 0.0, 0.0],
            [2.8, 0.1, 0.0],
            [2.7, 2.9, 0.2],
            [0.1, 2.8, -0.1],
        ],
        pbc=False,
    )
    atoms.set_initial_charges([1.0, -1.0, 1.0, -1.0])
    return atoms


def _fd_forces(pot, atoms: Atoms, h: float = 1e-5) -> np.ndarray:
    forces = np.zeros((len(atoms), 3))
    base = atoms.get_positions()
    for i in range(len(atoms)):
        for axis in range(3):
            for sign in (1.0, -1.0):
                trial = atoms.copy()
                pos = base.copy()
                pos[i, axis] += sign * h
                trial.set_positions(pos)
                forces[i, axis] -= sign * float(pot.energy(trial)) / (2.0 * h)
    return forces


def _fd_stress(pot, atoms: Atoms, h: float = 1e-5) -> np.ndarray:
    cell0 = atoms.get_cell().array.copy()
    pos0 = atoms.get_positions().copy()
    vol = abs(np.linalg.det(cell0))
    stress = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            vals = []
            for sign in (1.0, -1.0):
                eps = np.eye(3)
                if a == b:
                    eps[a, a] += sign * h
                else:
                    eps[a, b] += 0.5 * sign * h
                    eps[b, a] += 0.5 * sign * h
                trial = atoms.copy()
                trial.set_cell(cell0 @ eps.T, scale_atoms=False)
                trial.set_positions(pos0 @ eps.T)
                vals.append(float(pot.energy(trial)))
            s = (vals[0] - vals[1]) / (2.0 * h * vol)
            stress[a, b] = stress[b, a] = s
    return stress


@pytest.mark.parametrize("solver", ["ewald", "pme", "dsf", "wolf"])
def test_coulomb_periodic_analytic_vs_fd(solver: str) -> None:
    atoms = _rattled_nacl()
    pot = Coulomb(
        charges={11: 1.0, 17: -1.0},
        solver=solver,
        cutoff=8.0,
        alpha=0.2,
        ewald_accuracy=1e-8,
        backend="numpy",
    )
    res = pot.evaluate(
        atoms, properties=("energy", "forces", "stress", "charges")
    )
    assert np.allclose(res["charges"], atoms.get_initial_charges())
    assert np.allclose(res["forces"], _fd_forces(pot, atoms), atol=1e-5)
    assert np.allclose(res["stress"], _fd_stress(pot, atoms), atol=1e-5)


def test_coulomb_initial_charges_and_cluster() -> None:
    atoms = _cluster_nacl()
    pot_auto = Coulomb(solver="direct", backend="numpy")
    pot_map = Coulomb(
        charges={11: 1.0, 17: -1.0}, solver="direct", backend="numpy"
    )
    e1, f1 = pot_auto.energy_and_forces(atoms)
    e2, f2 = pot_map.energy_and_forces(atoms)
    assert np.isclose(float(e1), float(e2), atol=1e-12)
    assert np.allclose(f1, f2, atol=1e-12)
    assert np.allclose(f1, _fd_forces(pot_auto, atoms), atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("solver", ["ewald", "dsf"])
def test_coulomb_backends(backend: str, solver: str) -> None:
    if backend != "numpy":
        pytest.importorskip(backend)
        pytest.importorskip("autoray")
    atoms = _rattled_nacl()
    kwargs = dict(
        charges={11: 1.0, 17: -1.0},
        solver=solver,
        cutoff=8.0,
        alpha=0.2,
        ewald_accuracy=1e-8,
    )
    ref = Coulomb(**kwargs, backend="numpy")
    pot = build_potential("coul", **kwargs, backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-9
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.parametrize(
    ("case", "kwargs", "e_atol", "f_atol", "check_forces"),
    [
        (
            "coul_direct",
            dict(solver="direct", cutoff=15.0),
            1e-11,
            1e-11,
            True,
        ),
        (
            "coul_ewald",
            dict(solver="ewald", cutoff=8.0, ewald_accuracy=1e-8),
            1e-4,
            1e-5,
            True,
        ),
        (
            "coul_pme",
            dict(
                solver="pme",
                cutoff=8.0,
                ewald_accuracy=1e-7,
                pme_grid_spacing=0.35,
            ),
            5e-3,
            1e-3,
            True,
        ),
        (
            "coul_dsf",
            dict(solver="dsf", cutoff=8.0, alpha=0.2),
            2e-4,
            1e-6,
            True,
        ),
        (
            "coul_wolf",
            dict(solver="wolf", cutoff=8.0, alpha=0.2),
            1e-11,
            1e-11,
            False,
        ),
    ],
)
def test_coulomb_matches_lammps_snapshot(
    case: str,
    kwargs: dict,
    e_atol: float,
    f_atol: float,
    check_forces: bool,
) -> None:
    frames = unpack_frames(load_snapshot(__file__), case)
    pot = Coulomb(
        charges={11: 1.0, 17: -1.0},
        ke=14.399645,
        backend="numpy",
        **kwargs,
    )
    assert_frames_match(
        pot,
        frames,
        energy_atol=e_atol,
        energy_rtol=1e-4,
        force_atol=f_atol,
        check_forces=check_forces,
    )


@pytest.mark.parametrize(
    ("case", "kwargs", "script", "req_pair", "req_kspace", "tol", "check_f"),
    [
        (
            "coul_direct",
            dict(solver="direct", cutoff=15.0),
            "pair_style coul/cut 15.0\npair_coeff * *",
            ("coul/cut",),
            (),
            1e-11,
            True,
        ),
        (
            "coul_dsf",
            dict(solver="dsf", cutoff=8.0, alpha=0.2),
            "pair_style coul/dsf 0.2 8.0\npair_coeff * *",
            ("coul/dsf",),
            (),
            2e-4,
            True,
        ),
        (
            "coul_ewald",
            dict(solver="ewald", cutoff=8.0, ewald_accuracy=1e-8),
            "pair_style coul/long 8.0\npair_coeff * *\nkspace_style ewald 1e-8",
            ("coul/long",),
            ("ewald",),
            1e-4,
            True,
        ),
        (
            "coul_pme",
            dict(
                solver="pme",
                cutoff=8.0,
                ewald_accuracy=1e-7,
                pme_grid_spacing=0.35,
            ),
            "pair_style coul/long 8.0\npair_coeff * *\nkspace_style ewald 1e-8",
            ("coul/long",),
            ("ewald",),
            5e-3,
            True,
        ),
        (
            "coul_wolf",
            dict(solver="wolf", cutoff=8.0, alpha=0.2),
            "pair_style coul/wolf 0.2 8.0\npair_coeff * *",
            ("coul/wolf",),
            (),
            1e-11,
            False,
        ),
    ],
)
def test_coulomb_matches_lammps(
    case: str,
    kwargs: dict,
    script: str,
    req_pair: tuple[str, ...],
    req_kspace: tuple[str, ...],
    tol: float,
    check_f: bool,
) -> None:
    cmd = require_lammps(pair_styles=req_pair, kspace_styles=req_kspace)
    atoms = unpack_frames(load_snapshot(__file__), case)[0]["atoms"]
    pot = Coulomb(
        charges={11: 1.0, 17: -1.0},
        ke=14.399645,
        backend="numpy",
        **kwargs,
    )
    e, f = pot.energy_and_forces(atoms)
    q = np.where(atoms.numbers == 11, 1.0, -1.0)
    pe, f_lmp, _ = run_lammps_single_point(
        cmd,
        atoms,
        script,
        specorder=["Na", "Cl"],
        atom_style="charge",
        charges=q,
    )
    assert np.isclose(float(e), pe, atol=tol, rtol=1e-4)
    if check_f:
        assert np.allclose(f, f_lmp, atol=tol)


def test_buck_plus_coul_composite() -> None:
    atoms = _rattled_nacl()
    comp = build_potential(
        "buck+coul",
        buck={
            "pairs": {
                (11, 11): (424.0, 0.318, 1.05),
                (11, 17): (1250.0, 0.321, 7.0),
                (17, 17): (3480.0, 0.324, 72.5),
            },
            "cutoff": 6.5,
        },
        coul={"charges": {11: 1.0, 17: -1.0}, "solver": "dsf", "cutoff": 8.0},
        backend="numpy",
    )
    e, f = comp.energy_and_forces(atoms)
    assert np.allclose(f, _fd_forces(comp, atoms), atol=1e-5)
    assert np.isfinite(float(e))


def test_coulomb_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics import CoulombTorch

    atoms = _rattled_nacl()
    mod = CoulombTorch(
        [11, 17], charges={11: 0.9, 17: -0.9}, solver="dsf", cutoff=8.0
    )
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.charges_param.grad is not None
    grad = mod.charges_param.grad.detach().clone()
    eps = 1e-6
    fd = torch.zeros_like(grad)
    for i in range(len(mod.charges_param)):
        with torch.no_grad():
            orig = float(mod.charges_param[i].item())
            mod.charges_param[i] = orig + eps
            ep = float(mod.energy_tensor(atoms).detach().item())
            mod.charges_param[i] = orig - eps
            em = float(mod.energy_tensor(atoms).detach().item())
            mod.charges_param[i] = orig
            fd[i] = (ep - em) / (2.0 * eps)
    assert torch.allclose(grad, fd, atol=1e-5, rtol=1e-4)

    out_file = tmp_path / "coul.json"
    export(mod, out_file)
    data = read_parameters_json(out_file)
    assert data["model"] == "coul"
    reloaded = Coulomb(
        charges=data["charges"],
        solver=data["solver"],
        cutoff=data["cutoff"],
        alpha=data["alpha"],
        backend="numpy",
    )
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-10,
    )
