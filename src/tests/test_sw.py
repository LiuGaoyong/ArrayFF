"""Tests for Stillinger-Weber (SW) potential."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.io import write

from arrayff import build_potential
from arrayff.data import resolve_potential
from arrayff.io.export import export
from arrayff.models.sw import StillingerWeber
from arrayff.models.sw._torch import SWTorch

HAS_LMP = shutil.which("lmp_serial") is not None


def _rattled_si() -> Atoms:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    rng = np.random.default_rng(5)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


def _rattled_gan() -> Atoms:
    atoms = bulk("GaN", "zincblende", a=4.52, cubic=True)
    rng = np.random.default_rng(9)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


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
            stress[a, b] = stress[b, a] = (vals[0] - vals[1]) / (2.0 * h * vol)
    return stress


@pytest.mark.parametrize("pot_file,factory", [
    ("Si.sw", _rattled_si),
    ("GaN.sw", _rattled_gan),
])
def test_sw_analytic_vs_autodiff_and_fd(pot_file: str, factory) -> None:
    atoms = factory()
    pot = StillingerWeber(pot_file, backend="numpy")
    res_a = pot.evaluate(
        atoms,
        properties=("energy", "energies", "forces", "stress"),
        method="analytic",
    )
    res_ad = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert np.isclose(
        float(res_a["energy"]), float(np.sum(res_a["energies"])), atol=1e-12
    )
    assert np.isclose(
        float(res_a["energy"]), float(res_ad["energy"]), atol=1e-12
    )
    assert np.allclose(res_a["forces"], res_ad["forces"], atol=1e-12)
    assert np.allclose(res_a["stress"], res_ad["stress"], atol=1e-11)
    assert np.allclose(res_a["stress"], _fd_stress(pot, atoms), atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_sw_backends(backend: str) -> None:
    atoms = _rattled_gan()
    ref = StillingerWeber("GaN.sw", backend="numpy")
    pot = build_potential("sw", potential="GaN.sw", backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
@pytest.mark.parametrize(
    ("pot_file", "specs", "factory"),
    [("Si.sw", ["Si"], _rattled_si), ("GaN.sw", ["Ga", "N"], _rattled_gan)],
)
def test_sw_matches_lammps(
    pot_file: str, specs: list[str], factory
) -> None:
    import tempfile

    atoms = factory()
    pot_path = resolve_potential(pot_file, "sw")
    pot = StillingerWeber(pot_path, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    with tempfile.TemporaryDirectory() as tmp:
        write(
            pathlib.Path(tmp) / "data.lmp",
            atoms,
            format="lammps-data",
            specorder=specs,
            masses=True,
        )
        pathlib.Path(tmp, "in.lmp").write_text(
            f"""
units metal
atom_style atomic
boundary p p p
read_data data.lmp
pair_style sw
pair_coeff * * {pot_path} {' '.join(specs)}
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 dump.txt id fx fy fz
dump_modify d format float %.15g sort id
run 0
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["lmp_serial", "-in", "in.lmp"],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = res.stdout.splitlines()
        pe = [
            float(lines[i + 1].split()[1])
            for i, line in enumerate(lines)
            if "Step" in line and "PotEng" in line
        ][0]
        dl = pathlib.Path(tmp, "dump.txt").read_text().splitlines()
        st = dl.index("ITEM: ATOMS id fx fy fz") + 1
        fl = np.array(
            [
                [float(x) for x in dl[st + i].split()[1:4]]
                for i in range(len(atoms))
            ]
        )
    assert np.isclose(float(e), pe, atol=1e-9, rtol=1e-9)
    assert np.allclose(f, fl, atol=1e-9)


def test_sw_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    atoms = _rattled_si()
    mod = SWTorch("Si.sw")
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.A_param.grad is not None
    grad = float(mod.A_param.grad[0, 0].detach().item())
    eps = 1e-6
    with torch.no_grad():
        orig = float(mod.A_param[0, 0].item())
        mod.A_param[0, 0] = orig + eps
        ep = float(mod.energy_tensor(atoms).detach().item())
        mod.A_param[0, 0] = orig - eps
        em = float(mod.energy_tensor(atoms).detach().item())
        mod.A_param[0, 0] = orig
    assert np.isclose(grad, (ep - em) / (2.0 * eps), atol=1e-5, rtol=1e-4)

    out_path = tmp_path / "trained.sw"
    export(mod, out_path)
    reloaded = StillingerWeber(out_path, backend="numpy")
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )
