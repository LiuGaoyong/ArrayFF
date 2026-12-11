"""Tests for Finnis-Sinclair EAM/FS potentials."""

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
from arrayff.io.eam_setfl import read_fs, write_fs
from arrayff.io.export import export
from arrayff.models.eam import EAM
from arrayff.models.eam._torch import EAMTorch

HAS_LMP = shutil.which("lmp_serial") is not None


def _rattled_alfe() -> Atoms:
    atoms = bulk("Al", "bcc", a=2.9, cubic=True).repeat((2, 2, 2))
    symbols = ["Al" if i % 2 == 0 else "Fe" for i in range(len(atoms))]
    atoms.set_chemical_symbols(symbols)
    rng = np.random.default_rng(42)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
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


def test_eam_fs_read_write_roundtrip(tmp_path: pathlib.Path) -> None:
    path = resolve_potential("AlFe_mm.eam.fs", "eam")
    table = read_fs(path)
    assert table.is_fs
    assert table.density.shape == (2, 2, table.nr)
    out = tmp_path / "copy.eam.fs"
    write_fs(table, out)
    reloaded = read_fs(out)
    assert reloaded.is_fs
    assert np.allclose(reloaded.embedded, table.embedded)
    assert np.allclose(reloaded.density, table.density)
    assert np.allclose(reloaded.rphi, table.rphi)


def test_eam_fs_forces_and_stress() -> None:
    atoms = _rattled_alfe()
    pot = EAM("AlFe_mm.eam.fs", backend="numpy")
    res_a = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="analytic"
    )
    res_ad = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert np.isclose(
        float(res_a["energy"]), float(res_ad["energy"]), atol=1e-12
    )
    assert np.allclose(res_a["forces"], res_ad["forces"], atol=1e-10)
    assert np.allclose(res_a["stress"], res_ad["stress"], atol=1e-10)
    # Also check a small cell against finite differences.
    small = bulk("Al", "bcc", a=2.9, cubic=True)
    small.set_chemical_symbols(["Al", "Fe"])
    small.positions[1] += [0.1, -0.05, 0.08]
    assert np.allclose(
        pot.energy_and_forces(small)[1], _fd_forces(pot, small), atol=1e-6
    )


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_eam_fs_backends(backend: str) -> None:
    atoms = _rattled_alfe()
    ref = EAM("AlFe_mm.eam.fs", backend="numpy")
    pot = build_potential(
        "eam_fs", potential="AlFe_mm.eam.fs", backend=backend
    )
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
def test_eam_fs_matches_lammps() -> None:
    import tempfile

    atoms = _rattled_alfe()
    pot_path = resolve_potential("AlFe_mm.eam.fs", "eam")
    pot = EAM(pot_path, backend="numpy")
    e, f = pot.energy_and_forces(atoms)

    with tempfile.TemporaryDirectory() as tmp:
        data_path = pathlib.Path(tmp) / "data.lmp"
        write(
            data_path,
            atoms,
            format="lammps-data",
            specorder=["Al", "Fe"],
            masses=True,
        )
        in_path = pathlib.Path(tmp) / "in.lmp"
        in_path.write_text(
            f"""
units metal
atom_style atomic
boundary p p p
read_data data.lmp
pair_style eam/fs
pair_coeff * * {pot_path} Al Fe
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 dump.txt id fx fy fz
dump_modify d format float %.15g sort id
run 0
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["lmp_serial", "-in", str(in_path)],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = res.stdout.splitlines()
        pe = None
        for idx, line in enumerate(lines):
            if "Step" in line and "PotEng" in line:
                pe = float(lines[idx + 1].split()[1])
                break
        assert pe is not None
        dlines = (pathlib.Path(tmp) / "dump.txt").read_text().splitlines()
        start = dlines.index("ITEM: ATOMS id fx fy fz") + 1
        f_lmp = np.array(
            [
                [float(x) for x in dlines[start + i].split()[1:4]]
                for i in range(len(atoms))
            ]
        )
    assert np.isclose(float(e), pe, atol=1e-5, rtol=1e-6)
    assert np.allclose(f, f_lmp, atol=1e-5)


def test_eam_fs_torch_and_export(tmp_path: pathlib.Path) -> None:
    atoms = bulk("Al", "bcc", a=2.9, cubic=True)
    atoms.set_chemical_symbols(["Al", "Fe"])
    atoms.positions[1] += [0.1, -0.05, 0.08]
    mod = EAMTorch(species=[13, 26], cutoff=5.0, nrho=20, nr=20, fs=True)
    assert mod.table.is_fs
    energy = mod.energy_tensor(atoms)
    energy.backward()
    assert mod.density_param.grad is not None
    assert torch.any(mod.density_param.grad != 0.0)

    out_path = tmp_path / "trained.eam.fs"
    export(mod, out_path)
    reloaded = EAM(out_path, backend="numpy")
    assert reloaded.table.is_fs
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-10,
    )
