"""Tests for Vashishta potential."""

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
from arrayff.models.vashishta import Vashishta
from arrayff.models.vashishta._torch import VashishtaTorch

HAS_LMP = shutil.which("lmp_serial") is not None


def _rattled_sic() -> Atoms:
    atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    rng = np.random.default_rng(31)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


def test_vashishta_analytic_vs_autodiff() -> None:
    atoms = _rattled_sic()
    pot = Vashishta("SiC.vashishta", backend="numpy")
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
    assert np.allclose(res_a["forces"], res_ad["forces"], atol=1e-11)
    assert np.allclose(res_a["stress"], res_ad["stress"], atol=1e-11)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_vashishta_backends(backend: str) -> None:
    atoms = _rattled_sic()
    ref = Vashishta("SiC.vashishta", backend="numpy")
    pot = build_potential(
        "vashishta", potential="SiC.vashishta", backend=backend
    )
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-3 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
def test_vashishta_matches_lammps() -> None:
    import tempfile

    atoms = _rattled_sic()
    pot_path = resolve_potential("SiC.vashishta", "vashishta")
    pot = Vashishta(pot_path, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    with tempfile.TemporaryDirectory() as tmp:
        write(
            pathlib.Path(tmp) / "data.lmp",
            atoms,
            format="lammps-data",
            specorder=["Si", "C"],
            masses=True,
        )
        pathlib.Path(tmp, "in.lmp").write_text(
            f"""
units metal
atom_style atomic
boundary p p p
read_data data.lmp
pair_style vashishta
pair_coeff * * {pot_path} Si C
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


def test_vashishta_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    atoms = _rattled_sic()
    mod = VashishtaTorch("SiC.vashishta")
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.H_param.grad is not None
    grad = float(mod.H_param.grad[0, 1].detach().item())
    eps = 1e-6
    with torch.no_grad():
        orig = float(mod.H_param[0, 1].item())
        mod.H_param[0, 1] = orig + eps
        ep = float(mod.energy_tensor(atoms).detach().item())
        mod.H_param[0, 1] = orig - eps
        em = float(mod.energy_tensor(atoms).detach().item())
        mod.H_param[0, 1] = orig
    assert np.isclose(grad, (ep - em) / (2.0 * eps), atol=1e-5, rtol=1e-4)

    out_path = tmp_path / "trained.vashishta"
    export(mod, out_path)
    reloaded = Vashishta(out_path, backend="numpy")
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )
