"""Tests for Tersoff potentials (standard, mod, zbl)."""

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
from arrayff.models.tersoff import Tersoff
from arrayff.models.tersoff._torch import TersoffTorch

HAS_LMP = shutil.which("lmp_serial") is not None


def _rattled_sic() -> Atoms:
    atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    rng = np.random.default_rng(13)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


def _rattled_si() -> Atoms:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    rng = np.random.default_rng(17)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


@pytest.mark.parametrize(
    ("pot_file", "factory"),
    [
        ("SiC.tersoff", _rattled_sic),
        ("Si.tersoff.mod", _rattled_si),
        ("SiC.tersoff.zbl", _rattled_sic),
    ],
)
def test_tersoff_analytic_vs_autodiff(pot_file: str, factory) -> None:
    atoms = factory()
    pot = Tersoff(pot_file, backend="numpy")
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
def test_tersoff_backends(backend: str) -> None:
    atoms = _rattled_sic()
    ref = Tersoff("SiC.tersoff", backend="numpy")
    pot = build_potential("tersoff", potential="SiC.tersoff", backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-3 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
@pytest.mark.parametrize(
    ("pot_file", "style", "specs", "factory", "tol"),
    [
        ("SiC.tersoff", "tersoff", ["Si", "C"], _rattled_sic, 1e-9),
        ("Si.tersoff.mod", "tersoff/mod", ["Si"], _rattled_si, 1e-9),
        ("SiC.tersoff.zbl", "tersoff/zbl", ["Si", "C"], _rattled_sic, 1e-6),
    ],
)
def test_tersoff_matches_lammps(
    pot_file: str, style: str, specs: list[str], factory, tol: float
) -> None:
    import tempfile

    atoms = factory()
    pot_path = resolve_potential(pot_file, "tersoff")
    pot = Tersoff(pot_path, backend="numpy")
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
pair_style {style}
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
    assert np.isclose(float(e), pe, atol=tol, rtol=tol)
    assert np.allclose(f, fl, atol=tol)


def test_tersoff_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    atoms = _rattled_sic()
    mod = TersoffTorch("SiC.tersoff")
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.B_param.grad is not None
    grad = float(mod.B_param.grad[0, 1].detach().item())
    # Symmetrized B_param uses 0.5*(B + B.T), so perturb [0, 1] directly.
    eps = 1e-6
    with torch.no_grad():
        orig = float(mod.B_param[0, 1].item())
        mod.B_param[0, 1] = orig + eps
        ep = float(mod.energy_tensor(atoms).detach().item())
        mod.B_param[0, 1] = orig - eps
        em = float(mod.energy_tensor(atoms).detach().item())
        mod.B_param[0, 1] = orig
    assert np.isclose(grad, (ep - em) / (2.0 * eps), atol=1e-5, rtol=1e-4)

    out_path = tmp_path / "trained.tersoff"
    export(mod, out_path)
    reloaded = Tersoff(out_path, backend="numpy")
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )
