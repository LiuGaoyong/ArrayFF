"""MEAM energies and forces against LAMMPS pair_style meam."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from arrayff.models.meam.meam import MEAM

LIBRARY = "/opt/homebrew/share/lammps/potentials/library.meam"
CU = "/opt/homebrew/share/lammps/potentials/Cu.meam"
NI = "/opt/homebrew/share/lammps/potentials/Ni.meam"


def _lammps(atoms, library: str, meam: str, element: str):
    """Return LAMMPS ``(energy, forces, per-atom energies)``."""
    lammps = shutil.which("lmp_serial")
    if lammps is None or not Path(library).exists():
        pytest.skip("lmp_serial or the MEAM library is not installed")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        write(root / "data.lmp", atoms, format="lammps-data", masses=True)
        script = root / "in.meam"
        script.write_text(
            "\n".join(
                [
                    "units metal",
                    "atom_style atomic",
                    "boundary p p p",
                    f"read_data {root / 'data.lmp'}",
                    "pair_style meam",
                    f"pair_coeff * * {library} {element} {meam} {element}",
                    "compute pe all pe/atom",
                    f"dump 1 all custom 1 {root / 'dump'} id fx fy fz c_pe",
                    "dump_modify 1 sort id format float %20.12f",
                    "thermo_style custom pe",
                    "thermo_modify format float %20.12f",
                    "run 0",
                ]
            )
            + "\n"
        )
        completed = subprocess.run(
            [lammps, "-in", str(script)],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr[-400:])
        rows = np.loadtxt(root / "dump", skiprows=9, ndmin=2)
    lines = completed.stdout.splitlines()
    header = next(k for k, line in enumerate(lines) if "PotEng" in line)
    return float(lines[header + 1]), rows[:, 1:4], rows[:, 4]


def _assert_matches_lammps(atoms, model, library, meam, element):
    energy, forces, energies = _lammps(atoms, library, meam, element)
    result = model.evaluate(
        atoms, properties=("energy", "forces", "energies")
    )
    assert result["energy"] == pytest.approx(energy, abs=1e-7)
    np.testing.assert_allclose(result["forces"], forces, atol=1e-6)
    np.testing.assert_allclose(result["energies"], energies, atol=1e-7)
    return result


def test_copper_reference_crystal_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    result = _assert_matches_lammps(
        atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu"
    )
    assert result["energies"].sum() == pytest.approx(result["energy"])


def test_copper_displacement_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms.positions[0, 0] += 0.05
    _assert_matches_lammps(atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu")


def test_rattled_copper_matches_lammps_and_finite_differences():
    """A random rattle makes the screening factors fractional."""
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms.rattle(0.15, seed=4)
    model = MEAM(LIBRARY, CU, ("Cu",))
    forces = _assert_matches_lammps(atoms, model, LIBRARY, CU, "Cu")[
        "forces"
    ]
    step = 1e-5
    numeric = np.zeros(3)
    for axis in range(3):
        plus = atoms.copy()
        minus = atoms.copy()
        plus.positions[0, axis] += step
        minus.positions[0, axis] -= step
        numeric[axis] = -(model.energy(plus) - model.energy(minus))
        numeric[axis] /= 2.0 * step
    np.testing.assert_allclose(forces[0], numeric, atol=1e-6)


def test_rattled_copper_supercell_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.1, seed=4)
    _assert_matches_lammps(atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu")


def test_nickel_reference_crystal_matches_lammps():
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True)
    _assert_matches_lammps(atoms, MEAM(LIBRARY, NI, ("Ni",)), LIBRARY, NI, "Ni")


def test_large_rattled_cell_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((4, 4, 4))
    atoms.rattle(0.05, seed=3)
    _assert_matches_lammps(atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu")


def test_stress_matches_finite_differences():
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=5)
    model = MEAM(LIBRARY, CU, ("Cu",))
    stress = model.stress(atoms)
    numeric = model.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(stress, numeric, atol=1e-6)


def test_torch_backend_matches_numpy():
    pytest.importorskip("torch")
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=6)
    props = ("energy", "forces", "energies")
    reference = MEAM(LIBRARY, CU, ("Cu",)).evaluate(atoms, properties=props)
    other = MEAM(LIBRARY, CU, ("Cu",), backend="torch").evaluate(
        atoms, properties=props
    )
    assert other["energy"] == pytest.approx(reference["energy"], rel=1e-10)
    np.testing.assert_allclose(other["forces"], reference["forces"], atol=1e-8)
    np.testing.assert_allclose(
        other["energies"], reference["energies"], atol=1e-9
    )
