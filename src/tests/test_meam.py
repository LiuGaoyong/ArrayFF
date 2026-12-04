"""MEAM energies and forces against LAMMPS pair_style meam."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from arrayff.models.meam.meam import MEAM

LIBRARY = "/opt/homebrew/share/lammps/potentials/library.meam"
CU = "/opt/homebrew/share/lammps/potentials/Cu.meam"
NI = "/opt/homebrew/share/lammps/potentials/Ni.meam"


def _lammps_energy(atoms, library: str, meam: str, element: str) -> float:
    lammps = shutil.which("lmp_serial")
    if lammps is None:
        pytest.skip("lmp_serial is not installed")
    import subprocess
    import tempfile
    from pathlib import Path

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
                    "thermo_style custom pe",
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
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 1:
            try:
                return float(parts[0])
            except ValueError:
                continue
    raise AssertionError("LAMMPS did not print a potential energy")


def test_copper_reference_crystal_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    model = MEAM(LIBRARY, CU, ("Cu",))
    energy = model.energy(atoms)
    assert energy == pytest.approx(_lammps_energy(atoms, LIBRARY, CU, "Cu"))
    assert model.energies(atoms).sum() == pytest.approx(energy)


def test_copper_displacement_forces_match_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms.positions[0, 0] += 0.05
    model = MEAM(LIBRARY, CU, ("Cu",))
    energy, forces = model.energy_and_forces(atoms)
    assert energy == pytest.approx(
        _lammps_energy(atoms, LIBRARY, CU, "Cu"), abs=1e-6
    )
    numeric = np.zeros_like(forces)
    step = 1e-5
    for index in range(len(atoms)):
        for axis in range(3):
            plus = atoms.copy()
            minus = atoms.copy()
            plus.positions[index, axis] += step
            minus.positions[index, axis] -= step
            numeric[index, axis] = -(model.energy(plus) - model.energy(minus))
            numeric[index, axis] /= 2.0 * step
    np.testing.assert_allclose(forces, numeric, atol=1e-5)


def test_nickel_reference_crystal_matches_lammps():
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True)
    model = MEAM(LIBRARY, NI, ("Ni",))
    assert model.energy(atoms) == pytest.approx(
        _lammps_energy(atoms, LIBRARY, NI, "Ni")
    )
