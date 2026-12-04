"""Write a LAMMPS ``pair_style meam`` reference for the MEAM tests.

Run from the repository root:

    python src/tests/data/meam/generate_lammps.py

The numpy archive is optional: ``test_meam.py`` also calls LAMMPS directly.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import write

LIBRARY = "/opt/homebrew/share/lammps/potentials/library.meam"
_CU = "/opt/homebrew/share/lammps/potentials/Cu.meam"
_NI = "/opt/homebrew/share/lammps/potentials/Ni.meam"
HERE = Path(__file__).resolve().parent


def _energy(atoms, library: str, meam: str, element: str) -> float:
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
            ["lmp_serial", "-in", str(script)],
            cwd=folder,
            capture_output=True,
            text=True,
            check=True,
        )
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 1:
            try:
                return float(parts[0])
            except ValueError:
                continue
    raise RuntimeError("no energy in LAMMPS output")


def main() -> None:
    copper = bulk("Cu", "fcc", a=3.62, cubic=True)
    nickel = bulk("Ni", "fcc", a=3.52, cubic=True)
    path = HERE / "reference.npz"
    np.savez(
        path,
        cu_energy=_energy(copper, LIBRARY, _CU, "Cu"),
        ni_energy=_energy(nickel, LIBRARY, _NI, "Ni"),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
