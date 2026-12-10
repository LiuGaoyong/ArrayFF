"""Generate the ReaxFF reference data with LAMMPS (``pair_style reaxff``).

Requires a LAMMPS executable built with the REAXFF package (and QEQ); it is
not run in CI.  Usage::

    LAMMPS_COMMAND=lmp_serial python generate_lammps.py

For every structure the script runs ``units real`` LAMMPS with
``fix qeq/reaxff`` and ``compute pair reaxff`` and stores, converted to eV /
Angstrom: the 14 energy terms of ``compute pair reaxff``, the total energy,
forces, stress and the equilibrated charges, in ``reference.npz``.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile

import numpy as np
from ase import Atoms, units
from ase.build import molecule
from ase.io import write

from arrayff.data import resolve_potential

HERE = pathlib.Path(__file__).parent
FFIELD = resolve_potential("ffield.reax.cho", "reaxff")
ORDER = ["C", "H", "O"]
KCAL = units.kcal / units.mol
ATM = 1.01325 * units.bar

#: Labels of ``compute pair reaxff`` (vector entries 1..14).
TERMS = (
    "bond",
    "atom",
    "lone_pair",
    "molecular",
    "angle",
    "penalty",
    "coalition",
    "hbond",
    "torsion",
    "conjugation",
    "vdw",
    "coulomb",
    "efield",
    "polarization",
)

INPUT = """
units real
atom_style charge
boundary p p p
atom_modify map array sort 0 0.0
read_data data.lmp
pair_style reaxff NULL checkqeq yes
pair_coeff * * {ffield} {order}
neighbor 2.0 bin
fix q all qeq/reaxff 1 0.0 10.0 1.0e-14 reaxff maxiter 4000
compute r all pair reaxff
thermo_style custom step pe {terms} pxx pyy pzz pyz pxz pxy
thermo_modify format float %.15g
dump d all custom 1 dump.out id q fx fy fz
dump_modify d sort id format float %.15g
run 0
"""


def _box(atoms: Atoms, size: float) -> Atoms:
    atoms = atoms.copy()
    atoms.set_cell([size, size, size])
    atoms.center()
    atoms.pbc = True
    return atoms


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(11)
    cases = {}
    for name in ("CH3CH2OH", "CO", "C2H2", "H2CO", "CH3OH", "CO2", "HCOOH"):
        mol = molecule(name)
        mol.rattle(0.05, seed=int(rng.integers(1000)))
        cases[name.lower()] = _box(mol, 30.0)
    c2 = Atoms("C2", positions=[[0, 0, 0], [1.24, 0, 0]])
    cases["c2"] = _box(c2, 30.0)
    dimer = molecule("H2O") + molecule("H2O")
    dimer.positions[3:] += [2.9, 0.0, 0.0]
    dimer.positions[3:] = (dimer.positions[3:] - dimer.positions[3]) @ (
        np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    ) + dimer.positions[3]
    dimer.rattle(0.03, seed=5)
    cases["water_dimer"] = _box(dimer, 30.0)

    # A periodic mixture (dense enough for images inside every cutoff).
    pieces = ["H2O"] * 10 + ["CH3OH"] * 3 + ["CO"] * 2 + ["H2CO"] * 2
    cell = 10.5
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1)
    sites = grid.reshape(-1, 3)[rng.permutation(27)[: len(pieces)]]
    mixture = Atoms(cell=[cell] * 3, pbc=True)
    for name, site in zip(pieces, sites):
        mol = molecule(name)
        mol.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COP")
        mol.translate((site + 0.5) * cell / 3 - mol.get_center_of_mass())
        mixture += mol
    mixture.rattle(0.05, seed=9)
    cases["mixture"] = mixture
    return cases


def run(atoms: Atoms, command: str) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        write(
            f"{tmp}/data.lmp",
            atoms,
            format="lammps-data",
            atom_style="charge",
            specorder=ORDER,
            units="real",
            masses=True,
        )
        terms = " ".join(f"c_r[{k}]" for k in range(1, 15))
        script = INPUT.format(ffield=FFIELD, order=" ".join(ORDER), terms=terms)
        pathlib.Path(f"{tmp}/in.lmp").write_text(script)
        subprocess.run(
            [command, "-in", "in.lmp", "-log", "log.lammps", "-screen", "none"],
            cwd=tmp,
            check=True,
        )
        log = pathlib.Path(f"{tmp}/log.lammps").read_text().splitlines()
        header = next(
            i
            for i, line in enumerate(log)
            if line.split()[:2] == ["Step", "PotEng"]
        )
        values = np.array(log[header + 1].split(), dtype=float)
        dump = pathlib.Path(f"{tmp}/dump.out").read_text().splitlines()
        start = next(
            i for i, line in enumerate(dump) if line.startswith("ITEM: ATOMS")
        )
        table = np.array(
            [line.split() for line in dump[start + 1 :]], dtype=float
        )
    pressure = values[16:22]
    stress = -ATM * np.array(
        [
            [pressure[0], pressure[5], pressure[4]],
            [pressure[5], pressure[1], pressure[3]],
            [pressure[4], pressure[3], pressure[2]],
        ]
    )
    return {
        "energy": values[1] * KCAL,
        "terms": values[2:16] * KCAL,
        "forces": table[:, 2:5] * KCAL,
        "charges": table[:, 1],
        "stress": stress,
    }


def main() -> None:
    command = os.environ.get("LAMMPS_COMMAND", "lmp_serial")
    data = {"term_names": np.array(TERMS)}
    for name, atoms in structures().items():
        result = run(atoms, command)
        data[f"{name}_numbers"] = atoms.numbers
        data[f"{name}_positions"] = atoms.positions
        data[f"{name}_cell"] = atoms.cell.array
        for key, value in result.items():
            data[f"{name}_{key}"] = value
    np.savez(HERE / "reference.npz", **data)


if __name__ == "__main__":
    main()
