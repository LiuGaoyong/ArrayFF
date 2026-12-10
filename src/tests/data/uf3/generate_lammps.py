"""Generate the UF3 reference data with LAMMPS (``pair_style uf3``).

Requires a LAMMPS executable built with the ML-UF3 package; it is not run in
CI.  Usage::

    ASE_LAMMPSRUN_COMMAND=lmp_serial python generate_lammps.py

Writes ``reference.npz`` next to this file with, for every case, the
structure and the LAMMPS energy, forces and stress (eV, eV/A, eV/A^3).
``NbMo_test.uf3`` is a synthetic two-element potential with asymmetric
three-body tables (built from ``Nb.uf3``); it pins down the axis order of
the coefficient matrix and the handling of mixed-element triplets.
"""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np
from ase.build import bulk
from ase.calculators.lammpsrun import LAMMPS

from arrayff.data import resolve_potential
from arrayff.io.uf3 import UF3Parameters, read_uf3_lammps, write_uf3_lammps

HERE = pathlib.Path(__file__).parent
NB_UF3 = resolve_potential("Nb.uf3", "uf3")


def make_alloy_potential() -> None:
    base = read_uf3_lammps(NB_UF3)
    ((k2, c2),) = base.twobody.values()
    ((k3, c3),) = base.threebody.values()
    rng = np.random.default_rng(7)
    twobody = {
        ("Nb", "Nb"): (k2, c2),
        ("Nb", "Mo"): (k2, 0.8 * c2),
        ("Mo", "Mo"): (k2, 1.1 * c2),
    }
    threebody = {}
    for key in [
        ("Nb", "Nb", "Nb"),
        ("Nb", "Nb", "Mo"),
        ("Nb", "Mo", "Mo"),
        ("Mo", "Nb", "Nb"),
        ("Mo", "Nb", "Mo"),
        ("Mo", "Mo", "Mo"),
    ]:
        c = rng.normal(scale=2e-3, size=c3.shape)
        c[-3:, :, :] = 0.0
        c[:, -3:, :] = 0.0
        c[:, :, -3:] = 0.0
        if key[1] == key[2]:
            c = 0.5 * (c + c.transpose(1, 0, 2))
        threebody[key] = (k3, c)
    write_uf3_lammps(
        UF3Parameters(("Nb", "Mo"), twobody, threebody),
        HERE / "NbMo_test.uf3",
        author="arrayff-test",
    )


def structures() -> dict[str, tuple]:
    nb = bulk("Nb", "bcc", a=3.3, cubic=True).repeat((2, 2, 2))
    nb.rattle(0.05, seed=1)
    strained = bulk("Nb", "bcc", a=3.25).repeat((3, 3, 3))
    strained.set_cell(
        strained.cell.array @ [[1, 0.03, 0], [0, 1, 0.02], [0, 0, 1]],
        scale_atoms=True,
    )
    strained.rattle(0.04, seed=4)
    alloy = bulk("Nb", "bcc", a=3.25, cubic=True).repeat((2, 2, 2))
    alloy.rattle(0.08, seed=3)
    alloy.numbers[[1, 4, 6, 9, 13]] = 42
    return {
        "nb_uf2": (nb, "Nb.uf3", 2, ["Nb"]),
        "nb_uf3": (nb, "Nb.uf3", 3, ["Nb"]),
        "nb_triclinic_uf3": (strained, "Nb.uf3", 3, ["Nb"]),
        "nbmo_uf3": (alloy, "NbMo_test.uf3", 3, ["Nb", "Mo"]),
    }


def main() -> None:
    make_alloy_potential()
    data = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (atoms, potential, bodies, order) in structures().items():
            atoms = atoms.copy()
            atoms.calc = LAMMPS(
                pair_style=f"uf3 {bodies}",
                pair_coeff=[f"* * {HERE / potential} {' '.join(order)}"],
                specorder=order,
                tmp_dir=f"{tmp}/{name}",
            )
            data[f"{name}_numbers"] = atoms.numbers
            data[f"{name}_positions"] = atoms.positions
            data[f"{name}_cell"] = atoms.cell.array
            data[f"{name}_energy"] = atoms.get_potential_energy()
            data[f"{name}_forces"] = atoms.get_forces()
            data[f"{name}_stress"] = atoms.get_stress(voigt=False)
    np.savez(HERE / "reference.npz", **data)


if __name__ == "__main__":
    main()
