"""Reader for ReaxFF force field files (``ffield``).

The layout follows LAMMPS ``reaxff_ffield.cpp``: a header line, the general
parameters, then the atom (4 lines each), bond (2 lines each), off-diagonal,
angle, torsion and hydrogen-bond sections.  Values are kept in the file's
units (kcal/mol, Angstrom, degrees); conversions happen in the model.

Two LAMMPS conventions are applied here because they change parameters:

* for first-row elements (mass < 21) ``valency_val`` is set to
  ``valency_boc``;
* torsions written as ``0 X Y 0`` apply to every outer pair of elements
  unless an explicit entry exists (explicit entries win).
"""

from __future__ import annotations

import dataclasses as dc
import pathlib

import numpy as np

__all__ = ["ATOM_FIELDS", "BOND_FIELDS", "ReaxFFParameters", "read_ffield"]

#: Names of the 32 per-atom values; ``None`` marks unused columns.
ATOM_FIELDS = (
    "r_s", "valency", "mass", "r_vdw", "epsilon", "gamma", "r_pi",
    "valency_e",
    "alpha", "gamma_w", "valency_boc", "p_ovun5", None, "chi", "eta",
    "p_hbond",
    "r_pi_pi", "p_lp2", None, "b_o_131", "b_o_132", "b_o_133", None, None,
    "p_ovun2", "p_val3", None, "valency_val", "p_val5", "rcore2", "ecore2",
    "acore2",
)  # fmt: skip

#: Names of the 16 per-bond values.
BOND_FIELDS = (
    "De_s", "De_p", "De_pp", "p_be1", "p_bo5", "v13cor", "p_bo6", "p_ovun1",
    "p_be2", "p_bo3", "p_bo4", None, "p_bo1", "p_bo2", "ovc", None,
)  # fmt: skip

OFFDIAG_FIELDS = ("D", "r_vdW", "alpha", "r_s", "r_p", "r_pp")
ANGLE_FIELDS = (
    "theta_00", "p_val1", "p_val2", "p_coa1", "p_val7", "p_pen1", "p_val4",
)  # fmt: skip
TORSION_FIELDS = ("V1", "V2", "V3", "p_tor1", "p_cot1")
HBOND_FIELDS = ("r0_hb", "p_hb1", "p_hb2", "p_hb3")


@dc.dataclass
class ReaxFFParameters:
    """Parsed ReaxFF force field (file units).

    Attributes
    ----------
    general:
        The general parameters ``gp.l[0..]``.
    elements:
        Symbols in file order.
    atoms:
        ``{symbol: {name: value}}``.
    bonds, offdiagonal:
        ``{(a, b): {name: value}}`` (both orders stored).
    angles:
        ``{(i, j, k): [{name: value}, ...]}`` with ``j`` the centre; both
        ``(i, j, k)`` and ``(k, j, i)`` are stored.
    torsions:
        ``{(i, j, k, l): {name: value}}`` after wildcard expansion.
    hbonds:
        ``{(donor, hydrogen, acceptor): {name: value}}``.
    """

    general: np.ndarray
    elements: tuple[str, ...]
    atoms: dict[str, dict[str, float]]
    bonds: dict[tuple[str, str], dict[str, float]]
    offdiagonal: dict[tuple[str, str], dict[str, float]]
    angles: dict[tuple[str, str, str], list[dict[str, float]]]
    torsions: dict[tuple[str, str, str, str], dict[str, float]]
    hbonds: dict[tuple[str, str, str], dict[str, float]]


def _values(line: str, count: int) -> list[float]:
    words = line.split("!")[0].split()
    return [float(w) for w in words[:count]]


def read_ffield(path: str | pathlib.Path) -> ReaxFFParameters:
    """Parse a ReaxFF ``ffield`` file."""
    lines = pathlib.Path(path).read_text().splitlines()
    cursor = 1

    def take() -> str:
        nonlocal cursor
        line = lines[cursor]
        cursor += 1
        return line

    n_general = int(take().split()[0])
    general = np.array([_values(take(), 1)[0] for _ in range(n_general)])

    n_atoms = int(take().split()[0])
    cursor += 3  # header lines
    elements: list[str] = []
    atoms: dict[str, dict[str, float]] = {}
    for _ in range(n_atoms):
        first = take().split()
        symbol = first[0]
        values = [float(x) for x in first[1:9]]
        for _ in range(3):
            values += _values(take(), 8)
        record = {
            name: value
            for name, value in zip(ATOM_FIELDS, values)
            if name is not None
        }
        if record["mass"] < 21.0:
            record["valency_val"] = record["valency_boc"]
        elements.append(symbol)
        atoms[symbol] = record

    def known(*indices: str) -> bool:
        # LAMMPS silently skips entries that refer to undefined elements.
        return all(1 <= int(i) <= len(elements) for i in indices)

    def symbol(index: str) -> str:
        return elements[int(index) - 1]

    n_bonds = int(take().split()[0])
    cursor += 1
    bonds: dict = {}
    for _ in range(n_bonds):
        first = take().split()
        values = [float(x) for x in first[2:10]] + _values(take(), 8)
        if not known(*first[:2]):
            continue
        record = {
            name: value
            for name, value in zip(BOND_FIELDS, values)
            if name is not None
        }
        a, b = symbol(first[0]), symbol(first[1])
        bonds[(a, b)] = bonds[(b, a)] = record

    n_offdiag = int(take().split()[0])
    offdiagonal: dict = {}
    for _ in range(n_offdiag):
        words = take().split()
        if not known(*words[:2]):
            continue
        a, b = symbol(words[0]), symbol(words[1])
        record = dict(zip(OFFDIAG_FIELDS, (float(x) for x in words[2:8])))
        offdiagonal[(a, b)] = offdiagonal[(b, a)] = record

    n_angles = int(take().split()[0])
    angles: dict = {}
    for _ in range(n_angles):
        words = take().split()
        if not known(*words[:3]):
            continue
        i, j, k = (symbol(w) for w in words[:3])
        record = dict(zip(ANGLE_FIELDS, (float(x) for x in words[3:10])))
        angles.setdefault((i, j, k), []).append(record)
        if i != k:
            angles.setdefault((k, j, i), []).append(record)

    n_torsions = int(take().split()[0])
    explicit: dict = {}
    wildcard: dict = {}
    for _ in range(n_torsions):
        words = take().split()
        index = [int(w) for w in words[:4]]
        if not known(*words[1:3]) or not all(
            0 <= n <= len(elements) for n in index
        ):
            continue
        record = dict(zip(TORSION_FIELDS, (float(x) for x in words[4:9])))
        if index[0] > 0 and index[3] > 0:
            i, j, k, l_ = (elements[n - 1] for n in index)
            explicit[(i, j, k, l_)] = explicit[(l_, k, j, i)] = record
        else:
            j, k = elements[index[1] - 1], elements[index[2] - 1]
            wildcard[(j, k)] = wildcard[(k, j)] = record
    torsions = {}
    for (j, k), record in wildcard.items():
        for i in elements:
            for l_ in elements:
                torsions[(i, j, k, l_)] = record
    torsions.update(explicit)

    hbonds: dict = {}
    if cursor < len(lines) and lines[cursor].split():
        n_hbonds = int(take().split()[0])
        for _ in range(n_hbonds):
            words = take().split()
            if not known(*words[:3]):
                continue
            i, j, k = (symbol(w) for w in words[:3])
            hbonds[(i, j, k)] = dict(
                zip(HBOND_FIELDS, (float(x) for x in words[3:7]))
            )

    return ReaxFFParameters(
        general=general,
        elements=tuple(elements),
        atoms=atoms,
        bonds=bonds,
        offdiagonal=offdiagonal,
        angles=angles,
        torsions=torsions,
        hbonds=hbonds,
    )
