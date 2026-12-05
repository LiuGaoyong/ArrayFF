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

__all__ = [
    "ATOM_FIELDS",
    "BOND_FIELDS",
    "ReaxFFParameters",
    "read_ffield",
    "write_ffield",
]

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


def _number(value: float) -> str:
    # repr() is the shortest string that parses back to the same float.
    return f"{float(value)!r:>12}"


def _row(values) -> str:
    return " ".join(_number(v) for v in values)


def write_ffield(
    params: ReaxFFParameters,
    path: str | pathlib.Path,
    *,
    comment: str = "ReaxFF force field written by arrayff",
) -> None:
    """Write ``params`` in the LAMMPS ``ffield`` layout.

    :func:`read_ffield` of the written file returns the same values.
    Unused (``n.u.``) columns are written as zero.  Torsions are written
    after wildcard expansion, as explicit entries; LAMMPS gives explicit
    entries precedence, so the expanded table is equivalent.
    """
    index = {symbol: n + 1 for n, symbol in enumerate(params.elements)}

    def canonical(key: tuple[str, ...]) -> bool:
        numbers = tuple(index[s] for s in key)
        return numbers <= numbers[::-1]

    def ids(key: tuple[str, ...]) -> str:
        return " ".join(f"{index[s]:>2}" for s in key)

    lines = [comment]
    lines.append(
        f"{len(params.general):>3}       ! Number of general parameters"
    )
    lines += [f"{_number(v)} !p({n})" for n, v in enumerate(params.general)]

    lines.append(
        f"{len(params.elements):>3}    ! Nr of atoms; atomID;ro(sigma); Val;"
        "atom mass;Rvdw;Dij;gamma;ro(pi);Val(e)"
    )
    lines += [
        "            alfa;gamma(w);Val(angle);p(ovun5);n.u.;chiEEM;etaEEM;n.u.",
        "            ro(pipi);p(lp2);Heat increment;p(boc4);p(boc3);p(boc5)"
        ",n.u.;n.u.",
        "            p(ovun2);p(val3);n.u.;Val(boc);p(val5);n.u.;n.u.;n.u.",
    ]
    for symbol in params.elements:
        record = params.atoms[symbol]
        values = [
            0.0 if name is None else record[name] for name in ATOM_FIELDS
        ]
        lines.append(f" {symbol:<2} {_row(values[:8])}")
        lines += [f"    {_row(values[s : s + 8])}" for s in (8, 16, 24)]

    bonds = [key for key in params.bonds if canonical(key)]
    lines.append(
        f"{len(bonds):>3}      ! Nr of bonds; at1;at2;De(sigma);De(pi);"
        "De(pipi);p(be1);p(bo5);13corr;n.u.;p(bo6),p(ovun1)"
    )
    lines.append(
        "                      p(be2);p(bo3);p(bo4);n.u.;p(bo1);p(bo2)"
    )
    for key in bonds:
        record = params.bonds[key]
        values = [
            0.0 if name is None else record[name] for name in BOND_FIELDS
        ]
        lines.append(f" {ids(key)} {_row(values[:8])}")
        lines.append(f"       {_row(values[8:])}")

    offdiagonal = [key for key in params.offdiagonal if canonical(key)]
    lines.append(
        f"{len(offdiagonal):>3}    ! Nr of off-diagonal terms. at1;at2;Dij;"
        "RvdW;alfa;ro(sigma);ro(pi);ro(pipi)"
    )
    for key in offdiagonal:
        record = params.offdiagonal[key]
        values = [record[name] for name in OFFDIAG_FIELDS]
        lines.append(f" {ids(key)} {_row(values)}")

    angles = [
        (key, record)
        for key, records in params.angles.items()
        if canonical(key)
        for record in records
    ]
    lines.append(
        f"{len(angles):>3}    ! Nr of angles. at1;at2;at3;Thetao,o;p(val1);"
        "p(val2);p(coa1);p(val7);p(pen1);p(val4)"
    )
    for key, record in angles:
        values = [record[name] for name in ANGLE_FIELDS]
        lines.append(f" {ids(key)} {_row(values)}")

    torsions = [key for key in params.torsions if canonical(key)]
    lines.append(
        f"{len(torsions):>3}    ! Nr of torsions. at1;at2;at3;at4;;V1;V2;V3;"
        "p(tor1);p(cot1);n.u;n.u."
    )
    for key in torsions:
        record = params.torsions[key]
        values = [record[name] for name in TORSION_FIELDS] + [0.0, 0.0]
        lines.append(f" {ids(key)} {_row(values)}")

    lines.append(
        f"{len(params.hbonds):>3}    ! Nr of hydrogen bonds. at1;at2;at3;"
        "r(hb);p(hb1);p(hb2);p(hb3)"
    )
    for key, record in params.hbonds.items():
        values = [record[name] for name in HBOND_FIELDS]
        lines.append(f" {ids(key)} {_row(values)}")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")
