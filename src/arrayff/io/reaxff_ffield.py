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
import warnings

import numpy as np

__all__ = [
    "ATOM_FIELDS",
    "BOND_FIELDS",
    "ReaxFFParameters",
    "read_ffield",
    "template_ffield",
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
    lines = (
        pathlib.Path(path)
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
    )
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
        elem_symbol = first[0]
        values = [float(x) for x in first[1:9]]
        for _ in range(3):
            values += _values(take(), 8)
        record = {
            name: value
            for name, value in zip(ATOM_FIELDS, values, strict=True)
            if name is not None
        }
        if record["mass"] < 21.0:
            record["valency_val"] = record["valency_boc"]
        if elem_symbol in atoms:
            warnings.warn(
                f"{path}: duplicate ReaxFF atom symbol {elem_symbol!r}; "
                "later entry overwrites earlier one",
                UserWarning,
                stacklevel=2,
            )
        elements.append(elem_symbol)
        atoms[elem_symbol] = record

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
            for name, value in zip(BOND_FIELDS, values, strict=True)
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
        record = dict(
            zip(OFFDIAG_FIELDS, (float(x) for x in words[2:8]), strict=True)
        )
        offdiagonal[(a, b)] = offdiagonal[(b, a)] = record

    n_angles = int(take().split()[0])
    angles: dict = {}
    for _ in range(n_angles):
        words = take().split()
        if not known(*words[:3]):
            continue
        i, j, k = (symbol(w) for w in words[:3])
        record = dict(
            zip(ANGLE_FIELDS, (float(x) for x in words[3:10]), strict=True)
        )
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
        record = dict(
            zip(TORSION_FIELDS, (float(x) for x in words[4:9]), strict=True)
        )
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
                zip(HBOND_FIELDS, (float(x) for x in words[3:7]), strict=True)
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
        values = [0.0 if name is None else record[name] for name in ATOM_FIELDS]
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
        values = [0.0 if name is None else record[name] for name in BOND_FIELDS]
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


def template_ffield(
    elements: tuple[str, ...] | list[str],
    *,
    swb: float = 10.0,
) -> ReaxFFParameters:
    """Create a numerically stable initial :class:`ReaxFFParameters` template.

    Useful for training :class:`~arrayff.models.reaxff._torch.ReaxFFTorch`
    from scratch when no pre-existing ``ffield`` file is supplied.
    """
    from ase.data import atomic_masses, atomic_numbers, covalent_radii

    symbols = tuple(dict.fromkeys(str(s) for s in elements))
    if not symbols:
        raise ValueError("template_ffield requires at least one element")

    general = np.zeros(39, dtype=float)
    general[0] = 50.0  # p_boc1
    general[1] = 9.5469  # p_boc2
    general[2] = 26.5405  # p_coa2
    general[3] = 1.7224  # p_trip4
    general[4] = 6.8702  # p_trip3
    general[5] = 60.4850  # k_c2
    general[6] = 1.0588  # p_ovun6
    general[7] = 4.6000  # p_trip2
    general[8] = 12.1176  # p_ovun7
    general[9] = 13.3056  # p_ovun8
    general[10] = -70.5044  # p_trip1
    general[11] = 0.0  # swa (lower taper radius)
    general[12] = float(swb)  # swb (upper taper radius)
    general[14] = 33.8667  # p_val7
    general[15] = 6.0891  # p_lp1
    general[16] = 1.0563  # p_val9
    general[17] = 2.0384  # p_val10
    general[19] = 6.9290  # p_pen2
    general[20] = 0.3989  # p_pen3
    general[21] = 3.9954  # p_pen4
    general[23] = 5.7796  # p_tor2
    general[24] = 10.0000  # p_tor3
    general[25] = 1.9487  # p_tor4
    general[27] = 2.1645  # p_cot2
    general[28] = 1.5591  # p_vdW1
    general[29] = 0.1000  # bo_cut (0.01 * 0.1 = 0.001)
    general[30] = 2.1365  # p_coa4
    general[31] = 0.6991  # p_ovun4
    general[32] = 50.0000  # p_ovun3
    general[33] = 1.8512  # p_val8
    general[38] = 1.4155  # p_coa3

    atoms: dict[str, dict[str, float]] = {}
    for sym in symbols:
        z = int(atomic_numbers[sym])
        mass = float(atomic_masses[z])
        rcov = float(covalent_radii[z]) if covalent_radii[z] > 0 else 1.1
        atoms[sym] = {
            "r_s": rcov * 1.1,
            "valency": 4.0,
            "mass": mass,
            "r_vdw": rcov * 1.75,
            "epsilon": 0.15,
            "gamma": 0.75,
            "r_pi": -0.1,
            "valency_e": 4.0,
            "alpha": 10.0,
            "gamma_w": 5.0,
            "valency_boc": 4.0,
            "p_ovun5": 0.0,
            "chi": 4.5,
            "eta": 6.0,
            "p_hbond": 0.0,
            "r_pi_pi": -0.1,
            "p_lp2": 0.0,
            "b_o_131": 4.0,
            "b_o_132": 30.0,
            "b_o_133": 0.5,
            "p_ovun2": -3.0,
            "p_val3": 3.0,
            "valency_val": 4.0,
            "p_val5": 2.5,
            "rcore2": 0.0,
            "ecore2": 0.0,
            "acore2": 0.0,
        }

    bonds: dict[tuple[str, str], dict[str, float]] = {}
    for i, a in enumerate(symbols):
        for b in symbols[i:]:
            rec = {
                "De_s": 80.0,
                "De_p": 0.0,
                "De_pp": 0.0,
                "p_be1": 0.25,
                "p_bo5": -0.3,
                "v13cor": 1.0,
                "p_bo6": 15.0,
                "p_ovun1": 0.4,
                "p_be2": 0.5,
                "p_bo3": -0.3,
                "p_bo4": 15.0,
                "p_bo1": -0.1,
                "p_bo2": 6.0,
                "ovc": 1.0,
            }
            bonds[(a, b)] = rec
            bonds[(b, a)] = rec

    angles: dict[tuple[str, str, str], list[dict[str, float]]] = {}
    for centre in symbols:
        for i, a in enumerate(symbols):
            for b in symbols[i:]:
                rec = {
                    "theta_00": 109.47,
                    "p_val1": 15.0,
                    "p_val2": 1.5,
                    "p_coa1": 0.0,
                    "p_val7": 1.0,
                    "p_pen1": 0.0,
                    "p_val4": 1.0,
                }
                angles[(a, centre, b)] = [rec]
                angles[(b, centre, a)] = [rec]

    return ReaxFFParameters(
        general=general,
        elements=symbols,
        atoms=atoms,
        bonds=bonds,
        offdiagonal={},
        angles=angles,
        torsions={},
        hbonds={},
    )
