"""Readers for LAMMPS ``library.meam`` and ``.meam`` parameter files."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

__all__ = [
    "MEAMElement",
    "MEAMFile",
    "read_library",
    "read_meam_file",
    "write_library",
    "write_meam_file",
]

_LATTICES = {
    "fcc": "fcc",
    "bcc": "bcc",
    "hcp": "hcp",
    "dia": "dia",
    "sc": "sc",
    "dim": "dim",
    "b1": "b1",
    "b2": "b2",
    "l12": "l12",
}


@dataclass
class MEAMElement:
    """One element block of a MEAM library file."""

    name: str
    lattice: str
    z: int
    atomic_number: int
    mass: float
    alpha: float
    beta: tuple[float, float, float, float]
    alat: float
    esub: float
    asub: float
    t: tuple[float, float, float, float]
    rozero: float
    ibar: int


@dataclass
class MEAMFile:
    """Overrides from a LAMMPS ``.meam`` parameter file."""

    rc: float = 4.0
    delr: float = 0.1
    augt1: int = 1
    ialloy: int = 0
    erose_form: int = 0
    emb_lin_neg: int = 0
    bkgd_dyn: int = 0
    mix_ref_t: int = 0
    gsmooth_factor: float = 99.0
    nn2: dict[tuple[int, int], int] = field(default_factory=dict)
    cmin: dict[tuple[int, int, int], float] = field(default_factory=dict)
    cmax: dict[tuple[int, int, int], float] = field(default_factory=dict)
    attrac: dict[tuple[int, int], float] = field(default_factory=dict)
    repuls: dict[tuple[int, int], float] = field(default_factory=dict)
    zbl: dict[tuple[int, int], int] = field(default_factory=dict)
    re: dict[tuple[int, int], float] = field(default_factory=dict)
    alpha_pair: dict[tuple[int, int], float] = field(default_factory=dict)
    ec: dict[tuple[int, int], float] = field(default_factory=dict)
    delta: dict[tuple[int, int], float] = field(default_factory=dict)
    lattce: dict[tuple[int, int], str] = field(default_factory=dict)
    rho0: dict[int, float] = field(default_factory=dict)


def _tokens(line: str) -> list[str]:
    text = line.split("#", 1)[0].strip()
    if not text:
        return []
    return text.replace("'", " ").split()


def read_library(path: str | pathlib.Path) -> dict[str, MEAMElement]:
    """Read a MEAM library file, keyed by element name."""
    elements: dict[str, MEAMElement] = {}
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    rows: list[list[str]] = []
    for line in lines:
        tokens = _tokens(line)
        if tokens:
            rows.append(tokens)
    cursor = 0
    while cursor + 2 < len(rows):
        header, second, third = rows[cursor : cursor + 3]
        if len(header) < 5 or len(second) < 8 or len(third) < 6:
            cursor += 1
            continue
        name = header[0]
        lattice = header[1].lower()
        if lattice not in _LATTICES and lattice not in ("dia3", "l12"):
            cursor += 1
            continue
        if name not in elements:
            elements[name] = MEAMElement(
                name=name,
                lattice=lattice,
                z=int(float(header[2])),
                atomic_number=int(float(header[3])),
                mass=float(header[4]),
                alpha=float(second[0]),
                beta=tuple(float(value) for value in second[1:5]),  # type: ignore[arg-type]
                alat=float(second[5]),
                esub=float(second[6]),
                asub=float(second[7]),
                t=(
                    float(third[0]),
                    float(third[1]),
                    float(third[2]),
                    float(third[3]),
                ),
                rozero=float(third[4]),
                ibar=int(float(third[5])),
            )
        cursor += 3
    if not elements:
        raise ValueError(f"{path}: no MEAM elements found")
    return elements


def _index_key(text: str) -> tuple[int, ...]:
    body = text[text.index("(") + 1 : text.index(")")]
    return tuple(int(part) - 1 for part in body.split(","))


def read_meam_file(path: str | pathlib.Path | None) -> MEAMFile:
    """Read a ``.meam`` override file.  ``None`` returns the LAMMPS defaults."""
    params = MEAMFile()
    if path is None:
        return params
    scalars = {
        "rc": "rc",
        "delr": "delr",
        "augt1": "augt1",
        "ialloy": "ialloy",
        "erose_form": "erose_form",
        "emb_lin_neg": "emb_lin_neg",
        "bkgd_dyn": "bkgd_dyn",
        "mix_ref_t": "mix_ref_t",
        "mixture_ref_t": "mix_ref_t",
        "gsmooth_factor": "gsmooth_factor",
    }
    int_scalars = {
        "augt1",
        "ialloy",
        "erose_form",
        "emb_lin_neg",
        "bkgd_dyn",
        "mix_ref_t",
        "mixture_ref_t",
    }
    tables = {
        "nn2": params.nn2,
        "cmin": params.cmin,
        "cmax": params.cmax,
        "attrac": params.attrac,
        "repuls": params.repuls,
        "zbl": params.zbl,
        "re": params.re,
        "alpha": params.alpha_pair,
        "ec": params.ec,
        "delta": params.delta,
    }
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        low = key.lower()
        if low in scalars:
            number: float | int = float(value)
            if low in int_scalars:
                number = int(number)
            setattr(params, scalars[low], number)
            continue
        if "(" not in key or ")" not in key:
            continue
        name = key.split("(", 1)[0].strip().lower()
        idx = _index_key(key)
        if name == "lattce" and len(idx) == 2:
            params.lattce[(idx[0], idx[1])] = value.strip().strip("'\"").lower()
            continue
        if name == "rho0" and len(idx) == 1:
            params.rho0[idx[0]] = float(value)
            continue
        if name not in tables:
            continue
        if name in ("nn2", "zbl"):
            tables[name][idx] = int(float(value))  # type: ignore[index]
        else:
            tables[name][idx] = float(value)  # type: ignore[index]
    return params


def _float(value: float) -> str:
    # repr() is the shortest string that parses back to the same float.
    return repr(float(value))


def write_library(
    elements: dict[str, MEAMElement], path: str | pathlib.Path
) -> None:
    """Write ``elements`` as a LAMMPS ``library.meam`` file.

    :func:`read_library` of the written file returns the same values.
    """
    lines = ["# MEAM library written by arrayff"]
    for element in elements.values():
        lines.append(
            f"'{element.name}' '{element.lattice}' {element.z}. "
            f"{element.atomic_number} {_float(element.mass)}"
        )
        values = (
            element.alpha,
            *element.beta,
            element.alat,
            element.esub,
            element.asub,
        )
        lines.append(" ".join(_float(v) for v in values))
        lines.append(
            " ".join(_float(v) for v in (*element.t, element.rozero))
            + f" {int(element.ibar)}"
        )
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


def write_meam_file(params: MEAMFile, path: str | pathlib.Path) -> None:
    """Write ``params`` as a LAMMPS ``.meam`` parameter file.

    Every scalar is written explicitly; table entries use the 1-based
    element indices of the ``pair_coeff`` line.
    """
    lines = [
        "# MEAM parameters written by arrayff",
        f"rc = {_float(params.rc)}",
        f"delr = {_float(params.delr)}",
        f"augt1 = {int(params.augt1)}",
        f"ialloy = {int(params.ialloy)}",
        f"erose_form = {int(params.erose_form)}",
        f"emb_lin_neg = {int(params.emb_lin_neg)}",
        f"bkgd_dyn = {int(params.bkgd_dyn)}",
        f"mixture_ref_t = {int(params.mix_ref_t)}",
        f"gsmooth_factor = {_float(params.gsmooth_factor)}",
    ]
    tables = (
        ("nn2", params.nn2, True),
        ("zbl", params.zbl, True),
        ("Cmin", params.cmin, False),
        ("Cmax", params.cmax, False),
        ("attrac", params.attrac, False),
        ("repuls", params.repuls, False),
        ("re", params.re, False),
        ("alpha", params.alpha_pair, False),
        ("Ec", params.ec, False),
        ("delta", params.delta, False),
    )
    for name, table, integer in tables:
        for key, value in sorted(table.items()):
            index = ",".join(str(n + 1) for n in key)
            text = str(int(value)) if integer else _float(value)
            lines.append(f"{name}({index}) = {text}")
    for key, lat in sorted(params.lattce.items()):
        index = ",".join(str(n + 1) for n in key)
        lines.append(f"lattce({index}) = '{lat}'")
    for key, rho_val in sorted(params.rho0.items()):
        lines.append(f"rho0({key + 1}) = {_float(rho_val)}")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")
