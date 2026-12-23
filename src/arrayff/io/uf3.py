"""Readers and writers for UF3 potentials.

Two formats are supported:

* the LAMMPS ``pair_style uf3`` potential file (``*.uf3``): a sequence of
  ``#UF3 POT`` blocks, one per two-body (``2B A B``) or three-body
  (``3B A B C``, ``A`` the centre) interaction;
* a JSON file with the same content (``elements``, ``onebody``,
  ``twobody``/``threebody`` maps from ``"A-B"`` / ``"A-B-C"`` to knots and
  coefficients).

In memory, three-body knots and coefficients are ordered along the
distances ``(r_ij, r_ik, r_jk)``.  The LAMMPS file lists the knots as
``jk, ik, ij`` and the coefficient matrix with the ``jk`` axis last.
"""

from __future__ import annotations

import dataclasses as dc
import json
import pathlib
import warnings
from datetime import datetime
from typing import Any

import numpy as np

__all__ = [
    "UF3Parameters",
    "read_uf3",
    "read_uf3_json",
    "read_uf3_lammps",
    "write_uf3_json",
    "write_uf3_lammps",
]

#: Axes of the LAMMPS ``COEFF_MATRIX[I][J][K]`` in memory order
#: ``(ij, ik, jk)``: ``I`` runs over the ``r_ij`` basis, ``J`` over ``r_ik``.
_LAMMPS_3B_AXES = (0, 1, 2)


@dc.dataclass
class UF3Parameters:
    """Knots and coefficients of a UF3 potential.

    Attributes
    ----------
    elements:
        Chemical symbols.
    twobody:
        ``{(a, b): (knots, coefficients)}``.
    threebody:
        ``{(centre, j, k): ((knots_ij, knots_ik, knots_jk), coefficients)}``
        with ``coefficients`` of shape ``(n_ij, n_ik, n_jk)``.
    onebody:
        Optional ``{symbol: energy}`` per atom.
    trailing_trim:
        Number of trailing coefficients fixed to zero (smooth cutoff).
    """

    elements: tuple[str, ...]
    twobody: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    threebody: dict[
        tuple[str, str, str],
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ] = dc.field(default_factory=dict)
    onebody: dict[str, float] = dc.field(default_factory=dict)
    leading_trim: int = 0
    trailing_trim: int = 3

    def copy(self) -> UF3Parameters:
        return UF3Parameters(
            elements=tuple(self.elements),
            twobody={
                k: (np.array(kn), np.array(c))
                for k, (kn, c) in self.twobody.items()
            },
            threebody={
                k: (
                    (np.array(kn[0]), np.array(kn[1]), np.array(kn[2])),
                    np.array(c),
                )
                for k, (kn, c) in self.threebody.items()
            },
            onebody=dict(self.onebody),
            leading_trim=self.leading_trim,
            trailing_trim=self.trailing_trim,
        )


# -- LAMMPS ----------------------------------------------------------------
def _numbers(line: str) -> list[float]:
    return [float(x) for x in line.split()]


def read_uf3_lammps(path: str | pathlib.Path) -> UF3Parameters:
    """Read a LAMMPS ``pair_style uf3`` potential file."""
    lines = [
        line.strip()
        for line in pathlib.Path(path)
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
        if line.strip()
    ]
    twobody: dict = {}
    threebody: dict = {}
    elements: list[str] = []
    trims: set[tuple[int, int]] = set()
    cursor = 0

    def note(*symbols: str) -> None:
        for symbol in symbols:
            if symbol not in elements:
                elements.append(symbol)

    while cursor < len(lines):
        line = lines[cursor]
        if not line.startswith("#UF3 POT"):
            cursor += 1
            continue
        header = lines[cursor + 1].split()
        kind = header[0]
        if kind == "2B":
            a, b = header[1:3]
            leading, trailing = int(header[3]), int(header[4])
            n_knots = int(lines[cursor + 2].split()[1])
            knots = np.asarray(_numbers(lines[cursor + 3]))
            n_coeff = int(lines[cursor + 4].split()[0])
            coeff = np.asarray(_numbers(lines[cursor + 5]))
            if len(knots) != n_knots or len(coeff) != n_coeff:
                raise ValueError(f"{path}: malformed 2B block {a}-{b}")
            twobody[(a, b)] = (knots, coeff)
            note(a, b)
            cursor += 6
        elif kind == "3B":
            centre, j, k = header[1:4]
            leading, trailing = int(header[4]), int(header[5])
            sizes = [int(x) for x in lines[cursor + 2].split()[3:6]]
            knots_jk = np.asarray(_numbers(lines[cursor + 3]))
            knots_ik = np.asarray(_numbers(lines[cursor + 4]))
            knots_ij = np.asarray(_numbers(lines[cursor + 5]))
            if [len(knots_jk), len(knots_ik), len(knots_ij)] != sizes:
                raise ValueError(f"{path}: malformed 3B block {centre}-{j}-{k}")
            shape = tuple(int(x) for x in lines[cursor + 6].split())
            rows = shape[0] * shape[1]
            data = np.asarray(
                [_numbers(lines[cursor + 7 + r]) for r in range(rows)]
            ).reshape(shape)
            coeff = np.transpose(data, np.argsort(_LAMMPS_3B_AXES))
            threebody[(centre, j, k)] = (
                (knots_ij, knots_ik, knots_jk),
                np.ascontiguousarray(coeff),
            )
            note(centre, j, k)
            cursor += 7 + rows
        else:
            raise ValueError(f"{path}: unknown UF3 block type {kind!r}")
        trims.add((leading, trailing))
    if not twobody:
        raise ValueError(f"{path}: no UF3 2B block found")
    if len(trims) != 1:
        raise ValueError(f"{path}: inconsistent leading/trailing trims {trims}")
    leading, trailing = trims.pop()
    return UF3Parameters(
        elements=tuple(elements),
        twobody=twobody,
        threebody=threebody,
        leading_trim=leading,
        trailing_trim=trailing,
    )


def _join(values: np.ndarray) -> str:
    return " ".join(repr(float(v)) for v in np.asarray(values).reshape(-1))


def write_uf3_lammps(
    parameters: UF3Parameters,
    path: str | pathlib.Path,
    *,
    author: str = "arrayff",
) -> None:
    """Write ``parameters`` as a LAMMPS ``pair_style uf3`` file."""
    if any(abs(float(v)) > 0.0 for v in parameters.onebody.values()):
        warnings.warn(
            "write_uf3_lammps does not store non-zero onebody energy offsets; "
            "use write_uf3_json (.json) to preserve them",
            UserWarning,
            stacklevel=2,
        )
    stamp = datetime.now().isoformat(sep=" ")
    header = f"#UF3 POT UNITS: metal DATE: {stamp} AUTHOR: {author} CITATION:"
    trims = f"{parameters.leading_trim} {parameters.trailing_trim}"
    out: list[str] = []
    for (a, b), (knots, coeff) in parameters.twobody.items():
        out += [
            header,
            f"2B {a} {b} {trims} nk",
            f"{float(knots[-1])!r} {len(knots)}",
            _join(knots),
            f"{len(coeff)}",
            _join(coeff),
            "#",
        ]
    for (centre, j, k), (knots, coeff) in parameters.threebody.items():
        knots_ij, knots_ik, knots_jk = knots
        data = np.transpose(coeff, _LAMMPS_3B_AXES)
        out += [
            header,
            f"3B {centre} {j} {k} {trims} nk",
            f"{float(knots_jk[-1])!r} {float(knots_ik[-1])!r} "
            f"{float(knots_ij[-1])!r} {len(knots_jk)} {len(knots_ik)} "
            f"{len(knots_ij)}",
            _join(knots_jk),
            _join(knots_ik),
            _join(knots_ij),
            " ".join(str(n) for n in data.shape),
        ]
        out += [_join(row) for row in data.reshape(-1, data.shape[-1])]
        out.append("#")
    pathlib.Path(path).write_text("\n".join(out) + "\n")


# -- JSON ------------------------------------------------------------------
def read_uf3_json(path: str | pathlib.Path) -> UF3Parameters:
    """Read the JSON form written by :func:`write_uf3_json`."""
    data = json.loads(
        pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    )
    twobody = {
        tuple(key.split("-")): (
            np.asarray(value["knots"], dtype=float),
            np.asarray(value["coefficients"], dtype=float),
        )
        for key, value in data.get("twobody", {}).items()
    }
    threebody = {
        tuple(key.split("-")): (
            tuple(np.asarray(k, dtype=float) for k in value["knots"]),
            np.asarray(value["coefficients"], dtype=float),
        )
        for key, value in data.get("threebody", {}).items()
    }
    return UF3Parameters(
        elements=tuple(data["elements"]),
        twobody=twobody,  # type: ignore[arg-type]
        threebody=threebody,  # type: ignore[arg-type]
        onebody={k: float(v) for k, v in data.get("onebody", {}).items()},
        leading_trim=int(data.get("leading_trim", 0)),
        trailing_trim=int(data.get("trailing_trim", 3)),
    )


def write_uf3_json(parameters: UF3Parameters, path: str | pathlib.Path) -> None:
    """Write ``parameters`` as JSON (three-body axes ``ij, ik, jk``)."""
    data: dict[str, Any] = {
        "elements": list(parameters.elements),
        "onebody": dict(parameters.onebody),
        "leading_trim": parameters.leading_trim,
        "trailing_trim": parameters.trailing_trim,
        "twobody": {
            "-".join(key): {
                "knots": np.asarray(knots).tolist(),
                "coefficients": np.asarray(coeff).tolist(),
            }
            for key, (knots, coeff) in parameters.twobody.items()
        },
        "threebody": {
            "-".join(key): {
                "knots": [np.asarray(k).tolist() for k in knots],
                "coefficients": np.asarray(coeff).tolist(),
            }
            for key, (knots, coeff) in parameters.threebody.items()
        },
    }
    pathlib.Path(path).write_text(json.dumps(data, indent=1))


def read_uf3(path: str | pathlib.Path) -> UF3Parameters:
    """Read a UF3 potential (``.json`` or LAMMPS format)."""
    if str(path).endswith(".json"):
        return read_uf3_json(path)
    return read_uf3_lammps(path)
