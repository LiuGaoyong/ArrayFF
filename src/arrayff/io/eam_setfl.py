"""Reader for the EAM ``setfl`` (alloy) format.

The layout follows LAMMPS / ``ase.calculators.eam``:

* three header lines,
* ``nelements``, element names, ``nrho drho nr dr cutoff``,
* per element: ``Z mass a lattice`` + ``nrho`` embedding values + ``nr``
  density values,
* ``nr`` values of ``r * phi`` for every ``i >= j`` pair.

Tabulated functions are stored as plain arrays so any backend can evaluate
them; interpolation happens in :mod:`arrayff.core.interp`.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from ase.data import atomic_masses, atomic_numbers, chemical_symbols

__all__ = [
    "EAMTable",
    "read_eam",
    "read_fs",
    "read_setfl",
    "template_eam",
    "write_fs",
    "write_setfl",
]


@dataclass(frozen=True)
class EAMTable:
    """Tabulated EAM functions on uniform grids.

    ``density`` has shape ``(S, nr)`` for standard ``setfl`` (``eam/alloy``)
    tables and ``(S, S, nr)`` for Finnis-Sinclair (``eam/fs``) tables, where
    ``density[src, dst]`` is the electron density contributed by a neighbour
    of species ``src`` at a centre atom of species ``dst``.
    """

    elements: tuple[int, ...]
    z: np.ndarray
    nrho: int
    drho: float
    nr: int
    dr: float
    cutoff: float
    embedded: np.ndarray  # (S, nrho)
    density: np.ndarray  # (S, nr) for setfl or (S, S, nr) for eam/fs
    rphi: np.ndarray  # (S, S, nr), symmetric

    @property
    def is_fs(self) -> bool:
        """Whether this table carries pair-dependent Finnis-Sinclair density."""
        return self.density.ndim == 3

    def index_of(self, atomic_number: int) -> int:
        matches = np.flatnonzero(self.z == int(atomic_number))
        if len(matches) == 0:
            raise KeyError(
                f"Element Z={atomic_number} is not present in the EAM table "
                f"({list(self.z)})"
            )
        return int(matches[0])


def _is_float_token(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _resolve_atomic_number(symbol: str, raw_z: int) -> int:
    z_sym = atomic_numbers.get(symbol, 0)
    if z_sym > 0:
        return int(z_sym)
    return int(raw_z)


def _consume_element_header(
    data: list[str], cursor: int, path: str | pathlib.Path
) -> tuple[int, int]:
    if cursor + 3 > len(data):
        raise ValueError(f"{path}: truncated EAM element header")
    raw_z = int(data[cursor])
    cursor += 3  # Z, mass, lattice constant
    if cursor < len(data) and not _is_float_token(data[cursor]):
        cursor += 1  # optional lattice type name (e.g. fcc, bcc)
    return raw_z, cursor


def read_setfl(path: str | pathlib.Path) -> EAMTable:
    """Read an EAM ``setfl`` file."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()
    data: list[str] = []
    for line in lines[3:]:
        data.extend(line.split())

    if not data:
        raise ValueError(f"{path}: empty EAM setfl file")
    nelements = int(data[0])
    if nelements <= 0:
        raise ValueError(f"{path}: nelements must be positive")
    names = data[1 : 1 + nelements]
    cursor = 1 + nelements
    nrho = int(data[cursor])
    drho = float(data[cursor + 1])
    nr = int(data[cursor + 2])
    dr = float(data[cursor + 3])
    cutoff = float(data[cursor + 4])
    cursor += 5
    if nrho <= 0 or nr <= 0:
        raise ValueError(f"{path}: nrho and nr must be positive")
    min_expected = (
        cursor
        + nelements * (3 + nrho + nr)
        + nr * nelements * (nelements + 1) // 2
    )
    if len(data) < min_expected:
        raise ValueError(
            f"{path}: truncated EAM setfl file "
            f"(expected at least {min_expected} values, got {len(data)})"
        )

    embedded = np.zeros((nelements, nrho))
    density = np.zeros((nelements, nr))
    z = np.zeros(nelements, dtype=int)
    for element in range(nelements):
        raw_z, cursor = _consume_element_header(data, cursor, path)
        z[element] = _resolve_atomic_number(names[element], raw_z)
        if cursor + nrho + nr > len(data):
            raise ValueError(f"{path}: truncated EAM setfl element block")
        embedded[element] = np.asarray(
            data[cursor : cursor + nrho], dtype=float
        )
        cursor += nrho
        density[element] = np.asarray(data[cursor : cursor + nr], dtype=float)
        cursor += nr

    rphi = np.zeros((nelements, nelements, nr))
    for i in range(nelements):
        for j in range(i + 1):
            if cursor + nr > len(data):
                raise ValueError(f"{path}: truncated EAM setfl pair block")
            rphi[j, i] = np.asarray(data[cursor : cursor + nr], dtype=float)
            rphi[i, j] = rphi[j, i]
            cursor += nr

    return EAMTable(
        elements=tuple(int(x) for x in z),
        z=z,
        nrho=nrho,
        drho=drho,
        nr=nr,
        dr=dr,
        cutoff=cutoff,
        embedded=embedded,
        density=density,
        rphi=rphi,
    )


def read_fs(path: str | pathlib.Path) -> EAMTable:
    """Read a LAMMPS Finnis-Sinclair ``eam/fs`` file.

    For each element ``i``, the file stores ``F_i(rho)`` followed by
    ``nelements`` density blocks ``rho_{i->j}(r)`` (contribution of neighbour
    species ``i`` at centre species ``j``).
    """
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()
    data: list[str] = []
    for line in lines[3:]:
        data.extend(line.split())

    if not data:
        raise ValueError(f"{path}: empty EAM/FS file")
    nelements = int(data[0])
    if nelements <= 0:
        raise ValueError(f"{path}: nelements must be positive")
    names = data[1 : 1 + nelements]
    cursor = 1 + nelements
    nrho = int(data[cursor])
    drho = float(data[cursor + 1])
    nr = int(data[cursor + 2])
    dr = float(data[cursor + 3])
    cutoff = float(data[cursor + 4])
    cursor += 5
    if nrho <= 0 or nr <= 0:
        raise ValueError(f"{path}: nrho and nr must be positive")
    min_expected = (
        cursor
        + nelements * (3 + nrho + nelements * nr)
        + nr * nelements * (nelements + 1) // 2
    )
    if len(data) < min_expected:
        raise ValueError(
            f"{path}: truncated EAM/FS file "
            f"(expected at least {min_expected} values, got {len(data)})"
        )

    embedded = np.zeros((nelements, nrho))
    density = np.zeros((nelements, nelements, nr))
    z = np.zeros(nelements, dtype=int)
    for elem in range(nelements):
        raw_z, cursor = _consume_element_header(data, cursor, path)
        z[elem] = _resolve_atomic_number(names[elem], raw_z)
        if cursor + nrho + nelements * nr > len(data):
            raise ValueError(f"{path}: truncated EAM/FS element block")
        embedded[elem] = np.asarray(data[cursor : cursor + nrho], dtype=float)
        cursor += nrho
        for dst in range(nelements):
            density[elem, dst] = np.asarray(
                data[cursor : cursor + nr], dtype=float
            )
            cursor += nr

    rphi = np.zeros((nelements, nelements, nr))
    for i in range(nelements):
        for j in range(i + 1):
            if cursor + nr > len(data):
                raise ValueError(f"{path}: truncated EAM/FS pair block")
            rphi[j, i] = np.asarray(data[cursor : cursor + nr], dtype=float)
            rphi[i, j] = rphi[j, i]
            cursor += nr

    return EAMTable(
        elements=tuple(int(x) for x in z),
        z=z,
        nrho=nrho,
        drho=drho,
        nr=nr,
        dr=dr,
        cutoff=cutoff,
        embedded=embedded,
        density=density,
        rphi=rphi,
    )


def read_eam(path: str | pathlib.Path) -> EAMTable:
    """Read either a ``setfl`` (``eam/alloy``) or ``eam/fs`` file."""
    p = pathlib.Path(path)
    if p.suffix.lower() == ".fs" or p.name.lower().endswith(".eam.fs"):
        return read_fs(p)
    return read_setfl(p)


def template_eam(
    elements: tuple[int, ...] | list[int],
    *,
    cutoff: float = 5.0,
    nrho: int = 100,
    drho: float = 0.05,
    nr: int = 100,
    fs: bool = False,
) -> EAMTable:
    """Create a smooth, physically sensible initial :class:`EAMTable`.

    Suitable for training an :class:`~arrayff.models.eam._torch.EAMTorch`
    potential from scratch.  ``density`` and ``rphi`` vanish smoothly at
    ``cutoff``.
    """
    z = np.asarray(sorted(int(x) for x in elements), dtype=int)
    if z.size == 0:
        raise ValueError("template_eam requires at least one element")
    if nrho < 4 or nr < 4:
        raise ValueError("nrho and nr must be at least 4")
    dr = float(cutoff) / float(nr - 1)
    rho = np.arange(nrho, dtype=float) * float(drho)
    r = np.arange(nr, dtype=float) * dr
    smooth = np.clip(1.0 - r / float(cutoff), 0.0, None) ** 3

    nelem = len(z)
    embedded = np.broadcast_to(-0.1 * np.sqrt(rho + 1e-4), (nelem, nrho)).copy()
    if fs:
        density = np.broadcast_to(
            0.5 * smooth, (nelem, nelem, nr)
        ).copy()
    else:
        density = np.broadcast_to(0.5 * smooth, (nelem, nr)).copy()
    rphi = np.zeros((nelem, nelem, nr), dtype=float)
    rphi[:, :, :] = 0.1 * smooth[None, None, :]
    return EAMTable(
        elements=tuple(int(x) for x in z),
        z=z,
        nrho=int(nrho),
        drho=float(drho),
        nr=int(nr),
        dr=dr,
        cutoff=float(cutoff),
        embedded=embedded,
        density=density,
        rphi=rphi,
    )


def write_setfl(
    table: EAMTable,
    path: str | pathlib.Path,
    *,
    comment: str = "Generated by ArrayFF",
) -> pathlib.Path:
    """Write an :class:`EAMTable` in LAMMPS ``setfl`` format."""
    if table.is_fs:
        raise ValueError(
            "Cannot write a Finnis-Sinclair (eam/fs) table with write_setfl; "
            "use write_fs instead."
        )
    target = pathlib.Path(path)
    symbols = [
        chemical_symbols[z] if 0 < z < len(chemical_symbols) else f"X{z}"
        for z in table.z
    ]
    lines = [
        comment,
        "EAM setfl potential",
        "Written by arrayff.io.eam_setfl.write_setfl",
        f"{len(table.z)} " + " ".join(symbols),
        f"{table.nrho} {table.drho:.16e} {table.nr} {table.dr:.16e} "
        f"{table.cutoff:.16e}",
    ]

    def _format_array(values: np.ndarray) -> list[str]:
        flat = np.asarray(values, dtype=float).reshape(-1)
        out = []
        for start in range(0, len(flat), 5):
            chunk = flat[start : start + 5]
            out.append(" ".join(f"{v:24.16e}" for v in chunk))
        return out

    for idx, z_val in enumerate(table.z):
        mass = (
            float(atomic_masses[z_val])
            if 0 < z_val < len(atomic_masses)
            else 1.0
        )
        lines.append(f"{int(z_val)} {mass:.6f} 4.0000 fcc")
        lines.extend(_format_array(table.embedded[idx]))
        lines.extend(_format_array(table.density[idx]))

    for i in range(len(table.z)):
        for j in range(i + 1):
            lines.extend(_format_array(table.rphi[j, i]))

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def write_fs(
    table: EAMTable,
    path: str | pathlib.Path,
    *,
    comment: str = "Generated by ArrayFF",
) -> pathlib.Path:
    """Write an :class:`EAMTable` in LAMMPS ``eam/fs`` format."""
    target = pathlib.Path(path)
    symbols = [
        chemical_symbols[z] if 0 < z < len(chemical_symbols) else f"X{z}"
        for z in table.z
    ]
    lines = [
        comment,
        "EAM Finnis-Sinclair potential",
        "Written by arrayff.io.eam_setfl.write_fs",
        f"{len(table.z)} " + " ".join(symbols),
        f"{table.nrho} {table.drho:.16e} {table.nr} {table.dr:.16e} "
        f"{table.cutoff:.16e}",
    ]

    def _format_array(values: np.ndarray) -> list[str]:
        flat = np.asarray(values, dtype=float).reshape(-1)
        out = []
        for start in range(0, len(flat), 5):
            chunk = flat[start : start + 5]
            out.append(" ".join(f"{v:24.16e}" for v in chunk))
        return out

    nelem = len(table.z)
    for idx, z_val in enumerate(table.z):
        mass = (
            float(atomic_masses[z_val])
            if 0 < z_val < len(atomic_masses)
            else 1.0
        )
        lines.append(f"{int(z_val)} {mass:.6f} 4.0000 fcc")
        lines.extend(_format_array(table.embedded[idx]))
        for dst in range(nelem):
            rho_arr = (
                table.density[idx, dst] if table.is_fs else table.density[idx]
            )
            lines.extend(_format_array(rho_arr))

    for i in range(nelem):
        for j in range(i + 1):
            lines.extend(_format_array(table.rphi[j, i]))

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
