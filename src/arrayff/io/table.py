"""Reader and writer for LAMMPS ``pair_style table`` potential files.

Supports multi-section table files with ``N``, ``R``, ``RSQ``, ``FPRIME``
and ``EQ`` header keywords and ``index r energy force`` data rows.
"""

from __future__ import annotations

import dataclasses as dc
import pathlib
from collections.abc import Mapping
from typing import overload

import numpy as np

__all__ = ["TableSection", "read_table", "write_table"]

_HEADER_KEYS = frozenset({"N", "R", "RSQ", "BITMAP", "FPRIME", "EQ"})


@dc.dataclass(frozen=True)
class TableSection:
    """One named section of a LAMMPS ``pair_style table`` file."""

    keyword: str
    r: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    grid_type: str = "R"
    rlo: float | None = None
    rhi: float | None = None
    fprime: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        r = np.asarray(self.r, dtype=np.float64)
        e = np.asarray(self.energy, dtype=np.float64)
        f = np.asarray(self.force, dtype=np.float64)
        if r.ndim != 1 or e.shape != r.shape or f.shape != r.shape:
            raise ValueError(
                f"TableSection {self.keyword!r}: r, energy and force must be "
                "1D arrays of equal length"
            )
        if r.size < 2:
            raise ValueError(
                f"TableSection {self.keyword!r}: need at least 2 grid points"
            )
        if not bool(np.all(np.diff(r) > 0.0)):
            raise ValueError(
                f"TableSection {self.keyword!r}: r grid must be strictly "
                "increasing"
            )
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "energy", e)
        object.__setattr__(self, "force", f)

    @property
    def r_min(self) -> float:
        return float(self.r[0])

    @property
    def cutoff(self) -> float:
        return float(self.r[-1])


def _parse_header_line(
    tokens: list[str], path: pathlib.Path, keyword: str
) -> tuple[int, str, float | None, float | None, tuple[float, float] | None]:
    n_points: int | None = None
    grid_type = "R"
    rlo: float | None = None
    rhi: float | None = None
    fprime: tuple[float, float] | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i].upper()
        if tok == "N":
            if i + 1 >= len(tokens):
                raise ValueError(f"{path} ({keyword}): missing value after N")
            n_points = int(tokens[i + 1])
            i += 2
        elif tok in ("R", "RSQ"):
            if i + 2 >= len(tokens):
                raise ValueError(
                    f"{path} ({keyword}): missing bounds after {tok}"
                )
            grid_type = tok
            rlo = float(tokens[i + 1])
            rhi = float(tokens[i + 2])
            i += 3
        elif tok == "FPRIME":
            if i + 2 >= len(tokens):
                raise ValueError(
                    f"{path} ({keyword}): missing derivatives after FPRIME"
                )
            fprime = (float(tokens[i + 1]), float(tokens[i + 2]))
            i += 3
        elif tok == "BITMAP":
            if i + 1 >= len(tokens):
                raise ValueError(
                    f"{path} ({keyword}): missing value after BITMAP"
                )
            grid_type = "BITMAP"
            i += 2
        elif tok == "EQ":
            if i + 1 >= len(tokens):
                raise ValueError(f"{path} ({keyword}): missing value after EQ")
            i += 2
        else:
            raise ValueError(
                f"{path} ({keyword}): unrecognised table header token "
                f"{tokens[i]!r}"
            )
    if n_points is None or n_points < 2:
        raise ValueError(
            f"{path} ({keyword}): table header must specify N >= 2"
        )
    return n_points, grid_type, rlo, rhi, fprime


@overload
def read_table(
    path: str | pathlib.Path, *, keyword: None = None
) -> dict[str, TableSection]: ...


@overload
def read_table(
    path: str | pathlib.Path, *, keyword: str
) -> TableSection: ...


def read_table(
    path: str | pathlib.Path, *, keyword: str | None = None
) -> dict[str, TableSection] | TableSection:
    """Read a LAMMPS ``pair_style table`` file.

    Returns a ``{keyword: TableSection}`` mapping when ``keyword`` is
    omitted, or the single matching :class:`TableSection` when ``keyword``
    is provided.
    """
    p = pathlib.Path(path)
    raw_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    lines: list[str] = []
    for raw in raw_lines:
        clean = raw.split("#", 1)[0].strip()
        if clean:
            lines.append(clean)

    sections: dict[str, TableSection] = {}
    idx = 0
    total = len(lines)
    while idx < total:
        sec_key = lines[idx].split()[0]
        idx += 1
        if idx >= total:
            raise ValueError(
                f"{p}: unexpected end of file after section {sec_key!r}"
            )
        n_points, grid_type, rlo, rhi, fprime = _parse_header_line(
            lines[idx].split(), p, sec_key
        )
        idx += 1
        if idx + n_points > total:
            raise ValueError(
                f"{p} ({sec_key}): expected {n_points} data rows, "
                f"got {total - idx}"
            )
        r_arr = np.empty(n_points, dtype=np.float64)
        e_arr = np.empty(n_points, dtype=np.float64)
        f_arr = np.empty(n_points, dtype=np.float64)
        for row in range(n_points):
            parts = lines[idx + row].split()
            if len(parts) < 4:
                raise ValueError(
                    f"{p} ({sec_key}): row {row + 1} has fewer than 4 columns"
                )
            r_arr[row] = float(parts[1])
            e_arr[row] = float(parts[2])
            f_arr[row] = float(parts[3])
        idx += n_points
        sections[sec_key] = TableSection(
            keyword=sec_key,
            r=r_arr,
            energy=e_arr,
            force=f_arr,
            grid_type=grid_type,
            rlo=rlo,
            rhi=rhi,
            fprime=fprime,
        )

    if not sections:
        raise ValueError(f"{p}: no table sections found")
    if keyword is not None:
        try:
            return sections[keyword]
        except KeyError:
            raise KeyError(
                f"{p}: table keyword {keyword!r} not found; "
                f"available: {sorted(sections)}"
            ) from None
    return sections


def write_table(
    sections: TableSection | Mapping[str, TableSection],
    path: str | pathlib.Path,
    *,
    comment: str = "Generated by ArrayFF",
) -> pathlib.Path:
    """Write one or more :class:`TableSection` objects in LAMMPS format."""
    target = pathlib.Path(path)
    items = (
        [sections]
        if isinstance(sections, TableSection)
        else list(sections.values())
    )
    if not items:
        raise ValueError("write_table requires at least one TableSection")
    lines = [f"# {comment}", ""]
    for sec in items:
        lines.append(sec.keyword)
        hdr = [f"N {len(sec.r)}"]
        if sec.rlo is not None and sec.rhi is not None:
            hdr.append(
                f"{sec.grid_type} {repr(float(sec.rlo))} "
                f"{repr(float(sec.rhi))}"
            )
        if sec.fprime is not None:
            hdr.append(
                f"FPRIME {repr(float(sec.fprime[0]))} "
                f"{repr(float(sec.fprime[1]))}"
            )
        lines.append(" ".join(hdr))
        lines.append("")
        for k in range(len(sec.r)):
            lines.append(
                f"{k + 1} {repr(float(sec.r[k]))} "
                f"{repr(float(sec.energy[k]))} "
                f"{repr(float(sec.force[k]))}"
            )
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target
