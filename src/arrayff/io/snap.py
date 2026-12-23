"""Readers and writers for LAMMPS SNAP (``.snapparam``/``.snapcoeff``) files."""

from __future__ import annotations

import dataclasses as dc
import pathlib

import numpy as np

__all__ = [
    "SNAPElement",
    "SNAPParameters",
    "bispectrum_indices",
    "read_snap",
    "read_snapcoeff",
    "read_snapparam",
    "write_snap",
]


@dc.dataclass(frozen=True)
class SNAPElement:
    """One element block in a ``.snapcoeff`` file."""

    symbol: str
    radelem: float
    weight: float
    beta0: float
    beta: np.ndarray  # (n_coeff_linear,)
    alpha: np.ndarray | None = None  # (n_coeff_linear, n_coeff_linear), sym


@dc.dataclass(frozen=True)
class SNAPParameters:
    """Complete SNAP / Quadratic SNAP parameter set."""

    rcutfac: float
    twojmax: int
    elements: tuple[SNAPElement, ...]
    rfac0: float = 0.99363
    rmin0: float = 0.0
    switchflag: int = 1
    bzeroflag: int = 1
    quadraticflag: int = 0
    chemflag: int = 0
    bnormflag: int = 0
    wselfallflag: int = 0
    wself: float = 1.0
    diagonalstyle: int = 3

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(e.symbol for e in self.elements)

    @property
    def n_bispectrum_single(self) -> int:
        return len(bispectrum_indices(self.twojmax, self.diagonalstyle))

    @property
    def n_features(self) -> int:
        n_b = self.n_bispectrum_single
        if self.chemflag:
            n_el = len(self.elements)
            return n_b * (n_el**3)
        return n_b

    def max_cutoff(self) -> float:
        max_r = max(e.radelem for e in self.elements)
        return 2.0 * self.rcutfac * max_r


def bispectrum_indices(
    twojmax: int, diagonalstyle: int = 3
) -> list[tuple[int, int, int]]:
    """Return ``[(2*j1, 2*j2, 2*j), ...]`` in LAMMPS ``sna.cpp`` order."""
    out: list[tuple[int, int, int]] = []
    if diagonalstyle == 3:
        for j1 in range(twojmax + 1):
            for j2 in range(j1 + 1):
                for j in range(j1 - j2, min(twojmax, j1 + j2) + 1, 2):
                    if j >= j1:
                        out.append((j1, j2, j))
    else:
        for j1 in range(twojmax + 1):
            for j2 in range(twojmax + 1):
                for j in range(abs(j1 - j2), min(twojmax, j1 + j2) + 1, 2):
                    if (
                        diagonalstyle == 0
                        or (diagonalstyle == 1 and j == j1)
                        or (diagonalstyle == 2 and j == j1 == j2)
                    ):
                        out.append((j1, j2, j))
    return out


def _clean_lines(path: str | pathlib.Path) -> list[str]:
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


def read_snapparam(path: str | pathlib.Path) -> dict[str, float | int]:
    """Read a LAMMPS ``.snapparam`` keyword-value file."""
    opts: dict[str, float | int] = {
        "rfac0": 0.99363,
        "rmin0": 0.0,
        "switchflag": 1,
        "bzeroflag": 1,
        "quadraticflag": 0,
        "chemflag": 0,
        "bnormflag": 0,
        "wselfallflag": 0,
        "wself": 1.0,
        "diagonalstyle": 3,
    }
    int_keys = {
        "twojmax",
        "switchflag",
        "bzeroflag",
        "quadraticflag",
        "chemflag",
        "bnormflag",
        "wselfallflag",
        "diagonalstyle",
    }
    for line in _clean_lines(path):
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0].lower()
        val = float(parts[1])
        opts[key] = int(round(val)) if key in int_keys else val
    if "rcutfac" not in opts or "twojmax" not in opts:
        raise ValueError(f"{path}: snapparam must define rcutfac and twojmax")
    return opts


def _parse_snapcoeff_lines(
    lines: list[str],
    path: str | pathlib.Path,
    *,
    n_linear: int,
    quadratic: bool = False,
) -> tuple[SNAPElement, ...]:
    if not lines:
        raise ValueError(f"{path}: empty snapcoeff file")
    header = lines[0].split()
    nelem = int(header[0])
    ncoeff = int(header[1])
    expected = (
        1 + n_linear + (n_linear * (n_linear + 1) // 2 if quadratic else 0)
    )
    if ncoeff != expected:
        raise ValueError(
            f"{path}: expected {expected} coefficients per element "
            f"(n_linear={n_linear}, quadratic={quadratic}), got {ncoeff}"
        )
    cursor = 1
    elements: list[SNAPElement] = []
    for _ in range(nelem):
        el_parts = lines[cursor].split()
        cursor += 1
        sym = el_parts[0]
        radelem = float(el_parts[1])
        weight = float(el_parts[2])
        vals = np.array(
            [float(lines[cursor + k].split()[0]) for k in range(ncoeff)],
            dtype=float,
        )
        cursor += ncoeff
        beta0 = float(vals[0])
        beta = vals[1 : 1 + n_linear].copy()
        alpha = None
        if quadratic:
            q_vals = vals[1 + n_linear :]
            mat = np.zeros((n_linear, n_linear), dtype=float)
            pos = 0
            for i in range(n_linear):
                for j in range(i, n_linear):
                    mat[i, j] = q_vals[pos]
                    mat[j, i] = q_vals[pos]
                    pos += 1
            alpha = mat
        elements.append(
            SNAPElement(
                symbol=sym,
                radelem=radelem,
                weight=weight,
                beta0=beta0,
                beta=beta,
                alpha=alpha,
            )
        )
    return tuple(elements)


def read_snapcoeff(
    path: str | pathlib.Path,
    *,
    n_linear: int,
    quadratic: bool = False,
) -> tuple[SNAPElement, ...]:
    """Read a LAMMPS ``.snapcoeff`` file."""
    return _parse_snapcoeff_lines(
        _clean_lines(path), path, n_linear=n_linear, quadratic=quadratic
    )


def read_snap(
    coeff_path: str | pathlib.Path, param_path: str | pathlib.Path
) -> SNAPParameters:
    """Read paired ``.snapcoeff`` and ``.snapparam`` files."""
    opts = read_snapparam(param_path)
    twojmax = int(opts["twojmax"])
    diag = int(opts["diagonalstyle"])
    chem = int(opts["chemflag"])
    quad = bool(int(opts["quadraticflag"]))
    lines = _clean_lines(coeff_path)
    if not lines:
        raise ValueError(f"{coeff_path}: empty snapcoeff file")
    nelem = int(lines[0].split()[0])
    n_b = len(bispectrum_indices(twojmax, diag))
    n_linear = n_b * (nelem**3) if chem else n_b
    elements = _parse_snapcoeff_lines(
        lines, coeff_path, n_linear=n_linear, quadratic=quad
    )
    return SNAPParameters(
        rcutfac=float(opts["rcutfac"]),
        twojmax=twojmax,
        elements=elements,
        rfac0=float(opts["rfac0"]),
        rmin0=float(opts["rmin0"]),
        switchflag=int(opts["switchflag"]),
        bzeroflag=int(opts["bzeroflag"]),
        quadraticflag=int(opts["quadraticflag"]),
        chemflag=chem,
        bnormflag=int(opts["bnormflag"]),
        wselfallflag=int(opts["wselfallflag"]),
        wself=float(opts["wself"]),
        diagonalstyle=diag,
    )


def write_snap(
    params: SNAPParameters,
    coeff_path: str | pathlib.Path,
    param_path: str | pathlib.Path | None = None,
    *,
    comment: str = "Generated by ArrayFF",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write ``.snapcoeff`` and ``.snapparam`` files."""
    c_path = pathlib.Path(coeff_path)
    if param_path is None:
        if c_path.suffix == ".snapcoeff":
            p_path = c_path.with_suffix(".snapparam")
        else:
            p_path = c_path.with_name(f"{c_path.stem}.snapparam")
    else:
        p_path = pathlib.Path(param_path)

    n_lin = params.n_features
    quad = bool(params.quadraticflag)
    ncoeff = 1 + n_lin + (n_lin * (n_lin + 1) // 2 if quad else 0)
    clines = [f"# {comment}", "", f"{len(params.elements)} {ncoeff}"]
    for el in params.elements:
        clines.append(
            f"{el.symbol} {repr(float(el.radelem))} {repr(float(el.weight))}"
        )
        clines.append(repr(float(el.beta0)))
        for v in el.beta:
            clines.append(repr(float(v)))
        if quad:
            assert el.alpha is not None
            for i in range(n_lin):
                for j in range(i, n_lin):
                    clines.append(repr(float(el.alpha[i, j])))
    c_path.write_text("\n".join(clines) + "\n", encoding="utf-8")

    plines = [
        f"# {comment}",
        f"rcutfac {repr(float(params.rcutfac))}",
        f"twojmax {params.twojmax}",
        f"rfac0 {repr(float(params.rfac0))}",
        f"rmin0 {repr(float(params.rmin0))}",
        f"switchflag {params.switchflag}",
        f"bzeroflag {params.bzeroflag}",
        f"quadraticflag {params.quadraticflag}",
        f"chemflag {params.chemflag}",
        f"bnormflag {params.bnormflag}",
        f"wselfallflag {params.wselfallflag}",
        f"wself {repr(float(params.wself))}",
        f"diagonalstyle {params.diagonalstyle}",
    ]
    p_path.write_text("\n".join(plines) + "\n", encoding="utf-8")
    return c_path, p_path
