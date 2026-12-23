"""Loader for LAMMPS ``pair_style hybrid/overlay`` potential scripts.

Supports LAMMPS potential definition scripts (such as the bundled ``.snap``
hybrid scripts) that define ``variable`` substitutions together with
``pair_style snap`` or ``pair_style hybrid/overlay`` combining ``zbl``,
``snap`` and ``table`` sub-styles, assembling them into a
:class:`~arrayff.models.composite.CompositePotential`.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ase.data import atomic_numbers, chemical_symbols

from arrayff.data import resolve_potential
from arrayff.models.base import PotentialBase
from arrayff.models.composite import CompositePotential
from arrayff.models.pairwise.table import TabulatedPair
from arrayff.models.pairwise.zbl import ZBL
from arrayff.models.snap.snap import SNAP

__all__ = ["load_lammps_hybrid"]

_VAR_BRACE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_VAR_SHORT = re.compile(r"\$([A-Za-z])")


def _logical_lines(text: str) -> list[str]:
    """Strip ``#`` comments and join ``&``-continued LAMMPS script lines."""
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        clean = raw.split("#", 1)[0].strip()
        if not clean:
            continue
        if clean.endswith("&"):
            buf = (buf + " " + clean[:-1]).strip()
            continue
        if buf:
            clean = (buf + " " + clean).strip()
            buf = ""
        out.append(clean)
    if buf:
        out.append(buf)
    return out


def _expand_vars(line: str, variables: dict[str, str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise ValueError(
                f"Undefined LAMMPS variable {name!r} in line: {line!r}"
            )
        return variables[name]

    expanded = _VAR_BRACE.sub(_sub, line)
    return _VAR_SHORT.sub(_sub, expanded)


def _resolve_relative(
    token: str, base_dir: pathlib.Path, subdir: str
) -> pathlib.Path:
    local = base_dir / token
    if local.is_file():
        return local
    return resolve_potential(token, subdir)


def _norm_element_symbol(el: int | str) -> str:
    if isinstance(el, int):
        return str(chemical_symbols[el])
    if el.isdigit():
        return str(chemical_symbols[int(el)])
    if el not in atomic_numbers:
        raise ValueError(f"Unknown chemical element {el!r}")
    return el


def _infer_elements(
    *,
    explicit: Sequence[int | str] | None,
    snap_entries: list[tuple[pathlib.Path, pathlib.Path, list[str]]],
    zbl_entries: list[tuple[int, int, float, float]],
    table_entries: list[tuple[int, int, pathlib.Path, str]],
) -> dict[int, str]:
    """Infer ``{1-based LAMMPS atom type: chemical symbol}``."""
    type_sym: dict[int, str] = {}
    if explicit is not None:
        for idx, el in enumerate(explicit, start=1):
            type_sym[idx] = _norm_element_symbol(el)
        return type_sym

    referenced: set[int] = set()
    for _, _, elem_toks in snap_entries:
        for idx, tok in enumerate(elem_toks, start=1):
            referenced.add(idx)
            if tok.upper() != "NULL" and tok in atomic_numbers:
                type_sym.setdefault(idx, tok)
    for ti, tj, zi, zj in zbl_entries:
        referenced.update((ti, tj))
        if ti not in type_sym and abs(zi - round(zi)) < 1e-6:
            z_int = int(round(zi))
            if 1 <= z_int < len(chemical_symbols):
                type_sym[ti] = str(chemical_symbols[z_int])
        if tj not in type_sym and abs(zj - round(zj)) < 1e-6:
            z_int = int(round(zj))
            if 1 <= z_int < len(chemical_symbols):
                type_sym[tj] = str(chemical_symbols[z_int])
    for ti, tj, _, kw in table_entries:
        referenced.update((ti, tj))
        if ti == tj and ti not in type_sym and len(kw) % 2 == 0:
            half = kw[: len(kw) // 2]
            if half + half == kw and half in atomic_numbers:
                type_sym[ti] = half

    # Second pass: cross-pair table keywords such as "WHe" once "W" is known.
    changed = True
    while changed:
        changed = False
        for ti, tj, _, kw in table_entries:
            if ti in type_sym and tj not in type_sym:
                known = type_sym[ti]
                if kw.startswith(known) and kw[len(known) :] in atomic_numbers:
                    type_sym[tj] = kw[len(known) :]
                    changed = True
                elif kw.endswith(known) and kw[: -len(known)] in atomic_numbers:
                    type_sym[tj] = kw[: -len(known)]
                    changed = True
            elif tj in type_sym and ti not in type_sym:
                known = type_sym[tj]
                if kw.endswith(known) and kw[: -len(known)] in atomic_numbers:
                    type_sym[ti] = kw[: -len(known)]
                    changed = True
                elif (
                    kw.startswith(known) and kw[len(known) :] in atomic_numbers
                ):
                    type_sym[ti] = kw[len(known) :]
                    changed = True

    unresolved = sorted(t for t in referenced if t not in type_sym)
    if unresolved:
        raise ValueError(
            f"Cannot infer chemical elements for LAMMPS atom types "
            f"{unresolved}; pass elements=[...] explicitly"
        )
    return type_sym


def load_lammps_hybrid(
    potential: str | pathlib.Path,
    *,
    elements: Sequence[int | str] | None = None,
    conservative_table: bool = True,
    backend: str = "auto",
    dtype: Any = None,
    device: Any = None,
    max_neighbors: int | None = None,
    builder: str = "auto",
    skin: float = 0.5,
    jit: bool | None = None,
    method: str = "auto",
    element_map: Mapping[int | str, int | str] | None = None,
) -> CompositePotential | PotentialBase:
    """Parse a LAMMPS ``pair_style hybrid/overlay`` script into a potential.

    Supports ``pair_style snap`` and ``pair_style hybrid/overlay`` combining
    ``zbl``, ``snap`` and ``table`` sub-styles, including all bundled
    ``.snap`` hybrid scripts (e.g. ``"W_2940_2017_2_He_JW2013.snap"``,
    ``"Ta06A.snap"``, ``"InP_JCPA2020.snap"``, ``"WBe_Wood_PRB2019.snap"``).

    Parameters
    ----------
    potential:
        Path or bundled name of the LAMMPS potential script.
    elements:
        Optional sequence of chemical symbols or atomic numbers corresponding
        to LAMMPS 1-based atom types ``1, 2, ...``.  Inferred automatically
        from ``snap``/``zbl``/``table`` entries when omitted.
    conservative_table:
        Passed as ``conservative`` to any :class:`TabulatedPair` component
        (default ``True`` for exact ``-dE/dr``; set ``False`` to match
        LAMMPS's separate ``F``-column spline).
    """
    script_path = resolve_potential(potential, "snap")
    base_dir = script_path.parent
    lines = _logical_lines(
        script_path.read_text(encoding="utf-8", errors="replace")
    )

    variables: dict[str, str] = {}
    zbl_style: tuple[float, float] | None = None
    has_snap_style = False
    table_style_count = 0
    is_hybrid = False

    snap_entries: list[tuple[pathlib.Path, pathlib.Path, list[str]]] = []
    zbl_entries: list[tuple[int, int, float, float]] = []
    table_entries: list[tuple[int, int, pathlib.Path, str]] = []

    for raw_line in lines:
        tokens = raw_line.split()
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "variable":
            if len(tokens) < 4:
                raise ValueError(f"{script_path}: invalid variable: {raw_line}")
            name, style = tokens[1], tokens[2]
            if style in ("equal", "index", "string"):
                variables[name] = _expand_vars(tokens[3], variables)
            continue

        line = _expand_vars(raw_line, variables)
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "pair_style":
            if len(tokens) < 2:
                raise ValueError(f"{script_path}: empty pair_style")
            style = tokens[1]
            if style == "snap":
                has_snap_style = True
            elif style == "hybrid/overlay":
                is_hybrid = True
                i = 2
                while i < len(tokens):
                    sub = tokens[i]
                    if sub == "zbl":
                        if i + 2 >= len(tokens):
                            raise ValueError(
                                f"{script_path}: zbl requires inner and outer"
                            )
                        zbl_style = (float(tokens[i + 1]), float(tokens[i + 2]))
                        i += 3
                    elif sub == "snap":
                        has_snap_style = True
                        i += 1
                    elif sub == "table":
                        if i + 2 >= len(tokens):
                            raise ValueError(
                                f"{script_path}: table requires style and N"
                            )
                        table_style_count += 1
                        i += 3
                    else:
                        raise NotImplementedError(
                            f"{script_path}: unsupported hybrid/overlay "
                            f"sub-style {sub!r}"
                        )
            else:
                raise NotImplementedError(
                    f"{script_path}: unsupported pair_style {style!r}"
                )

        elif cmd == "pair_coeff":
            if len(tokens) < 4:
                raise ValueError(f"{script_path}: invalid pair_coeff: {line}")
            ti_s, tj_s = tokens[1], tokens[2]
            if is_hybrid:
                sub = tokens[3]
                rest = tokens[4:]
            elif has_snap_style:
                sub = "snap"
                rest = tokens[3:]
            else:
                raise ValueError(
                    f"{script_path}: pair_coeff before pair_style"
                )
            if sub == "snap":
                if len(rest) < 3:
                    raise ValueError(
                        f"{script_path}: snap pair_coeff requires coeff, "
                        f"param and element symbols: {line}"
                    )
                c_path = _resolve_relative(rest[0], base_dir, "snap")
                p_path = _resolve_relative(rest[1], base_dir, "snap")
                snap_entries.append((c_path, p_path, rest[2:]))
            elif sub == "zbl":
                if len(rest) < 2:
                    raise ValueError(
                        f"{script_path}: zbl pair_coeff requires Zi Zj: {line}"
                    )
                zbl_entries.append(
                    (int(ti_s), int(tj_s), float(rest[0]), float(rest[1]))
                )
            elif sub == "table":
                if table_style_count > 1 and rest and rest[0].isdigit():
                    rest = rest[1:]
                if len(rest) < 2:
                    raise ValueError(
                        f"{script_path}: table pair_coeff requires file and "
                        f"keyword: {line}"
                    )
                t_path = _resolve_relative(rest[0], base_dir, "snap")
                table_entries.append((int(ti_s), int(tj_s), t_path, rest[1]))
            else:
                raise NotImplementedError(
                    f"{script_path}: unsupported pair_coeff sub-style {sub!r}"
                )

    type_sym = _infer_elements(
        explicit=elements,
        snap_entries=snap_entries,
        zbl_entries=zbl_entries,
        table_entries=table_entries,
    )

    shared: dict[str, Any] = {
        "backend": backend,
        "dtype": dtype,
        "device": device,
        "max_neighbors": max_neighbors,
        "builder": builder,
        "skin": skin,
        "jit": jit,
        "method": method,
        "element_map": element_map,
    }
    components: list[PotentialBase] = []

    if zbl_entries:
        if zbl_style is None:
            raise ValueError(
                f"{script_path}: zbl pair_coeff without zbl pair_style"
            )
        inner, outer = zbl_style
        z_eff: dict[int, float] = {}
        zbl_pairs: list[tuple[int, int]] = []
        for ti, tj, zi, zj in zbl_entries:
            el_i = int(atomic_numbers[type_sym[ti]])
            el_j = int(atomic_numbers[type_sym[tj]])
            z_eff[el_i] = zi
            z_eff[el_j] = zj
            zbl_pairs.append((el_i, el_j))
        components.append(
            ZBL(
                inner=inner,
                cutoff=outer,
                z=z_eff,
                pairs=zbl_pairs,
                **shared,
            )
        )

    for c_path, p_path, elem_toks in snap_entries:
        has_null = any(t.upper() == "NULL" for t in elem_toks)
        snap_map: dict[int | str, int | str] | None = (
            dict(element_map) if element_map is not None else None
        )
        for idx, tok in enumerate(elem_toks, start=1):
            if tok.upper() == "NULL":
                continue
            sym = type_sym[idx]
            if sym != tok:
                snap_map = {} if snap_map is None else snap_map
                snap_map.setdefault(tok, sym)
        snap_kw = dict(shared, element_map=snap_map)
        components.append(
            SNAP(
                c_path,
                p_path,
                ignore_missing=has_null,
                **snap_kw,
            )
        )

    if table_entries:
        table_map: dict[tuple[int | str, int | str], tuple[pathlib.Path, str]]
        table_map = {}
        for ti, tj, t_path, kw in table_entries:
            table_map[(type_sym[ti], type_sym[tj])] = (t_path, kw)
        components.append(
            TabulatedPair(
                table_map,
                conservative=conservative_table,
                **shared,
            )
        )

    if not components:
        raise ValueError(
            f"{script_path}: no supported pair_coeff definitions found"
        )
    if len(components) == 1:
        return components[0]
    return CompositePotential(components)
