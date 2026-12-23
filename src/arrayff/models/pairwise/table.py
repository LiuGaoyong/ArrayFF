"""Tabulated pairwise potentials matching LAMMPS ``pair_style table``.

Interpolates ``(r, E, F)`` tables on their native (possibly non-uniform)
radial grids with clamped cubic splines (using ``-F[0]`` and ``-F[-1]`` as
boundary slopes of ``E(r)``).  By default ``conservative=True`` evaluates
forces from ``-dE/dr`` so analytic, autodiff and finite-difference forces
match exactly; ``conservative=False`` evaluates analytic forces from a
separate cubic spline of the tabulated ``F`` column, matching LAMMPS
``pair_style table spline`` even when a table's ``F`` column is slightly
inconsistent with ``-dE/dr``.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from ase.data import atomic_numbers
from scipy.interpolate import CubicSpline

from arrayff.core.dispatch import active_indices, do, segment_sum, to_backend
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.table import TableSection, read_table
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["TabulatedPair"]

TableSpec = (
    TableSection
    | str
    | pathlib.Path
    | tuple[str | pathlib.Path, str]
)


def _norm_z(el: int | str) -> int:
    if isinstance(el, str) and not el.isdigit():
        return int(atomic_numbers[el])
    return int(el)


def _load_section(spec: TableSpec, subdir: str) -> TableSection:
    if isinstance(spec, TableSection):
        return spec
    if isinstance(spec, tuple):
        raw_path, keyword = spec
        path = resolve_potential(raw_path, subdir)
        return read_table(path, keyword=keyword)
    path = resolve_potential(spec, subdir)
    sections = read_table(path)
    if len(sections) != 1:
        raise ValueError(
            f"{path} contains multiple sections {sorted(sections)}; "
            "pass (path, keyword) to select one"
        )
    return next(iter(sections.values()))


def _build_spline_table(
    sec: TableSection, *, conservative: bool
) -> dict[str, Any]:
    r = np.asarray(sec.r, dtype=np.float64)
    e = np.asarray(sec.energy, dtype=np.float64)
    f = np.asarray(sec.force, dtype=np.float64)
    cs_e = CubicSpline(r, e, bc_type=((1, -float(f[0])), (1, -float(f[-1]))))
    # cs_e.c has shape (4, n_intervals): c0*dx^3 + c1*dx^2 + c2*dx + c3
    c0, c1, c2, c3 = (
        np.ascontiguousarray(cs_e.c[i], dtype=np.float64) for i in range(4)
    )
    if conservative:
        f_coeffs = None
    else:
        if sec.fprime is not None:
            fplo, fphi = float(sec.fprime[0]), float(sec.fprime[1])
        else:
            fplo = float((f[1] - f[0]) / (r[1] - r[0]))
            fphi = float((f[-1] - f[-2]) / (r[-1] - r[-2]))
        cs_f = CubicSpline(r, f, bc_type=((1, fplo), (1, fphi)))
        f_coeffs = tuple(
            np.ascontiguousarray(cs_f.c[i], dtype=np.float64) for i in range(4)
        )
    return {
        "knots": np.ascontiguousarray(r, dtype=np.float64),
        "c0": c0,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "f_coeffs": f_coeffs,
        "r_min": float(r[0]),
        "r_max": float(r[-1]),
        "n_intervals": int(len(r) - 1),
    }


def _eval_cubic(
    dx: Any,
    idx: Any,
    c0: Any,
    c1: Any,
    c2: Any,
    c3: Any,
    f_coeffs: tuple[Any, Any, Any, Any] | None,
    with_derivative: bool,
) -> tuple[Any, Any]:
    a0 = c0[idx]
    a1 = c1[idx]
    a2 = c2[idx]
    a3 = c3[idx]
    val = ((a0 * dx + a1) * dx + a2) * dx + a3
    if not with_derivative:
        return val, None
    if f_coeffs is None:
        deriv = (3.0 * a0 * dx + 2.0 * a1) * dx + a2
    else:
        b0 = f_coeffs[0][idx]
        b1 = f_coeffs[1][idx]
        b2 = f_coeffs[2][idx]
        b3 = f_coeffs[3][idx]
        # LAMMPS F = -dE/dr
        deriv = -(((b0 * dx + b1) * dx + b2) * dx + b3)
    return val, deriv


def _table_terms(
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    *,
    with_derivative: bool,
) -> tuple[Any, Any, Any]:
    """Compute per-atom energies and optional ``(dE/dr) / r`` per edge."""
    view = pair_view(system, nbrs.pairs)
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    pair_idx = params["pair_table"][si, sj]
    r = view.r
    tables = params["tables"]
    n_atoms = int(system.positions.shape[0])
    n_edges = int(r.shape[0])

    if not tables or n_edges == 0:
        zeros_n = do("zeros", (n_atoms,), like=system.positions)
        coeff = (
            do("zeros", (n_edges,), like=r) if with_derivative else None
        )
        return zeros_n, view, coeff

    e_edge = r * 0.0
    coeff_edge = r * 0.0 if with_derivative else None

    for k, tbl in enumerate(tables):
        r_max = tbl["r_max"]
        r_min = tbl["r_min"]
        n_int = tbl["n_intervals"]
        knots = tbl["knots"]
        mask_k = view.valid(
            do(
                "logical_and",
                pair_idx == k,
                do("logical_and", r > 0.0, r < r_max),
            )
        )
        act = active_indices(mask_k) if not view.padded else None
        if act is not None:
            if int(act.shape[0]) == 0:
                continue
            r_a = r[act]
            idx = do("searchsorted", knots, r_a, side="right") - 1
            idx = do("clip", idx, 0, n_int - 1)
            dx = r_a - knots[idx]
            val_a, deriv_a = _eval_cubic(
                dx,
                idx,
                tbl["c0"],
                tbl["c1"],
                tbl["c2"],
                tbl["c3"],
                tbl["f_coeffs"],
                with_derivative,
            )
            e_edge = e_edge + segment_sum(val_a, act, n_edges)
            if with_derivative and coeff_edge is not None:
                coeff_edge = coeff_edge + segment_sum(
                    deriv_a / r_a, act, n_edges
                )
        else:
            r_c = do("where", mask_k, r, r_min)
            idx = do("searchsorted", knots, r_c, side="right") - 1
            idx = do("clip", idx, 0, n_int - 1)
            dx = r_c - knots[idx]
            val_k, deriv_k = _eval_cubic(
                dx,
                idx,
                tbl["c0"],
                tbl["c1"],
                tbl["c2"],
                tbl["c3"],
                tbl["f_coeffs"],
                with_derivative,
            )
            e_edge = e_edge + do("where", mask_k, val_k, 0.0)
            if with_derivative and coeff_edge is not None:
                coeff_edge = coeff_edge + do(
                    "where", mask_k, deriv_k / r_c, 0.0
                )

    energies = 0.5 * view.to_atoms(e_edge)
    return energies, view, coeff_edge


class TabulatedPair(Potential[dict[str, Any]]):
    """Tabulated pairwise potential matching LAMMPS ``pair_style table``.

    Parameters
    ----------
    tables:
        Mapping ``{(el_i, el_j): spec}`` for unordered element pairs (atomic
        numbers or symbols).  Each ``spec`` is a :class:`TableSection`, a
        ``(path, keyword)`` tuple, or a path to a single-section table file.
        Element pairs not present in ``tables`` contribute zero energy and
        forces.
    conservative:
        When ``True`` (default), analytic forces are evaluated as ``-dE/dr``
        of the energy spline so analytic, autodiff and finite-difference
        forces agree.  When ``False``, analytic forces are evaluated from a
        separate cubic spline of the tabulated ``F`` column to match LAMMPS
        ``pair_style table spline``.
    cutoff:
        Optional global cutoff override (defaults to the maximum table
        cutoff).
    """

    name = "table"
    data_subdir: ClassVar[str] = "snap"
    default_layout = "edges"
    pads_pairs = True
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=True,
    )

    def __init__(
        self,
        tables: Mapping[tuple[int | str, int | str], TableSpec],
        *,
        conservative: bool = True,
        cutoff: float | None = None,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if not tables:
            raise ValueError("TabulatedPair requires at least one pair table")
        self.conservative = bool(conservative)
        self._sections: dict[tuple[int, int], TableSection] = {}
        self._unique_tables: list[dict[str, Any]] = []
        self._pair_to_index: dict[tuple[int, int], int] = {}
        seen_id: dict[int, int] = {}
        max_cut = 0.0
        for (a, b), spec in tables.items():
            za, zb = _norm_z(a), _norm_z(b)
            key = (min(za, zb), max(za, zb))
            sec = _load_section(spec, self.data_subdir)
            self._sections[key] = sec
            sec_id = id(sec)
            t_idx = seen_id.get(sec_id)
            if t_idx is None:
                t_idx = len(self._unique_tables)
                seen_id[sec_id] = t_idx
                tbl = _build_spline_table(sec, conservative=self.conservative)
                if cutoff is not None:
                    tbl["r_max"] = min(float(tbl["r_max"]), float(cutoff))
                self._unique_tables.append(tbl)
            self._pair_to_index[key] = t_idx
            max_cut = max(max_cut, float(self._unique_tables[t_idx]["r_max"]))

        eff_cut = float(cutoff) if cutoff is not None else max_cut
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        super().__init__(
            eff_cut,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout="edges",
            element_map=element_map,
        )

    @property
    def sections(self) -> dict[tuple[int, int], TableSection]:
        """Unordered ``(Z_a, Z_b) -> TableSection`` mapping."""
        return dict(self._sections)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(np.asarray(elements, dtype=np.int64))
        n = len(mapped)
        pair_table = np.full((n, n), -1, dtype=np.int64)
        used_orig: list[int] = []
        remap: dict[int, int] = {}
        for i in range(n):
            zi = int(mapped[i])
            for j in range(n):
                zj = int(mapped[j])
                orig = self._pair_to_index.get((min(zi, zj), max(zi, zj)))
                if orig is not None:
                    local = remap.get(orig)
                    if local is None:
                        local = len(used_orig)
                        remap[orig] = local
                        used_orig.append(orig)
                    pair_table[i, j] = local

        tables_b: list[dict[str, Any]] = []
        for orig in used_orig:
            tbl = self._unique_tables[orig]
            f_coeffs = tbl["f_coeffs"]
            tables_b.append(
                {
                    "knots": self._to_backend(tbl["knots"]),
                    "c0": self._to_backend(tbl["c0"]),
                    "c1": self._to_backend(tbl["c1"]),
                    "c2": self._to_backend(tbl["c2"]),
                    "c3": self._to_backend(tbl["c3"]),
                    "f_coeffs": (
                        None
                        if f_coeffs is None
                        else tuple(self._to_backend(c) for c in f_coeffs)
                    ),
                    "r_min": tbl["r_min"],
                    "r_max": tbl["r_max"],
                    "n_intervals": tbl["n_intervals"],
                }
            )
        out = {
            "pair_table": to_backend(
                pair_table, self.backend, device=self.device
            ),
            "tables": tables_b,
        }
        self._param_cache[key] = out
        return out

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _ = _table_terms(
            system, nbrs, params, with_derivative=False
        )
        return energies

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        with_deriv = "forces" in want or "stress" in want
        energies, view, coeff = _table_terms(
            system, nbrs, params, with_derivative=with_deriv
        )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            out["forces"] = view.forces(coeff)
        if "stress" in want:
            virial = view.virial(coeff, system)
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
