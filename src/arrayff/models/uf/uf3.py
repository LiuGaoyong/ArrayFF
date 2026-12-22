"""UF3: two- and three-body cubic B-spline potentials (Xie et al., 2023).

``UF3`` evaluates the two- and three-body terms of a UF3 parameter set;
``UF2`` keeps only the two-body term (``pair_style uf3 2`` in LAMMPS).
Both provide analytic forces, stress and per-atom energies (the three-body
energy of a triplet belongs to its centre atom), and automatic
differentiation on every backend.
"""

from __future__ import annotations

import dataclasses as dc
import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from arrayff.core.bspline import spline_table
from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.uf3 import UF3Parameters, read_uf3
from arrayff.models.base import Capabilities, Potential
from arrayff.models.uf._terms import (
    pack_triple_cells,
    three_body,
    three_body_forces,
    three_body_virial,
    two_body,
)
from arrayff.neighbors._manybody import build_triplets
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["UF2", "UF3"]


def _pad_coefficients(
    blocks: list[np.ndarray], shape: tuple[int, ...]
) -> np.ndarray:
    out = np.zeros((len(blocks),) + shape)
    for row, block in enumerate(blocks):
        out[(row,) + tuple(slice(0, n) for n in block.shape)] = block
    return out


class UF3(Potential[dict[str, Any]]):
    """UF3 potential from a LAMMPS ``.uf3`` file, JSON or parameters.

    Parameters
    ----------
    potential:
        Path of a ``.uf3`` / ``.json`` file or :class:`UF3Parameters`.
    max_triplets:
        Pad the triplet list to this length (static shapes for JAX).
    """

    name = "uf3"
    data_subdir: ClassVar[str] = "uf3"
    bodies: ClassVar[int] = 3
    default_layout = "edges"
    pads_pairs = True
    capabilities = Capabilities(
        analytic_forces=True, analytic_stress=True, per_atom_energy=True
    )

    def __init__(
        self,
        potential: str | pathlib.Path | UF3Parameters,
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        max_triplets: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if isinstance(potential, UF3Parameters):
            parameters = potential.copy()
        else:
            parameters = read_uf3(
                resolve_potential(potential, self.data_subdir)
            )
        self._potential_params = parameters
        self.max_triplets = max_triplets
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self._build_tables()
        super().__init__(
            self.cutoff_total,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout=layout,
            element_map=element_map,
        )

    @property
    def potential_params(self) -> UF3Parameters:
        return self._potential_params

    @property
    def parameters(self) -> UF3Parameters:
        return self._potential_params

    # -- tables ------------------------------------------------------------
    @property
    def uses_threebody(self) -> bool:
        return self.bodies >= 3 and bool(self._potential_params.threebody)

    def _build_tables(self) -> None:
        """Global (element independent) spline and coefficient tables.

        The last row of every table is an all-zero interaction used for
        element combinations the parameter set does not cover.
        """
        p = self._potential_params
        self.pair_keys = list(p.twobody)
        knots = [p.twobody[k][0] for k in self.pair_keys]
        coeffs = [p.twobody[k][1] for k in self.pair_keys]
        knots.append(knots[0])
        coeffs.append(np.zeros_like(coeffs[0]))
        self.pair_table = spline_table(knots)
        width = int(self.pair_table.n_basis.max())
        self.pair_coeff = _pad_coefficients(coeffs, (width,))
        self.cutoff2 = float(np.max(self.pair_table.stop))

        self.triple_keys = list(p.threebody) if self.uses_threebody else []
        self.cutoff3 = 0.0
        self.triple_tables = None
        self.triple_coeff = None
        self._shared_radial_knots = False
        if self.triple_keys:
            axes = [[], [], []]
            blocks = []
            for key in self.triple_keys:
                knots3, block = p.threebody[key]
                for axis in range(3):
                    axes[axis].append(knots3[axis])
                blocks.append(block)
            for axis in range(3):
                axes[axis].append(axes[axis][0])
            blocks.append(np.zeros_like(blocks[0]))
            self.triple_tables = tuple(spline_table(a) for a in axes)
            t_ij, t_ik = self.triple_tables[0], self.triple_tables[1]
            self._shared_radial_knots = bool(
                np.all(t_ij.knots == t_ij.knots[0])
                and np.array_equal(t_ij.knots, t_ik.knots)
                and np.all(t_ij.start == t_ij.start[0])
                and np.all(t_ij.spacing == t_ij.spacing[0])
                and np.all(t_ij.stop == t_ij.stop[0])
                and np.all(t_ij.n_intervals == t_ij.n_intervals[0])
            )
            sizes = [int(t.n_basis.max()) for t in self.triple_tables]
            # The ij and ik axes share one padded size so that rows with two
            # neighbours of the same element can be symmetrised.
            sizes[0] = sizes[1] = max(sizes[0], sizes[1])
            self.triple_coeff = _pad_coefficients(blocks, tuple(sizes))
            self.triple_symmetric = np.array(
                [key[1] == key[2] for key in self.triple_keys] + [False]
            )
            self.cutoff3 = float(
                max(
                    np.max(self.triple_tables[0].stop),
                    np.max(self.triple_tables[1].stop),
                )
            )
        self.cutoff_total = max(self.cutoff2, self.cutoff3)

    def _rows(self, elements: np.ndarray) -> dict[str, np.ndarray]:
        symbols = self._map_symbols(elements)
        known = self._potential_params.elements
        missing = [s for s in symbols if s not in known]
        if missing:
            raise KeyError(
                f"UF3 potential has no parameters for {missing}; elements: "
                f"{list(known)}"
            )
        size = len(symbols)
        zero2 = len(self.pair_keys)
        pair_row = np.full((size, size), zero2, dtype=np.int64)
        for a, sa in enumerate(symbols):
            for b, sb in enumerate(symbols):
                for key in ((sa, sb), (sb, sa)):
                    if key in self.pair_keys:
                        pair_row[a, b] = self.pair_keys.index(key)
                        break
        zero3 = len(self.triple_keys)
        triple_row = np.full((size, size, size), zero3, dtype=np.int64)
        triple_swap = np.zeros((size, size, size), dtype=bool)
        for a, sa in enumerate(symbols):
            for b, sb in enumerate(symbols):
                for c, sc in enumerate(symbols):
                    if (sa, sb, sc) in self.triple_keys:
                        triple_row[a, b, c] = self.triple_keys.index(
                            (sa, sb, sc)
                        )
                    elif (sa, sc, sb) in self.triple_keys:
                        triple_row[a, b, c] = self.triple_keys.index(
                            (sa, sc, sb)
                        )
                        triple_swap[a, b, c] = True
        onebody = np.array(
            [float(self._potential_params.onebody.get(s, 0.0)) for s in symbols]
        )
        return {
            "pair_row": pair_row,
            "triple_row": triple_row,
            "triple_swap": triple_swap,
            "onebody": onebody,
        }

    def _coefficients(self) -> tuple[Any, Any]:
        """Backend ``(pair_coeff, triple_coeff)`` tables."""
        triple = None
        if self.triple_coeff is not None:
            triple = self._symmetrize(self._to_backend(self.triple_coeff))
        return self._to_backend(self.pair_coeff), triple

    def _symmetrize(self, coeff: Any) -> Any:
        """Make rows with two same-element neighbours symmetric in ij/ik.

        Their triplets are summed once with the neighbours in arbitrary
        order, so only the symmetric part is well defined (LAMMPS assumes
        it).
        """
        flags = self._to_backend(self.triple_symmetric)[:, None, None, None]
        swapped = do("transpose", coeff, (0, 2, 1, 3))
        return do("where", flags, 0.5 * (coeff + swapped), coeff)

    def _static_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached

        def table(t: Any) -> Any:
            return dc.replace(
                t,
                **{
                    f.name: self._to_backend(getattr(t, f.name))
                    for f in dc.fields(t)
                },
            )

        rows = self._rows(elements)
        params = {
            "pair_row": self._to_backend(rows["pair_row"]),
            "pair_knots": table(self.pair_table),
            "onebody": self._to_backend(rows["onebody"]),
            "cutoff2": self.cutoff2,
        }
        if self.triple_tables is not None:
            params.update(
                triple_row=self._to_backend(rows["triple_row"]),
                triple_swap=self._to_backend(rows["triple_swap"]),
                knots_ij=table(self.triple_tables[0]),
                knots_ik=table(self.triple_tables[1]),
                knots_jk=table(self.triple_tables[2]),
                cutoff3=self.cutoff3,
                cutoff3_jk=float(np.max(self.triple_tables[2].stop)),
                any_swap=bool(np.any(rows["triple_swap"])),
                filter_active=self.max_triplets is None,
                shared_radial_knots=self._shared_radial_knots,
            )
        self._param_cache[key] = params
        return params

    _cache_coefficients: bool = True

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        if self._cache_coefficients:
            key = tuple(int(z) for z in elements)
            cached = self._param_cache.get(key)
            if cached is not None and "pair_coeff" in cached:
                return cached
            params = dict(self._static_parameters(elements))
            pair_coeff, triple_coeff = self._coefficients()
            params["pair_coeff"] = pair_coeff
            if triple_coeff is not None:
                cells, strides = pack_triple_cells(triple_coeff)
                params["triple_cells"] = cells
                params["triple_strides"] = strides
            self._param_cache[key] = params
            return params
        params = dict(self._static_parameters(elements))
        pair_coeff, triple_coeff = self._coefficients()
        params["pair_coeff"] = pair_coeff
        if triple_coeff is not None:
            cells, strides = pack_triple_cells(triple_coeff)
            params["triple_cells"] = cells
            params["triple_strides"] = strides
        return params

    # -- neighbour tables --------------------------------------------------
    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        if self.triple_tables is None:
            return nbrs
        pairs = nbrs.pairs.to_backend("numpy")
        view = pair_view(system, pairs)
        triplets = build_triplets(
            pairs, np.asarray(view.r), self.cutoff3 + self.skin
        )
        if self.max_triplets is not None:
            triplets = triplets.padded(self.max_triplets)
        return dc.replace(
            nbrs, triplets=triplets.to_backend(self.backend, self.device)
        )

    # -- kernels -------------------------------------------------------------
    def _threebody_active(self, nbrs: Neighbors) -> bool:
        return self.triple_tables is not None and nbrs.triplets is not None

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        pair = two_body(system, nbrs, params, with_derivative=False)
        energies = pair.view.to_atoms(pair.value)
        energies = energies + params["onebody"][system.species]
        if self._threebody_active(nbrs):
            triple = three_body(
                system, nbrs, params, pair.view, with_derivative=False
            )
            energies = energies + segment_sum(
                triple.value, triple.center, system.n_atoms
            )
        return energies

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        derivative = "forces" in want or "stress" in want
        pair = two_body(system, nbrs, params, with_derivative=derivative)
        view = pair.view
        energies = view.to_atoms(pair.value)
        energies = energies + params["onebody"][system.species]
        triple = None
        if self._threebody_active(nbrs):
            triple = three_body(
                system, nbrs, params, view, with_derivative=derivative
            )
            energies = energies + segment_sum(
                triple.value, triple.center, system.n_atoms
            )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            forces = view.forces(pair.coefficient)
            if triple is not None:
                forces = forces + three_body_forces(
                    triple, nbrs, system.n_atoms
                )
            out["forces"] = forces
        if "stress" in want:
            virial = view.virial(pair.coefficient, system)
            if triple is not None:
                virial = virial + three_body_virial(triple, nbrs, system)
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out


class UF2(UF3):
    """Two-body UF3 (the three-body blocks of the file are ignored)."""

    name = "uf2"
    bodies = 2
