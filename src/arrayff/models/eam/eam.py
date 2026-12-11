"""Embedded atom method (EAM) potential.

Follows ``ase.calculators.eam``::

    E = sum_i F_i(rho_i) + 1/2 sum_{i,j} phi_{a_i,a_j}(r_ij)
    rho_i = sum_{j != i} rho_{a_j}(r_ij)

All three functions are tabulated on uniform grids and evaluated with the
not-a-knot cubic spline of :mod:`arrayff.core.interp` (the interpolant used
by ASE), so forces are continuous and the kernel stays vectorised and
differentiable on every backend.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from arrayff.core.dispatch import do
from arrayff.core.interp import (
    spline_coefficients,
    spline_rows,
    spline_rows_at,
    spline_segment,
)
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.eam_setfl import EAMTable, read_eam
from arrayff.models.base import Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["EAM"]


class EAM(Potential[dict[str, Any]]):
    """Tabulated EAM potential read from an ``setfl`` file."""

    name = "eam"
    data_subdir: ClassVar[str] = "eam"
    pads_pairs = True

    def __init__(
        self,
        potential: str | pathlib.Path | EAMTable,
        cutoff: float | None = None,
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if isinstance(potential, EAMTable):
            self.table = potential
        else:
            self.table = read_eam(
                resolve_potential(potential, self.data_subdir)
            )
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        super().__init__(
            cutoff or self.table.cutoff,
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

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        index = np.array([self.table.index_of(int(z)) for z in mapped])
        size = len(elements)
        rphi = self.table.rphi[np.ix_(index, index)].reshape(size * size, -1)
        is_fs = self.table.is_fs
        if is_fs:
            density = self.table.density[np.ix_(index, index)].reshape(
                size * size, -1
            )
        else:
            density = self.table.density[index]
        dr, drho = self.table.dr, self.table.drho
        result = {
            "size": size,
            "is_fs": is_fs,
            "embedded": self._to_backend(
                spline_coefficients(self.table.embedded[index], drho)
            ),
            "density": self._to_backend(spline_coefficients(density, dr)),
            "rphi": self._to_backend(spline_coefficients(rphi, dr)),
            "nr": self.table.nr,
            "dr": dr,
            "nrho": self.table.nrho,
            "drho": drho,
        }
        self._param_cache[key] = result
        return result

    def _eam_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
    ) -> tuple[Any, Any, Any]:
        """Return ``(energies, view, dE/dr / r)``; the last is ``None``
        unless ``with_derivatives``."""
        species = system.species
        view = pair_view(system, nbrs.pairs)
        species_i = view.gather_i(species)
        species_j = view.gather_j(species)
        inside = view.valid(
            do("logical_and", view.r < self.cutoff, view.r > 0.0)
        )
        r_safe = do("where", inside, view.r, self.cutoff)
        inv_r = 1.0 / r_safe
        pair_rows = species_i * params["size"] + species_j
        dr = params["dr"]
        k_r, s_r = spline_segment(params["rphi"].shape[1], r_safe, 0.0, dr)

        is_fs = bool(params.get("is_fs", False))
        den_rows_j = (
            species_j * params["size"] + species_i if is_fs else species_j
        )
        # phi_ab(r) = (r * phi)(r) / r
        rphi = spline_rows_at(
            params["rphi"], pair_rows, k_r, s_r, with_slope=with_derivatives
        )
        density_j = spline_rows_at(
            params["density"], den_rows_j, k_r, s_r, with_slope=with_derivatives
        )
        if with_derivatives:
            rphi, drphi = rphi
            density_j, density_slope_j = density_j
        pair = do("where", inside, rphi * inv_r, 0.0)

        # rho_i = sum_j rho_{a_j -> a_i}(r_ij)
        density = view.to_atoms(do("where", inside, density_j, 0.0))
        embedding = spline_rows(
            params["embedded"],
            species,
            density,
            0.0,
            params["drho"],
            with_slope=with_derivatives,
        )
        if with_derivatives:
            embedding, d_embedded = embedding
        energies = embedding + 0.5 * view.to_atoms(pair)
        if not with_derivatives:
            return energies, view, None

        # rho_{a_i -> a_j}(r_ij) enters rho_j: F'_j pairs with the centre's
        # density contribution.
        if params["size"] == 1:
            density_slope_i = density_slope_j  # type: ignore
        else:
            den_rows_i = pair_rows if is_fs else species_i
            density_slope_i = spline_rows_at(
                params["density"], den_rows_i, k_r, s_r, slope_only=True
            )
        dphi = (drphi - rphi * inv_r) * inv_r  # type: ignore
        dE_dr = (
            dphi
            + view.gather_i(d_embedded) * density_slope_j  # type: ignore
            + view.gather_j(d_embedded) * density_slope_i  # type: ignore
        )
        coefficient = do("where", inside, dE_dr * inv_r, 0.0)
        return energies, view, coefficient

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _ = self._eam_terms(
            system, nbrs, params, with_derivatives=False
        )
        return energies

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        with_derivatives = "forces" in want or "stress" in want
        energies, view, coefficient = self._eam_terms(
            system, nbrs, params, with_derivatives=with_derivatives
        )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            out["forces"] = view.forces(coefficient)
        if "stress" in want:
            out["stress"] = (
                view.virial(coefficient, system)
                / graph_volume(system)[:, None, None]
            )
        return out
