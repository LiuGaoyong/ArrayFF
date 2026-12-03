"""Embedded atom method (EAM) potential.

Follows ``ase.calculators.eam``::

    E = sum_i F_i(rho_i) + 1/2 sum_{i,j} phi_{a_i,a_j}(r_ij)
    rho_i = sum_{j != i} rho_{a_j}(r_ij)

All three functions are tabulated on uniform grids and evaluated with the
not-a-knot cubic spline of :mod:`arrayff.utils.interp` (the interpolant used
by ASE), so forces are continuous and the kernel stays vectorised and
differentiable on every backend.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from arrayff.potentials.eam.io.eam import EAMTable, read_setfl
from arrayff.utils.interp import spline_coefficients, spline_rows
from arrayff.potentials.pairwise._pairs import pair_geometry
from arrayff.potentials.base import Potential
from arrayff.potentials.registry import register_potential
from arrayff.utils.dispatch import do
from arrayff.neighbors._table import NeighborPaddedTable

__all__ = ["EAM"]


@register_potential("eam")
class EAM(Potential):
    """Tabulated EAM potential read from an ``setfl`` file."""

    name = "eam"

    def __init__(
        self,
        potential: str,
        cutoff: float | None = None,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "scipy",
        skin: float = 0.5,
        jit: bool = False,
        method: str = "analytic",
    ) -> None:
        self.table: EAMTable = read_setfl(potential)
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
        )

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        index = np.array([self.table.index_of(int(z)) for z in elements])
        size = len(elements)
        rphi = self.table.rphi[np.ix_(index, index)].reshape(size * size, -1)
        dr, drho = self.table.dr, self.table.drho
        result = {
            "size": size,
            "embedded": self._to_backend(
                spline_coefficients(self.table.embedded[index], drho)
            ),
            "density": self._to_backend(
                spline_coefficients(self.table.density[index], dr)
            ),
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
        positions: Any,
        species: Any,
        table: NeighborPaddedTable,
        cell: Any,
        params: dict[str, Any],
        *,
        want_forces: bool = False,
        want_stress: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Return ``(energy, forces, stress)``; unrequested terms are None."""
        if table.index.shape[1] == 0:
            energy = do("sum", positions * 0.0)
            forces = do("zeros_like", positions) if want_forces else None
            stress = (
                do("zeros", (3, 3), like=positions) if want_stress else None
            )
            return energy, forces, stress

        index = table.index
        mask = table.mask
        size = params["size"]
        species_j = species[index]
        centre = species[:, None]
        vectors, distance = pair_geometry(positions, table, cell)
        inside = do(
            "logical_and",
            mask,
            do("logical_and", distance < self.cutoff, distance > 0.0),
        )
        r_safe = do("where", inside, distance, self.cutoff)
        pair_rows = centre * size + species_j
        with_derivatives = want_forces or want_stress

        # phi_a,b(r) = (r * phi)(r) / r
        spline = dict(with_slope=with_derivatives)
        dr = params["dr"]
        rphi = spline_rows(params["rphi"], pair_rows, r_safe, 0.0, dr, **spline)
        density_value = spline_rows(
            params["density"], species_j, r_safe, 0.0, dr, **spline
        )
        if with_derivatives:
            rphi, drphi = rphi
            density_value, density_slope = density_value
        pair_energy = 0.5 * do("sum", do("where", inside, rphi / r_safe, 0.0))

        # rho_i = sum_j rho_{a_j}(r_ij)
        density = do("sum", do("where", inside, density_value, 0.0), axis=-1)
        embedding = spline_rows(
            params["embedded"], species, density, 0.0, params["drho"], **spline
        )
        if with_derivatives:
            embedding, d_embedded = embedding
        energy = pair_energy + do("sum", embedding)
        if not with_derivatives:
            return energy, None, None

        dphi = drphi / r_safe - rphi / (r_safe * r_safe)
        dE_dr = dphi + (d_embedded[:, None] + d_embedded[index]) * (
            density_slope
        )
        coefficient = do("where", inside, dE_dr / r_safe, 0.0)
        forces = None
        stress = None
        if want_forces:
            forces = do("sum", coefficient[:, :, None] * vectors, axis=1)
        if want_stress:
            virial = 0.5 * do(
                "einsum", "nm,nmi,nmj->ij", coefficient, vectors, vectors
            )
            stress = virial / do("abs", do("linalg.det", cell))
        return energy, forces, stress

    def energy_arrays(
        self,
        positions: Any,
        species: Any,
        table: NeighborPaddedTable,
        cell: Any,
        pbc: Any,
        params: dict[str, Any],
    ) -> Any:
        energy, _, _ = self._eam_terms(
            positions, species, table, cell, params
        )
        return energy

    def evaluate_arrays(  # type: ignore[override]
        self,
        positions: Any,
        species: Any,
        table: NeighborPaddedTable,
        cell: Any,
        pbc: Any,
        params: dict[str, Any],
        *,
        want: tuple[str, ...] = ("energy", "forces", "stress"),
    ) -> dict[str, Any]:
        energy, forces, stress = self._eam_terms(
            positions,
            species,
            table,
            cell,
            params,
            want_forces="forces" in want,
            want_stress="stress" in want,
        )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = energy
        if forces is not None:
            out["forces"] = forces
        if stress is not None:
            out["stress"] = stress
        return out
