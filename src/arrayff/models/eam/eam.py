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

from arrayff.core.dispatch import do, segment_sum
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
from arrayff.neighbors.pairs import half_edge_table, pair_view

__all__ = ["EAM"]


class EAM(Potential[dict[str, Any]]):
    """Tabulated EAM potential read from an ``setfl`` file."""

    name = "eam"
    data_subdir: ClassVar[str] = "eam"
    default_layout = "edges"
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
        index = np.array(
            [self.table.index_of(int(z)) for z in mapped], dtype=np.int64
        )
        size = len(elements)
        rphi = self.table.rphi[np.ix_(index, index)].reshape(
            size * size, self.table.rphi.shape[-1]
        )
        is_fs = self.table.is_fs
        if is_fs:
            density = self.table.density[np.ix_(index, index)].reshape(
                size * size, self.table.density.shape[-1]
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
            "dr": dr,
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

    def _eam_half_numpy(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any] | None:
        """Eager NumPy canonical half-edge fast path with cutoff compaction."""
        if system.n_graphs != 1:
            return None
        positions = system.positions
        species = system.species
        rphi_coeff = params["rphi"]
        den_coeff = params["density"]
        emb_coeff = params["embedded"]
        if (
            type(positions) is not np.ndarray
            or type(species) is not np.ndarray
            or type(rphi_coeff) is not np.ndarray
            or type(den_coeff) is not np.ndarray
            or type(emb_coeff) is not np.ndarray
        ):
            return None
        half = half_edge_table(nbrs.pairs)
        if half is None:
            return None
        size = int(params["size"])
        if size > 1:
            rphi_sq = rphi_coeff.reshape(size, size, -1)
            if not np.array_equal(rphi_sq, rphi_sq.transpose(1, 0, 2)):
                return None

        view = pair_view(system, half)
        n_atoms = view.n_atoms
        dtype = positions.dtype
        with_derivatives = "forces" in want or "stress" in want
        idx = np.flatnonzero((view.r < self.cutoff) & (view.r > 0.0))

        dr = float(params["dr"])
        drho = float(params["drho"])
        is_fs = bool(params.get("is_fs", False))

        if idx.size == 0:
            rho = np.zeros(n_atoms, dtype=dtype)
            emb_res = spline_rows(
                emb_coeff, species, rho, 0.0, drho, with_slope=False
            )
            out_empty: dict[str, Any] = {}
            if "energy" in want:
                out_empty["energy"] = np.array([emb_res.sum()], dtype=dtype)
            if "energies" in want:
                out_empty["energies"] = emb_res.astype(dtype, copy=False)
            if "forces" in want:
                out_empty["forces"] = np.zeros((n_atoms, 3), dtype=dtype)
            if "stress" in want:
                out_empty["stress"] = np.zeros((1, 3, 3), dtype=dtype)
            return out_empty

        r_in = view.r[idx]
        inv_r = 1.0 / r_in
        src = half.source[idx]
        tgt = half.target[idx]

        n_seg = int(rphi_coeff.shape[1])
        u = r_in * (1.0 / dr)
        k_r = np.clip(u.astype(np.int32), 0, n_seg - 1)
        s_r = (u - k_r) * dr

        if size == 1:
            base = k_r * 4
            rphi_flat = rphi_coeff.reshape(-1)
            c0 = rphi_flat[base]
            c1 = rphi_flat[base + 1]
            c2 = rphi_flat[base + 2]
            c3 = rphi_flat[base + 3]
            rphi = ((c0 * s_r + c1) * s_r + c2) * s_r + c3
            drphi = (
                (3.0 * c0 * s_r + 2.0 * c1) * s_r + c2
                if with_derivatives
                else None
            )

            den_flat = den_coeff.reshape(-1)
            d0 = den_flat[base]
            d1 = den_flat[base + 1]
            d2 = den_flat[base + 2]
            d3 = den_flat[base + 3]
            den_j = ((d0 * s_r + d1) * s_r + d2) * s_r + d3
            dden_j = (
                (3.0 * d0 * s_r + 2.0 * d1) * s_r + d2
                if with_derivatives
                else None
            )
            rho = (
                np.bincount(src, weights=den_j, minlength=n_atoms)
                + np.bincount(tgt, weights=den_j, minlength=n_atoms)
            ).astype(dtype, copy=False)

            n_seg_e = int(emb_coeff.shape[1])
            u_e = rho * (1.0 / drho)
            k_e = np.clip(np.floor(u_e).astype(np.int32), 0, n_seg_e - 1)
            s_e = (u_e - k_e) * drho
            ebase = k_e * 4
            eflat = emb_coeff.reshape(-1)
            e0 = eflat[ebase]
            e1 = eflat[ebase + 1]
            e2 = eflat[ebase + 2]
            e3 = eflat[ebase + 3]
            embedding = ((e0 * s_e + e1) * s_e + e2) * s_e + e3
            d_embedded = (
                (3.0 * e0 * s_e + 2.0 * e1) * s_e + e2
                if with_derivatives
                else None
            )
            dden_i = dden_j
        else:
            si = species[src]
            sj = species[tgt]
            pair_rows = si * size + sj
            den_rows_j = sj * size + si if is_fs else sj
            den_rows_i = pair_rows if is_fs else si

            rphi_res = spline_rows_at(
                rphi_coeff, pair_rows, k_r, s_r, with_slope=with_derivatives
            )
            den_j_res = spline_rows_at(
                den_coeff, den_rows_j, k_r, s_r, with_slope=with_derivatives
            )
            den_i_res = spline_rows_at(
                den_coeff, den_rows_i, k_r, s_r, with_slope=with_derivatives
            )
            if with_derivatives:
                rphi, drphi = rphi_res
                den_j, dden_j = den_j_res
                den_i, dden_i = den_i_res
            else:
                rphi = rphi_res
                den_j = den_j_res
                den_i = den_i_res
                drphi = dden_j = dden_i = None

            rho = (
                np.bincount(src, weights=den_j, minlength=n_atoms)
                + np.bincount(tgt, weights=den_i, minlength=n_atoms)
            ).astype(dtype, copy=False)
            emb_res = spline_rows(
                emb_coeff,
                species,
                rho,
                0.0,
                drho,
                with_slope=with_derivatives,
            )
            if with_derivatives:
                embedding, d_embedded = emb_res
            else:
                embedding = emb_res
                d_embedded = None

        pair_val = rphi * inv_r
        out: dict[str, Any] = {}
        if "energies" in want:
            half_pair = 0.5 * pair_val
            energies = (
                embedding
                + np.bincount(src, weights=half_pair, minlength=n_atoms)
                + np.bincount(tgt, weights=half_pair, minlength=n_atoms)
            ).astype(dtype, copy=False)
            out["energies"] = energies
            if "energy" in want:
                out["energy"] = np.array([energies.sum()], dtype=dtype)
        elif "energy" in want:
            out["energy"] = np.array(
                [embedding.sum() + pair_val.sum()], dtype=dtype
            )

        if with_derivatives:
            assert drphi is not None
            assert d_embedded is not None
            assert dden_j is not None
            assert dden_i is not None
            dphi = (drphi - pair_val) * inv_r
            if size == 1:
                dE_dr = dphi + (d_embedded[src] + d_embedded[tgt]) * dden_j
            else:
                dE_dr = (
                    dphi
                    + d_embedded[src] * dden_j
                    + d_embedded[tgt] * dden_i
                )
            coeff = dE_dr * inv_r
            vec_in = view.vectors[idx]
            g = coeff[:, None] * vec_in
            if "forces" in want:
                out["forces"] = segment_sum(g, src, n_atoms) - segment_sum(
                    g, tgt, n_atoms
                )
            if "stress" in want:
                virial = (g.T @ vec_in).reshape(1, 3, 3)
                out["stress"] = virial / graph_volume(system)[:, None, None]
        return out

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        fast = self._eam_half_numpy(system, nbrs, params, ("energies",))
        if fast is not None:
            return fast["energies"]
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
        fast = self._eam_half_numpy(system, nbrs, params, want)
        if fast is not None:
            return fast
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
