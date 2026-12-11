"""Angular Dependent Potential (ADP) matching LAMMPS ``pair_style adp``."""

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
from arrayff.io.adp import ADPTable, read_adp
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["ADP"]


class ADP(Potential[dict[str, Any]]):
    """Tabulated Angular Dependent Potential read from a LAMMPS ``.adp`` file.

    Adds dipole (``u``) and quadrupole (``w``) angular distortions on top of
    EAM using only the pair neighbour list (no triplet table required).
    """

    name = "adp"
    data_subdir: ClassVar[str] = "adp"
    default_layout = "edges"
    pads_pairs = True
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
    )

    def __init__(
        self,
        potential: str | pathlib.Path | ADPTable = "AlCu.adp",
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
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if isinstance(potential, ADPTable):
            self.table = potential
        else:
            self.table = read_adp(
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
            layout="edges",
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
        dr, drho = self.table.dr, self.table.drho
        rphi = self.table.rphi[np.ix_(index, index)].reshape(size * size, -1)
        u_arr = self.table.u[np.ix_(index, index)].reshape(size * size, -1)
        w_arr = self.table.w[np.ix_(index, index)].reshape(size * size, -1)
        out = {
            "size": size,
            "embedded": self._to_backend(
                spline_coefficients(self.table.embedded[index], drho)
            ),
            "density": self._to_backend(
                spline_coefficients(self.table.density[index], dr)
            ),
            "rphi": self._to_backend(spline_coefficients(rphi, dr)),
            "u": self._to_backend(spline_coefficients(u_arr, dr)),
            "w": self._to_backend(spline_coefficients(w_arr, dr)),
            "nr": self.table.nr,
            "dr": dr,
            "nrho": self.table.nrho,
            "drho": drho,
        }
        self._param_cache[key] = out
        return out

    def _adp_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
        with_stress: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any]:
        species = system.species
        view = pair_view(system, nbrs.pairs)
        si = view.gather_i(species)
        sj = view.gather_j(species)
        n_atoms = int(system.positions.shape[0])

        inside = view.valid(
            do("logical_and", view.r < self.cutoff, view.r > 0.0)
        )
        r_safe = do("where", inside, view.r, self.cutoff)
        inv_r = 1.0 / r_safe
        pair_rows = si * params["size"] + sj
        dr = params["dr"]
        k_r, s_r = spline_segment(params["rphi"].shape[1], r_safe, 0.0, dr)

        rphi = spline_rows_at(
            params["rphi"], pair_rows, k_r, s_r, with_slope=with_derivatives
        )
        den_j = spline_rows_at(
            params["density"], sj, k_r, s_r, with_slope=with_derivatives
        )
        u_val = spline_rows_at(
            params["u"], pair_rows, k_r, s_r, with_slope=with_derivatives
        )
        w_val = spline_rows_at(
            params["w"], pair_rows, k_r, s_r, with_slope=with_derivatives
        )
        if with_derivatives:
            rphi, drphi = rphi
            den_j, dden_j = den_j
            u_val, du_val = u_val
            w_val, dw_val = w_val
        else:
            drphi = dden_j = du_val = dw_val = None

        pair = do("where", inside, rphi * inv_r, 0.0)
        density = view.to_atoms(do("where", inside, den_j, 0.0))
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
        else:
            d_embedded = None

        u_m = do("where", inside, u_val, 0.0)
        w_m = do("where", inside, w_val, 0.0)
        vec = view.vectors  # (E, 3)

        from arrayff.neighbors._table import NeighborEdgeList

        assert isinstance(nbrs.pairs, NeighborEdgeList)
        src = nbrs.pairs.source
        tgt = nbrs.pairs.target

        # Dipole mu_i = sum_j u_ij r_ij  (N, 3)
        mu = segment_sum(u_m[:, None] * vec, src, n_atoms)
        # Quadrupole lam_i = sum_j w_ij (r_ij (x) r_ij)  (N, 3, 3)
        rr = vec[:, :, None] * vec[:, None, :]
        lam = segment_sum(w_m[:, None, None] * rr, src, n_atoms)
        nu = lam[:, 0, 0] + lam[:, 1, 1] + lam[:, 2, 2]

        e_dip = 0.5 * do("sum", mu * mu, axis=-1)
        e_quad = 0.5 * do("sum", lam * lam, axis=(-2, -1)) - (1.0 / 6.0) * (
            nu * nu
        )
        energies = embedding + 0.5 * view.to_atoms(pair) + e_dip + e_quad
        if not with_derivatives:
            return energies, view, None, None, None

        # EAM radial derivative
        if params["size"] == 1:
            dden_i = dden_j
        else:
            dden_i = spline_rows_at(
                params["density"], si, k_r, s_r, slope_only=True
            )
        dphi = (drphi - rphi * inv_r) * inv_r
        dE_dr = (
            dphi
            + view.gather_i(d_embedded) * dden_j
            + view.gather_j(d_embedded) * dden_i
        )
        eam_coeff = do("where", inside, dE_dr * inv_r, 0.0)

        # Angular (dipole + quadrupole) edge gradient g_ij = dE_{ang, i} / dr_ij
        # Compute traceless quadrupole on (N, 3, 3) atoms before gathering.
        eye = do("eye", 3, like=vec)
        tlam = lam - (nu / 3.0)[:, None, None] * eye[None, :, :]
        mu_i = mu[src]  # (E, 3)
        tlam_i = tlam[src]  # (E, 3, 3)

        mu_dot_r = do("sum", mu_i * vec, axis=-1)
        tlam_r = do("einsum", "eab,eb->ea", tlam_i, vec)
        r_tlam_r = do("sum", vec * tlam_r, axis=-1)

        du_m = do("where", inside, du_val, 0.0)
        dw_m = do("where", inside, dw_val, 0.0)

        g_dip = (
            u_m[:, None] * mu_i
            + (du_m * inv_r * mu_dot_r)[:, None] * vec
        )
        g_quad = (
            (2.0 * w_m)[:, None] * tlam_r
            + (dw_m * inv_r * r_tlam_r)[:, None] * vec
        )
        g_ang = do("where", inside[:, None], g_dip + g_quad, 0.0)

        f_ang = segment_sum(g_ang, src, n_atoms) - segment_sum(
            g_ang, tgt, n_atoms
        )
        v_ang_atom = None
        if with_stress:
            v_ang_edge = vec[:, :, None] * g_ang[:, None, :]
            v_ang_atom = segment_sum(v_ang_edge, src, n_atoms)
        return energies, view, eam_coeff, f_ang, v_ang_atom

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _, _, _ = self._adp_terms(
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
        with_deriv = "forces" in want or "stress" in want
        energies, view, eam_coeff, f_ang, v_ang_atom = self._adp_terms(
            system,
            nbrs,
            params,
            with_derivatives=with_deriv,
            with_stress="stress" in want,
        )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            out["forces"] = view.forces(eam_coeff) + f_ang
        if "stress" in want:
            virial = view.virial(eam_coeff, system) + graph_sum(
                v_ang_atom, system
            )
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
