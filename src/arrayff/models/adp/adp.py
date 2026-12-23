"""Angular Dependent Potential (ADP) matching LAMMPS ``pair_style adp``."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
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
        index = np.array(
            [self.table.index_of(int(z)) for z in mapped], dtype=np.int64
        )
        size = len(elements)
        dr, drho = self.table.dr, self.table.drho
        nr = self.table.rphi.shape[-1]
        rphi = self.table.rphi[np.ix_(index, index)].reshape(size * size, nr)
        u_arr = self.table.u[np.ix_(index, index)].reshape(size * size, nr)
        w_arr = self.table.w[np.ix_(index, index)].reshape(size * size, nr)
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
            "dr": dr,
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
    ) -> tuple[Any, Any, Any]:
        from arrayff.neighbors._table import NeighborEdgeList

        species = system.species
        view = pair_view(system, nbrs.pairs)
        assert isinstance(nbrs.pairs, NeighborEdgeList)
        src = nbrs.pairs.source
        tgt = nbrs.pairs.target
        n_atoms = int(system.positions.shape[0])

        inside = view.valid(
            do("logical_and", view.r < self.cutoff, view.r > 0.0)
        )
        active = active_indices(inside)
        if active is not None:
            if int(active.shape[0]) == 0:
                zeros_n = do("zeros", (n_atoms,), like=view.r)
                embedding = spline_rows(
                    params["embedded"],
                    species,
                    zeros_n,
                    0.0,
                    params["drho"],
                    with_slope=False,
                )
                forces = (
                    do("zeros", (n_atoms, 3), like=view.r)
                    if with_derivatives
                    else None
                )
                virial = (
                    do("zeros", (system.n_graphs, 3, 3), like=view.r)
                    if with_derivatives and with_stress
                    else None
                )
                return embedding, forces, virial
            src = src[active]
            tgt = tgt[active]
            r_safe = view.r[active]
            vec = view.vectors[active]
            inside = inside[active]
        else:
            r_safe = do("where", inside, view.r, self.cutoff)
            vec = view.vectors

        si = species[src]
        sj = species[tgt]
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

        if active is not None:
            pair = rphi * inv_r
            den_m = den_j
            u_m = u_val
            w_m = w_val
        else:
            pair = do("where", inside, rphi * inv_r, 0.0)
            den_m = do("where", inside, den_j, 0.0)
            u_m = do("where", inside, u_val, 0.0)
            w_m = do("where", inside, w_val, 0.0)

        # Pack all 11 per-atom channels (density:1, pair:1, mu:3, sym lam:6)
        # into one segment_sum instead of four separate passes.
        vx, vy, vz = vec[:, 0], vec[:, 1], vec[:, 2]
        packed = do(
            "stack",
            [
                den_m,
                pair,
                u_m * vx,
                u_m * vy,
                u_m * vz,
                w_m * (vx * vx),
                w_m * (vy * vy),
                w_m * (vz * vz),
                w_m * (vx * vy),
                w_m * (vx * vz),
                w_m * (vy * vz),
            ],
            axis=-1,
        )
        acc = segment_sum(packed, src, n_atoms)
        density = acc[:, 0]
        pair_atom = acc[:, 1]
        mu = acc[:, 2:5]
        l00, l11, l22 = acc[:, 5], acc[:, 6], acc[:, 7]
        l01, l02, l12 = acc[:, 8], acc[:, 9], acc[:, 10]
        nu = l00 + l11 + l22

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

        e_dip = 0.5 * do("sum", mu * mu, axis=-1)
        e_quad = 0.5 * (
            l00 * l00
            + l11 * l11
            + l22 * l22
            + 2.0 * (l01 * l01 + l02 * l02 + l12 * l12)
        ) - (1.0 / 6.0) * (nu * nu)
        energies = embedding + 0.5 * pair_atom + e_dip + e_quad
        if not with_derivatives:
            return energies, None, None

        # EAM radial derivative folded directly into edge gradient g_tot.
        if params["size"] == 1:
            dden_i = dden_j
        else:
            dden_i = spline_rows_at(
                params["density"], si, k_r, s_r, slope_only=True
            )
        dphi = (drphi - rphi * inv_r) * inv_r
        assert d_embedded is not None
        dE_dr = (
            dphi + d_embedded[src] * dden_j + d_embedded[tgt] * dden_i
        )
        eam_coeff = dE_dr * inv_r

        # Traceless symmetric quadrupole on N atoms, gathered onto active src.
        nu3 = nu / 3.0
        t00 = (l00 - nu3)[src]
        t11 = (l11 - nu3)[src]
        t22 = (l22 - nu3)[src]
        t01 = l01[src]
        t02 = l02[src]
        t12 = l12[src]
        mu_i = mu[src]

        mu_dot_r = mu_i[:, 0] * vx + mu_i[:, 1] * vy + mu_i[:, 2] * vz
        tx = t00 * vx + t01 * vy + t02 * vz
        ty = t01 * vx + t11 * vy + t12 * vz
        tz = t02 * vx + t12 * vy + t22 * vz
        tlam_r = do("stack", [tx, ty, tz], axis=-1)
        r_tlam_r = vx * tx + vy * ty + vz * tz

        du_m = (
            du_val if active is not None else do("where", inside, du_val, 0.0)
        )
        dw_m = (
            dw_val if active is not None else do("where", inside, dw_val, 0.0)
        )

        rad_c = (
            0.5 * eam_coeff
            + (du_m * mu_dot_r + dw_m * r_tlam_r) * inv_r
        )
        g_tot = (
            rad_c[:, None] * vec
            + u_m[:, None] * mu_i
            + (2.0 * w_m)[:, None] * tlam_r
        )
        if active is None:
            g_tot = do("where", inside[:, None], g_tot, 0.0)

        forces = segment_sum(g_tot, src, n_atoms) - segment_sum(
            g_tot, tgt, n_atoms
        )
        virial = None
        if with_stress:
            if system.n_graphs == 1:
                virial = do(
                    "reshape", do("einsum", "ei,ej->ij", vec, g_tot), (1, 3, 3)
                )
            else:
                v_edge = vec[:, :, None] * g_tot[:, None, :]
                virial = graph_sum(segment_sum(v_edge, src, n_atoms), system)
        return energies, forces, virial

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _ = self._adp_terms(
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
        energies, forces, virial = self._adp_terms(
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
            out["forces"] = forces
        if "stress" in want:
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
