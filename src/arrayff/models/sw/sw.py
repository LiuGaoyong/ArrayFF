"""Stillinger-Weber (SW) potential matching LAMMPS ``pair_style sw``."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.sw import SWParameters, read_sw
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors._manybody import flat_pairs, triplets_from_edges
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["StillingerWeber"]


class StillingerWeber(Potential[dict[str, Any]]):
    """Stillinger-Weber two- and three-body potential.

    Reads standard LAMMPS ``.sw`` files (local path or bundled name under
    ``arrayff.data/sw/`` such as ``"Si.sw"`` or ``"GaN.sw"``).
    """

    name = "sw"
    data_subdir: ClassVar[str] = "sw"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
    )

    def __init__(
        self,
        potential: str | pathlib.Path | SWParameters = "Si.sw",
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
        if isinstance(potential, SWParameters):
            self._potential_params = potential
        else:
            self._potential_params = read_sw(
                resolve_potential(potential, self.data_subdir)
            )
        cutoff = self._potential_params.max_cutoff()
        if cutoff <= 0.0:
            raise ValueError("Stillinger-Weber potential has zero cutoff")
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        super().__init__(
            cutoff,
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
    def potential_params(self) -> SWParameters:
        return self._potential_params

    @property
    def parameters(self) -> SWParameters:
        return self._potential_params

    def _with_triplets(self, base: Neighbors) -> Neighbors:
        if base.triplets is not None:
            return base
        source, target, valid = flat_pairs(base.pairs)
        triplets = triplets_from_edges(source, target, valid).to_backend(
            self.backend, device=self.device
        )
        return Neighbors(pairs=base.pairs, triplets=triplets)

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        return self._with_triplets(nbrs)

    def _symbols(self, elements: np.ndarray) -> list[str]:
        return self._map_symbols(elements)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        syms = self._symbols(elements)
        s = len(syms)
        eps2 = np.zeros((s, s))
        sigma = np.ones((s, s))
        a_cut = np.zeros((s, s))
        gamma = np.zeros((s, s))
        A = np.zeros((s, s))
        B = np.zeros((s, s))
        p_exp = np.zeros((s, s))
        q_exp = np.zeros((s, s))
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                entry = self._potential_params.entry(ei, ej, ej)
                eps2[i, j] = entry.epsilon
                sigma[i, j] = entry.sigma
                a_cut[i, j] = entry.a * entry.sigma
                gamma[i, j] = entry.gamma
                A[i, j] = entry.A
                B[i, j] = entry.B
                p_exp[i, j] = entry.p
                q_exp[i, j] = entry.q

        lam_eps3 = np.zeros((s, s, s))
        cos0 = np.zeros((s, s, s))
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    entry = self._potential_params.entry(ei, ej, ek)
                    lam_eps3[i, j, k] = entry.lam * entry.epsilon
                    cos0[i, j, k] = entry.costheta0

        out = {
            "eps2": self._to_backend(eps2),
            "sigma": self._to_backend(sigma),
            "cut": self._to_backend(a_cut),
            "gamma_sigma": self._to_backend(gamma * sigma),
            "A": self._to_backend(A),
            "B": self._to_backend(B),
            "p": self._to_backend(p_exp),
            "q": self._to_backend(q_exp),
            "std_pq": bool(np.all(p_exp == 4.0) and np.all(q_exp == 0.0)),
            "lam_eps3": self._to_backend(lam_eps3),
            "cos0": self._to_backend(cos0),
        }
        self._param_cache[key] = out
        return out

    def _sw_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
        with_stress: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Compute per-atom energies and optional force/virial terms."""
        species = system.species
        view = pair_view(system, nbrs.pairs)
        si = view.gather_i(species)
        sj = view.gather_j(species)

        cut2 = params["cut"][si, sj]
        sigma = params["sigma"][si, sj]
        eps2 = params["eps2"][si, sj]
        A = params["A"][si, sj]
        B = params["B"][si, sj]
        std_pq = bool(params.get("std_pq", False))

        inside2 = view.valid(do("logical_and", view.r < cut2, view.r > 0.0))
        n_edges = int(view.r.shape[0])
        n_atoms = int(system.positions.shape[0])
        act2 = (
            active_indices(inside2, keep_empty=True)
            if not view.padded
            else None
        )
        if act2 is not None:
            if int(act2.shape[0]) == 0:
                zeros_n = do("zeros", (n_atoms,), like=view.r)
                pair_coeff = (
                    do("zeros", (n_edges,), like=view.r)
                    if with_derivatives
                    else None
                )
                return zeros_n, view, pair_coeff, None, None
            r_2 = view.r[act2]
            si_2 = si[act2]
            sj_2 = sj[act2]
            cut_2 = cut2[act2]
            sig_2 = sigma[act2]
            eps_2 = eps2[act2]
            A_2 = A[act2]
            B_2 = B[act2]
            inv_r2 = 1.0 / r_2
            inv_denom2 = 1.0 / (r_2 - cut_2)
            exp2 = do("exp", sig_2 * inv_denom2)
            u = sig_2 * inv_r2
            dpoly: Any = None
            if std_pq:
                u2 = u * u
                up = u2 * u2
                poly = B_2 * up - 1.0
                if with_derivatives:
                    dpoly = (-4.0 * B_2 * up) * inv_r2
            else:
                p_2 = params["p"][si_2, sj_2]
                q_2 = params["q"][si_2, sj_2]
                up = u**p_2
                uq = u**q_2
                poly = B_2 * up - uq
                if with_derivatives:
                    dpoly = (-p_2 * B_2 * up + q_2 * uq) * inv_r2
            ae = A_2 * eps_2
            phi2_a = ae * poly * exp2
            energies = 0.5 * segment_sum(phi2_a, view.centre[act2], n_atoms)
            pair_coeff = None
            if with_derivatives:
                dphi2 = (
                    ae
                    * exp2
                    * (dpoly - poly * sig_2 * inv_denom2 * inv_denom2)
                )
                pair_coeff = segment_sum(dphi2 * inv_r2, act2, n_edges)
        else:
            r_safe = do("where", inside2, view.r, cut2 + 1.0)
            denom = do("where", inside2, r_safe - cut2, -1.0)
            inv_denom = 1.0 / denom
            exp2 = do("where", inside2, do("exp", sigma * inv_denom), 0.0)
            inv_r_s = 1.0 / r_safe
            u = sigma * inv_r_s
            dpoly = None
            if std_pq:
                u2 = u * u
                up = u2 * u2
                poly = B * up - 1.0
                if with_derivatives:
                    dpoly = (-4.0 * B * up) * inv_r_s
            else:
                p = params["p"][si, sj]
                q = params["q"][si, sj]
                up = u**p
                uq = u**q
                poly = B * up - uq
                if with_derivatives:
                    dpoly = (-p * B * up + q * uq) * inv_r_s
            ae = A * eps2
            phi2 = do("where", inside2, ae * poly * exp2, 0.0)
            energies = 0.5 * view.to_atoms(phi2)
            pair_coeff = None
            if with_derivatives:
                dphi2 = (
                    ae
                    * exp2
                    * (dpoly - poly * sigma * inv_denom * inv_denom)
                )
                pair_coeff = do("where", inside2, dphi2 * inv_r_s, 0.0)

        triplets = nbrs.triplets
        if triplets is None or len(triplets) == 0:
            return energies, view, pair_coeff, None, None

        e_ij = triplets.edge_first
        e_ik = triplets.edge_second
        center = triplets.center
        first = triplets.first
        second = triplets.second

        # Precompute per-edge 3B radial factors (exp, 1/r, unit vector, gs/d^2)
        # once per edge instead of ~6x per triplet.
        in_e3 = view.valid(
            do("logical_and", view.r < cut2 - 1e-12, view.r > 0.0)
        )
        inside3 = do("logical_and", in_e3[e_ij], in_e3[e_ik])
        if triplets.mask is not None:
            inside3 = do("logical_and", inside3, triplets.mask)

        active = active_indices(inside3, keep_empty=True)
        if active is not None:
            if int(active.shape[0]) == 0:
                return energies, view, pair_coeff, None, None
            e_ij = e_ij[active]
            e_ik = e_ik[active]
            center = center[active]
            first = first[active]
            second = second[active]
            inside3 = inside3[active]

        sc = species[center]
        sf = species[first]
        ss = species[second]
        lam_eps = params["lam_eps3"][sc, sf, ss]
        cos0 = params["cos0"][sc, sf, ss]

        if act2 is not None:
            # Compute edge-level 3B factors on active2 edges and remap indices.
            in_e3_a = r_2 < cut_2 - 1e-12
            inv_d_a = do("where", in_e3_a, inv_denom2, 0.0)
            gs_a = params["gamma_sigma"][si_2, sj_2]
            exp_e_a = do("where", in_e3_a, do("exp", gs_a * inv_d_a), 0.0)
            u_e_a = view.vectors[act2] * inv_r2[:, None]
            remap = do("cumsum", do("astype", inside2, "int64"), 0) - 1
            ri = remap[e_ij]
            rk = remap[e_ik]
            exp3 = exp_e_a[ri] * exp_e_a[rk]
            inv_rij = inv_r2[ri]
            inv_rik = inv_r2[rk]
            u_ij = u_e_a[ri]
            u_ik = u_e_a[rk]
            gs_inv_d2_ij = (gs_a * inv_d_a * inv_d_a)[ri]
            gs_inv_d2_ik = (gs_a * inv_d_a * inv_d_a)[rk]
            vec_ij = view.vectors[e_ij]
            vec_ik = view.vectors[e_ik]
        else:
            r_e_s = do("where", in_e3, view.r, 1.0)
            inv_r_e = 1.0 / r_e_s
            u_e = view.vectors * inv_r_e[:, None]
            d_e = do("where", in_e3, view.r - cut2, -1.0)
            inv_d_e = 1.0 / d_e
            gs_e = params["gamma_sigma"][si, sj]
            exp_e = do("where", in_e3, do("exp", gs_e * inv_d_e), 0.0)
            exp3 = do("where", inside3, exp_e[e_ij] * exp_e[e_ik], 0.0)
            inv_rij = inv_r_e[e_ij]
            inv_rik = inv_r_e[e_ik]
            u_ij = u_e[e_ij]
            u_ik = u_e[e_ik]
            gs_inv_d2_e = gs_e * (inv_d_e * inv_d_e)
            gs_inv_d2_ij = gs_inv_d2_e[e_ij]
            gs_inv_d2_ik = gs_inv_d2_e[e_ik]
            vec_ij = view.vectors[e_ij]
            vec_ik = view.vectors[e_ik]

        cos_t = do("sum", u_ij * u_ik, axis=-1)
        dcos = cos_t - cos0
        h3 = do("where", inside3, lam_eps * (dcos * dcos) * exp3, 0.0)
        energies = energies + segment_sum(h3, center, n_atoms)

        if not with_derivatives:
            return energies, view, pair_coeff, None, None

        dh_drij = -h3 * gs_inv_d2_ij
        dh_drik = -h3 * gs_inv_d2_ik
        dh_dcos = do("where", inside3, 2.0 * lam_eps * dcos * exp3, 0.0)

        g_ij = (
            dh_drij[:, None] * u_ij
            + (dh_dcos * inv_rij)[:, None] * (u_ik - cos_t[:, None] * u_ij)
        )
        g_ik = (
            dh_drik[:, None] * u_ik
            + (dh_dcos * inv_rik)[:, None] * (u_ij - cos_t[:, None] * u_ik)
        )
        g_ij = do("where", inside3[:, None], g_ij, 0.0)
        g_ik = do("where", inside3[:, None], g_ik, 0.0)

        f3 = (
            segment_sum(g_ij + g_ik, center, n_atoms)
            - segment_sum(g_ij, first, n_atoms)
            - segment_sum(g_ik, second, n_atoms)
        )
        v3 = None
        if with_stress:
            if system.n_graphs == 1:
                v3_tot = do("einsum", "ei,ej->ij", vec_ij, g_ij) + do(
                    "einsum", "ei,ej->ij", vec_ik, g_ik
                )
                v3 = do("reshape", v3_tot, (1, 3, 3))
            else:
                v3_tri = (
                    vec_ij[:, :, None] * g_ij[:, None, :]
                    + vec_ik[:, :, None] * g_ik[:, None, :]
                )
                v3 = graph_sum(segment_sum(v3_tri, center, n_atoms), system)
        return energies, view, pair_coeff, f3, v3

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _, _, _ = self._sw_terms(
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
        energies, view, pair_coeff, f3, v3_atom = self._sw_terms(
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
            forces = view.forces(pair_coeff)
            if f3 is not None:
                forces = forces + f3
            out["forces"] = forces
        if "stress" in want:
            virial = view.virial(pair_coeff, system)
            if v3_atom is not None:
                virial = virial + v3_atom
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
