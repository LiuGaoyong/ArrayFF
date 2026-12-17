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
        r_safe = do("where", inside2, view.r, cut2 + 1.0)
        denom = do("where", inside2, r_safe - cut2, -1.0)
        inv_denom = 1.0 / denom
        exp2 = do("where", inside2, do("exp", sigma * inv_denom), 0.0)
        u = sigma / r_safe
        dpoly: Any = None
        if std_pq:
            u2 = u * u
            up = u2 * u2
            poly = B * up - 1.0
            if with_derivatives:
                dpoly = (-4.0 * B * up) / r_safe
        else:
            p = params["p"][si, sj]
            q = params["q"][si, sj]
            up = u**p
            uq = u**q
            poly = B * up - uq
            if with_derivatives:
                dpoly = (-p * B * up + q * uq) / r_safe
        ae = A * eps2
        phi2 = do("where", inside2, ae * poly * exp2, 0.0)
        energies = 0.5 * view.to_atoms(phi2)

        pair_coeff = None
        if with_derivatives:
            dphi2 = ae * exp2 * (dpoly - poly * sigma * inv_denom * inv_denom)
            pair_coeff = do("where", inside2, dphi2 / r_safe, 0.0)

        triplets = nbrs.triplets
        n_atoms = int(system.positions.shape[0])
        if triplets is None or len(triplets) == 0:
            return energies, view, pair_coeff, None, None

        e_ij = triplets.edge_first
        e_ik = triplets.edge_second
        center = triplets.center
        first = triplets.first
        second = triplets.second

        r_ij = view.r[e_ij]
        r_ik = view.r[e_ik]

        sc = species[center]
        sf = species[first]
        ss = species[second]

        cut_ij = params["cut"][sc, sf]
        cut_ik = params["cut"][sc, ss]
        in_ij = do("logical_and", r_ij < cut_ij - 1e-12, r_ij > 0.0)
        in_ik = do("logical_and", r_ik < cut_ik - 1e-12, r_ik > 0.0)
        inside3 = do("logical_and", in_ij, in_ik)
        if triplets.mask is not None:
            inside3 = do("logical_and", inside3, triplets.mask)

        active = active_indices(inside3)
        if active is not None:
            if len(active) == 0:
                return energies, view, pair_coeff, None, None
            e_ij = e_ij[active]
            e_ik = e_ik[active]
            center = center[active]
            first = first[active]
            second = second[active]
            r_ij = r_ij[active]
            r_ik = r_ik[active]
            sc = sc[active]
            sf = sf[active]
            ss = ss[active]
            cut_ij = cut_ij[active]
            cut_ik = cut_ik[active]
            inside3 = inside3[active]

        vec_ij = view.vectors[e_ij]
        vec_ik = view.vectors[e_ik]
        gs_ij = params["gamma_sigma"][sc, sf]
        gs_ik = params["gamma_sigma"][sc, ss]
        lam_eps = params["lam_eps3"][sc, sf, ss]
        cos0 = params["cos0"][sc, sf, ss]

        rij_s = do("where", inside3, r_ij, 1.0)
        rik_s = do("where", inside3, r_ik, 1.0)
        dij = do("where", inside3, r_ij - cut_ij, -1.0)
        dik = do("where", inside3, r_ik - cut_ik, -1.0)
        inv_dij = 1.0 / dij
        inv_dik = 1.0 / dik

        exp3 = do(
            "where", inside3, do("exp", gs_ij * inv_dij + gs_ik * inv_dik), 0.0
        )
        inv_rij = 1.0 / rij_s
        inv_rik = 1.0 / rik_s
        u_ij = vec_ij * inv_rij[:, None]
        u_ik = vec_ik * inv_rik[:, None]
        cos_t = do("sum", u_ij * u_ik, axis=-1)
        dcos = cos_t - cos0
        h3 = do("where", inside3, lam_eps * (dcos * dcos) * exp3, 0.0)
        energies = energies + segment_sum(h3, center, n_atoms)

        if not with_derivatives:
            return energies, view, pair_coeff, None, None

        dh_drij = -h3 * gs_ij * (inv_dij * inv_dij)
        dh_drik = -h3 * gs_ik * (inv_dik * inv_dik)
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
        v3_atom = None
        if with_stress:
            v3_tri = (
                vec_ij[:, :, None] * g_ij[:, None, :]
                + vec_ik[:, :, None] * g_ik[:, None, :]
            )
            v3_atom = segment_sum(v3_tri, center, n_atoms)
        return energies, view, pair_coeff, f3, v3_atom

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
                virial = virial + graph_sum(v3_atom, system)
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
