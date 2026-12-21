"""Vashishta potential matching LAMMPS ``pair_style vashishta``."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.vashishta import VashishtaParameters, read_vashishta
from arrayff.models.base import Capabilities, Potential
from arrayff.models.pairwise.forms import ZBL_KE
from arrayff.neighbors._manybody import flat_pairs, triplets_from_edges
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["Vashishta"]


def _raw_pair(
    r: Any,
    H: Any,
    eta: Any,
    qq: Any,
    inv_l1: Any,
    D: Any,
    inv_l4: Any,
    W: Any,
    *,
    with_derivative: bool = True,
) -> tuple[Any, Any]:
    """Unshifted two-body Vashishta energy ``U(r)`` and optional ``U'(r)``."""
    inv_r = 1.0 / r
    inv_r2 = inv_r * inv_r
    inv_r4 = inv_r2 * inv_r2
    inv_r6 = inv_r4 * inv_r2

    steric = H * (inv_r**eta)
    exp1 = do("exp", -r * inv_l1)
    coul = qq * inv_r * exp1
    exp4 = do("exp", -r * inv_l4)
    dip = -D * inv_r4 * exp4
    vdw = -W * inv_r6
    u = steric + coul + dip + vdw
    if not with_derivative:
        return u, None

    d_steric = -eta * steric * inv_r
    d_coul = -coul * (inv_r + inv_l1)
    d_dip = -dip * (4.0 * inv_r + inv_l4)
    d_vdw = -6.0 * vdw * inv_r
    du = d_steric + d_coul + d_dip + d_vdw
    return u, du


class Vashishta(Potential[dict[str, Any]]):
    """Vashishta two- and three-body potential.

    Reads standard LAMMPS ``.vashishta`` files (e.g. ``"SiC.vashishta"``,
    ``"SiO.1997.vashishta"``, ``"InP.vashishta"``).
    """

    name = "vashishta"
    data_subdir: ClassVar[str] = "vashishta"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
    )

    def __init__(
        self,
        potential: str | pathlib.Path | VashishtaParameters = "SiC.vashishta",
        *,
        ke: float = ZBL_KE,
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
        if isinstance(potential, VashishtaParameters):
            self._potential_params = potential
        else:
            self._potential_params = read_vashishta(
                resolve_potential(potential, self.data_subdir)
            )
        self.ke = float(ke)
        cutoff = self._potential_params.max_cutoff()
        if cutoff <= 0.0:
            raise ValueError("Vashishta potential has zero cutoff")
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
    def potential_params(self) -> VashishtaParameters:
        return self._potential_params

    @property
    def parameters(self) -> VashishtaParameters:
        return self._potential_params

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        if nbrs.triplets is not None:
            return nbrs
        pairs_np = nbrs.pairs.to_backend("numpy")
        source, target, valid = flat_pairs(pairs_np)
        r0_max = max(
            (
                float(e.r0)
                for e in self._potential_params.entries.values()
                if e.B != 0.0
            ),
            default=0.0,
        )
        if r0_max <= 0.0:
            return nbrs
        view = pair_view(system, pairs_np)
        r_np = np.asarray(view.r, dtype=float).reshape(-1)
        valid = valid & (r_np < r0_max + self.skin)
        triplets = triplets_from_edges(source, target, valid).to_backend(
            self.backend, device=self.device
        )
        return Neighbors(pairs=nbrs.pairs, triplets=triplets)

    def _symbols(self, elements: np.ndarray) -> list[str]:
        return self._map_symbols(elements)

    def _tables_for_symbols(self, syms: Sequence[str]) -> dict[str, Any]:
        s = len(syms)
        H = np.zeros((s, s))
        eta = np.ones((s, s))
        qq = np.zeros((s, s))
        inv_l1 = np.zeros((s, s))
        D = np.zeros((s, s))
        inv_l4 = np.zeros((s, s))
        W = np.zeros((s, s))
        rc = np.zeros((s, s))

        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                e = self._potential_params.entry(ei, ej, ej)
                H[i, j] = e.H
                eta[i, j] = e.eta
                qq[i, j] = self.ke * e.Zi * e.Zj
                inv_l1[i, j] = 0.0 if e.lambda1 == 0.0 else 1.0 / e.lambda1
                D[i, j] = e.D
                inv_l4[i, j] = 0.0 if e.lambda4 == 0.0 else 1.0 / e.lambda4
                W[i, j] = e.W
                rc[i, j] = e.rc

        B3 = np.zeros((s, s, s))
        gamma3 = np.zeros((s, s, s))
        r0_3 = np.zeros((s, s, s))
        C3 = np.zeros((s, s, s))
        cos0_3 = np.zeros((s, s, s))
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    e = self._potential_params.entry(ei, ej, ek)
                    B3[i, j, k] = e.B
                    gamma3[i, j, k] = e.gamma
                    r0_3[i, j, k] = e.r0
                    C3[i, j, k] = e.C
                    cos0_3[i, j, k] = e.cos0

        return {
            "H": self._to_backend(H),
            "eta": self._to_backend(eta),
            "qq": self._to_backend(qq),
            "inv_l1": self._to_backend(inv_l1),
            "D": self._to_backend(D),
            "inv_l4": self._to_backend(inv_l4),
            "W": self._to_backend(W),
            "rc": self._to_backend(rc),
            "B3": self._to_backend(B3),
            "gamma3": self._to_backend(gamma3),
            "r0_3": self._to_backend(r0_3),
            "C3": self._to_backend(C3),
            "cos0_3": self._to_backend(cos0_3),
        }

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        out = self._tables_for_symbols(self._symbols(elements))
        self._param_cache[key] = out
        return out

    def _vashishta_terms(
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

        rc = params["rc"][si, sj]
        inside2 = view.valid(do("logical_and", view.r < rc, view.r > 0.0))
        r_safe = do("where", inside2, view.r, 1.0)
        rc_safe = do("where", rc > 0.0, rc, 1.0)

        H = params["H"][si, sj]
        eta = params["eta"][si, sj]
        qq = params["qq"][si, sj]
        inv_l1 = params["inv_l1"][si, sj]
        D = params["D"][si, sj]
        inv_l4 = params["inv_l4"][si, sj]
        W = params["W"][si, sj]

        u_r, du_r = _raw_pair(
            r_safe,
            H,
            eta,
            qq,
            inv_l1,
            D,
            inv_l4,
            W,
            with_derivative=with_derivatives,
        )
        rc_grid = params["rc"]
        rc_grid_safe = do("where", rc_grid > 0.0, rc_grid, 1.0)
        u_rc_grid, du_rc_grid = _raw_pair(
            rc_grid_safe,
            params["H"],
            params["eta"],
            params["qq"],
            params["inv_l1"],
            params["D"],
            params["inv_l4"],
            params["W"],
        )
        u_rc = u_rc_grid[si, sj]
        du_rc = du_rc_grid[si, sj]

        phi2 = do(
            "where", inside2, u_r - u_rc - (r_safe - rc_safe) * du_rc, 0.0
        )
        energies = 0.5 * view.to_atoms(phi2)

        pair_coeff = None
        if with_derivatives:
            pair_coeff = do("where", inside2, (du_r - du_rc) / r_safe, 0.0)

        triplets = nbrs.triplets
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

        B3 = params["B3"][sc, sf, ss]
        r0 = params["r0_3"][sc, sf, ss]

        in_ij = do("logical_and", r_ij < r0 - 1e-12, r_ij > 0.0)
        in_ik = do("logical_and", r_ik < r0 - 1e-12, r_ik > 0.0)
        inside3 = do("logical_and", do("logical_and", in_ij, in_ik), B3 != 0.0)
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
            B3 = B3[active]
            r0 = r0[active]
            inside3 = inside3[active]

        vec_ij = view.vectors[e_ij]
        vec_ik = view.vectors[e_ik]
        gamma = params["gamma3"][sc, sf, ss]
        C3 = params["C3"][sc, sf, ss]
        cos0 = params["cos0_3"][sc, sf, ss]

        rij_s = do("where", inside3, r_ij, 1.0)
        rik_s = do("where", inside3, r_ik, 1.0)
        dij = do("where", inside3, r_ij - r0, -1.0)
        dik = do("where", inside3, r_ik - r0, -1.0)
        inv_dij = 1.0 / dij
        inv_dik = 1.0 / dik

        exp3 = do(
            "where", inside3, do("exp", gamma * (inv_dij + inv_dik)), 0.0
        )
        inv_rij = 1.0 / rij_s
        inv_rik = 1.0 / rik_s
        u_ij = vec_ij * inv_rij[:, None]
        u_ik = vec_ik * inv_rik[:, None]
        cos_t = do("sum", u_ij * u_ik, axis=-1)
        dcos = cos_t - cos0
        dcos2 = dcos * dcos
        denom_c = 1.0 + C3 * dcos2
        ang = dcos2 / denom_c
        h3 = do("where", inside3, B3 * ang * exp3, 0.0)
        energies = energies + segment_sum(h3, center, n_atoms)

        if not with_derivatives:
            return energies, view, pair_coeff, None, None

        dh_drij = -h3 * gamma * (inv_dij * inv_dij)
        dh_drik = -h3 * gamma * (inv_dik * inv_dik)
        dh_dcos = do(
            "where",
            inside3,
            B3 * (2.0 * dcos / (denom_c * denom_c)) * exp3,
            0.0,
        )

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
        energies, _, _, _, _ = self._vashishta_terms(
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
        energies, view, pair_coeff, f3, v3_atom = self._vashishta_terms(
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
