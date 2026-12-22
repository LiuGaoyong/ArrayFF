"""Kolmogorov-Crespi (KC) interlayer potential for 2D layered materials.

Matches LAMMPS ``pair_style kolmogorov/crespi/full`` (``mode="full"``) and
``kolmogorov/crespi/z`` (``mode="z"``).
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.interlayer import MEV_TO_EV, KCParameters, read_kc
from arrayff.models.interlayer._base import _InterlayerPotential
from arrayff.models.interlayer.normals import (
    compute_normals,
    normals_backward,
    taper_terms,
)
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import half_edge_table, pair_view

__all__ = ["KolmogorovCrespi"]


def _kc_half_table(system: System, pairs: Any, is_sym: bool) -> Any:
    if (
        not is_sym
        or type(system.positions) is not np.ndarray
        or system.positions.dtype != np.float64
    ):
        return None
    return half_edge_table(pairs)


class KolmogorovCrespi(_InterlayerPotential):
    """Kolmogorov-Crespi registry-dependent interlayer potential.

    Parameters
    ----------
    potential:
        Path or bundled name under ``arrayff.data/interlayer/``
        (e.g. ``"CC.KC-full"``, ``"CC.KC"``).
    cutoff:
        Global interlayer cutoff radius (Angstrom, default ``14.0``).
    mode:
        ``"full"`` computes local layer normals from up to 3 intralayer
        neighbours (matching ``kolmogorov/crespi/full``); ``"z"`` fixes
        normals along the ``z`` axis (matching ``kolmogorov/crespi/z``).
    taper:
        Apply the 7th-order LAMMPS taper function (default ``True`` for
        ``mode="full"``, ``False`` for ``mode="z"``).
    layers:
        Optional explicit integer layer ID per atom; otherwise inferred from
        ``atoms.arrays["mol-id"]`` / ``"layer"`` or intralayer connectivity.
    """

    name = "kc"

    def __init__(
        self,
        potential: str | pathlib.Path | KCParameters = "CC.KC-full",
        cutoff: float = 14.0,
        *,
        mode: str = "full",
        taper: bool | None = None,
        layers: Sequence[int] | np.ndarray | None = None,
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
        if mode not in ("full", "z"):
            raise ValueError(f"KC mode must be 'full' or 'z', got {mode!r}")
        params = (
            potential
            if isinstance(potential, KCParameters)
            else read_kc(resolve_potential(potential, self.data_subdir))
        )
        self.mode = mode
        self._needs_normals = mode == "full"
        super().__init__(
            params,
            cutoff,
            taper=(mode == "full") if taper is None else bool(taper),
            layers=layers,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            element_map=element_map,
        )

    @property
    def potential_params(self) -> KCParameters:
        return self._potential_params

    @property
    def parameters(self) -> KCParameters:
        return self._potential_params

    def _extra_table_options(self) -> tuple[Any, ...]:
        return (self.mode,)

    def _tables_for_symbols(self, syms: Sequence[str]) -> dict[str, Any]:
        s = len(syms)
        z0 = np.ones((s, s))
        C0 = np.zeros((s, s))
        C2 = np.zeros((s, s))
        C4 = np.zeros((s, s))
        C = np.zeros((s, s))
        delta = np.ones((s, s))
        lam = np.zeros((s, s))
        A = np.zeros((s, s))
        S = np.ones((s, s))

        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                e = self._potential_params.entry(ei, ej)
                z0[i, j] = e.z0
                C0[i, j] = e.C0 * MEV_TO_EV
                C2[i, j] = e.C2 * MEV_TO_EV
                C4[i, j] = e.C4 * MEV_TO_EV
                C[i, j] = e.C * MEV_TO_EV
                delta[i, j] = e.delta
                lam[i, j] = e.lam
                A[i, j] = e.A * MEV_TO_EV
                S[i, j] = e.S

        is_sym = all(
            np.allclose(arr, arr.T, rtol=0.0, atol=0.0)
            for arr in (z0, C0, C2, C4, C, delta, lam, A, S)
        )
        return {
            "z0": self._to_backend(z0),
            "C0": self._to_backend(C0),
            "C2": self._to_backend(C2),
            "C4": self._to_backend(C4),
            "C": self._to_backend(C),
            "delta": self._to_backend(delta),
            "lam": self._to_backend(lam),
            "A": self._to_backend(A),
            "S": self._to_backend(S),
            "is_sym": is_sym,
        }

    def _kc_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
        with_stress: bool = True,
    ) -> tuple[Any, Any, Any, Any]:
        from arrayff.neighbors._table import NeighborEdgeList

        species = system.species
        extras = nbrs.extras if isinstance(nbrs.extras, dict) else {}
        has_inter = "inter_pairs" in extras or "inter_pairs" in params
        inter_pairs = extras.get(
            "inter_pairs", params.get("inter_pairs", nbrs.pairs)
        )
        normal_pairs = extras.get(
            "normal_pairs", params.get("normal_pairs", nbrs.pairs)
        )
        half_tbl = _kc_half_table(
            system, inter_pairs, bool(params.get("is_sym", False))
        )
        is_half = half_tbl is not None
        use_pairs = half_tbl if is_half else inter_pairs
        view = pair_view(system, use_pairs)
        n_atoms = int(system.positions.shape[0])
        assert isinstance(use_pairs, NeighborEdgeList)
        src = use_pairs.source
        tgt = use_pairs.target
        si = species[src]
        sj = species[tgt]

        if has_inter:
            inside = view.valid(
                do("logical_and", view.r < self.cutoff, view.r > 0.0)
            )
        else:
            layers = extras.get("layers", params["layers"])
            inter = layers[src] != layers[tgt]
            inside = view.valid(
                do(
                    "logical_and",
                    inter,
                    do("logical_and", view.r < self.cutoff, view.r > 0.0),
                )
            )
        r_safe = do("where", inside, view.r, self.cutoff)
        inv_r = 1.0 / r_safe
        vec = view.vectors  # r_j - r_i

        if self.mode == "full":
            normal_vec = (
                pair_view(system, normal_pairs).vectors
                if normal_pairs is not use_pairs
                else vec
            )
            nb_edges = extras.get("nb_edges", params.get("nb_edges"))
            nb_count = extras.get("nb_count", params.get("nb_count"))
            normals, n_cache = compute_normals(
                normal_vec,
                nb_edges,
                nb_count,
                with_cache=with_derivatives,
            )
        else:
            z_base = do("zeros", (n_atoms, 3), like=vec)
            normals = do(
                "stack",
                [z_base[:, 0], z_base[:, 1], z_base[:, 2] + 1.0],
                axis=-1,
            )
            n_cache = None

        active = active_indices(inside)
        if active is not None:
            if len(active) == 0:
                zeros_e = do("zeros", (n_atoms,), like=view.r)
                zeros_f = (
                    do("zeros", (n_atoms, 3), like=view.r)
                    if with_derivatives
                    else None
                )
                zeros_v = (
                    do("zeros", (system.n_graphs, 3, 3), like=view.r)
                    if with_derivatives and with_stress
                    else None
                )
                return zeros_e, zeros_f, zeros_v, view
            src = src[active]
            tgt = tgt[active]
            si = si[active]
            sj = sj[active]
            r_safe = r_safe[active]
            inv_r = inv_r[active]
            vec = vec[active]
            inside = inside[active]

        n_i = normals[src]
        n_j = normals[tgt]
        dot_i = do("sum", vec * n_i, axis=-1)
        dot_j = do("sum", vec * n_j, axis=-1)
        r2 = r_safe * r_safe
        rho2_i = do("where", inside, r2 - dot_i * dot_i, 0.0)
        rho2_j = do("where", inside, r2 - dot_j * dot_j, 0.0)
        rho2_i = do("where", rho2_i > 0.0, rho2_i, rho2_i * 0.0)
        rho2_j = do("where", rho2_j > 0.0, rho2_j, rho2_j * 0.0)

        if int(params["z0"].shape[0]) == 1:
            z0 = params["z0"][0, 0]
            C0 = params["C0"][0, 0]
            C2 = params["C2"][0, 0]
            C4 = params["C4"][0, 0]
            C_val = params["C"][0, 0]
            delta = params["delta"][0, 0]
            lam = params["lam"][0, 0]
            A = params["A"][0, 0]
            S = params["S"][0, 0]
        else:
            z0 = params["z0"][si, sj]
            C0 = params["C0"][si, sj]
            C2 = params["C2"][si, sj]
            C4 = params["C4"][si, sj]
            C_val = params["C"][si, sj]
            delta = params["delta"][si, sj]
            lam = params["lam"][si, sj]
            A = params["A"][si, sj]
            S = params["S"][si, sj]

        inv_d2 = 1.0 / (delta * delta)
        xi = rho2_i * inv_d2
        xj = rho2_j * inv_d2
        ex_i = do("exp", -xi)
        ex_j = do("exp", -xj)
        poly_i = C0 + C2 * xi + C4 * (xi * xi)
        poly_j = C0 + C2 * xj + C4 * (xj * xj)
        fi = ex_i * poly_i
        fj = ex_j * poly_j

        exp_r = do("exp", -lam * (r_safe - z0))
        rep = exp_r * (C_val + fi + fj)
        zr = z0 * inv_r
        zr2 = zr * zr
        zr6 = zr2 * zr2 * zr2
        att = -A * zr6
        v_raw = S * (rep + att)

        if self.taper:
            tap, dtap = taper_terms(r_safe, self.cutoff, with_derivatives)
        else:
            tap = r_safe * 0.0 + 1.0
            dtap = r_safe * 0.0
            if self.mode == "z":
                # LAMMPS ``pair_style kolmogorov/crespi/z`` shifts the r^-6
                # attractive energy by ``-S * A * (z0 / rc)^6``.
                zrc = z0 / self.cutoff
                zrc2 = zrc * zrc
                v_raw = v_raw + S * A * (zrc2 * zrc2 * zrc2)

        v_pair = do("where", inside, tap * v_raw, 0.0)
        if is_half:
            half_e = 0.5 * v_pair
            energies = segment_sum(half_e, src, n_atoms) + segment_sum(
                half_e, tgt, n_atoms
            )
        else:
            energies = 0.5 * segment_sum(v_pair, src, n_atoms)
        if not with_derivatives:
            return energies, None, None, view

        # Differentiate w.r.t. r, rho2_i, rho2_j (factor 1.0 on half-edges,
        # 0.5 on full directed edges).
        dfi_drho2 = (
            ex_i * ((C2 - C0) + (2.0 * C4 - C2) * xi - C4 * xi * xi) * inv_d2
        )
        dfj_drho2 = (
            ex_j * ((C2 - C0) + (2.0 * C4 - C2) * xj - C4 * xj * xj) * inv_d2
        )

        w_pair = 1.0 if is_half else 0.5
        dv_dr = S * (-lam * rep + 6.0 * A * zr6 * inv_r)
        dE_dr = w_pair * (dtap * v_raw + tap * dv_dr)
        w_rho_i = w_pair * tap * S * exp_r * dfi_drho2
        w_rho_j = w_pair * tap * S * exp_r * dfj_drho2

        # d(rho2_i)/d(vec) = 2*(vec - dot_i * n_i)
        # d(rho2_i)/d(n_i) = -2*dot_i * vec
        g_vec = (
            (dE_dr * inv_r + 2.0 * (w_rho_i + w_rho_j))[:, None] * vec
            - (2.0 * w_rho_i * dot_i)[:, None] * n_i
            - (2.0 * w_rho_j * dot_j)[:, None] * n_j
        )
        g_vec = do("where", inside[:, None], g_vec, 0.0)

        forces = segment_sum(g_vec, src, n_atoms) - segment_sum(
            g_vec, tgt, n_atoms
        )
        virial = None
        if with_stress:
            if system.n_graphs == 1:
                virial = do(
                    "reshape", do("einsum", "ei,ej->ij", vec, g_vec), (1, 3, 3)
                )
            else:
                virial = graph_sum(
                    segment_sum(
                        vec[:, :, None] * g_vec[:, None, :], src, n_atoms
                    ),
                    system,
                )

        if self.mode == "full" and n_cache is not None:
            gn_i = do(
                "where",
                inside[:, None],
                (-2.0 * w_rho_i * dot_i)[:, None] * vec,
                0.0,
            )
            gn_j = do(
                "where",
                inside[:, None],
                (-2.0 * w_rho_j * dot_j)[:, None] * vec,
                0.0,
            )
            g_n = segment_sum(gn_i, src, n_atoms) + segment_sum(
                gn_j, tgt, n_atoms
            )
            nb_atoms = extras.get("nb_atoms", params.get("nb_atoms"))
            f_n, v_n = normals_backward(
                g_n,
                n_cache,
                nb_atoms,
                n_atoms,
                with_stress=with_stress,
            )
            forces = forces + f_n
            if with_stress and virial is not None and v_n is not None:
                virial = virial + (
                    do("reshape", do("sum", v_n, axis=0), (1, 3, 3))
                    if system.n_graphs == 1
                    else graph_sum(v_n, system)
                )

        return energies, forces, virial, view

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _, _ = self._kc_terms(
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
        energies, forces, virial_atom, _ = self._kc_terms(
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
            virial = 0.5 * (
                virial_atom + do("swapaxes", virial_atom, -1, -2)
            )
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
