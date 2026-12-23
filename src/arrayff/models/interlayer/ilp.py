"""Interlayer Potential (ILP) for 2D layered materials (graphene, h-BN, TMDs).

Matches LAMMPS ``pair_style ilp/graphene/hbn`` (3-neighbour mono-atomic
layers) and ``pair_style ilp/tmd`` (6-neighbour same-sublayer normals for
tri-atomic MX2 transition metal dichalcogenides).
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.interlayer import MEV_TO_EV, ILPParameters, read_ilp
from arrayff.models.interlayer._base import _InterlayerPotential
from arrayff.models.interlayer.normals import (
    compute_normals,
    compute_normals_pairs,
    normals_backward,
    normals_backward_pairs,
    taper_terms,
)
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import half_edge_table, pair_view

__all__ = ["ILP"]

_TMD_ELEMENTS = frozenset({"Mo", "W", "S", "Se", "Te"})
_ILP_STYLES = ("auto", "graphene", "tmd")


def _resolve_ilp_style(params: ILPParameters, style: str) -> str:
    key = str(style).strip().lower()
    if key not in _ILP_STYLES:
        raise ValueError(
            f"Unknown ILP style {style!r}; expected one of {_ILP_STYLES}"
        )
    if key != "auto":
        return key
    if set(params.elements) & _TMD_ELEMENTS:
        return "tmd"
    if params.entries and all(e.rcut >= 3.0 for e in params.entries.values()):
        return "tmd"
    return "graphene"


def _ilp_half_table(system: System, pairs: Any, is_sym: bool) -> Any:
    if (
        not is_sym
        or type(system.positions) is not np.ndarray
        or system.positions.dtype != np.float64
    ):
        return None
    return half_edge_table(pairs)


class ILP(_InterlayerPotential):
    """Anisotropic Interlayer Potential (ILP) read from a LAMMPS ``.ILP`` file.

    Parameters
    ----------
    potential:
        Path or bundled name under ``arrayff.data/interlayer/``
        (e.g. ``"BNCH.ILP"``, ``"MoS2.ILP"``, ``"TMD.ILP"``).
    cutoff:
        Global interlayer cutoff radius (Angstrom, default ``16.0``).
    taper:
        Apply the 7th-order LAMMPS taper function (default ``True``).
    layers:
        Optional explicit integer layer ID per atom; otherwise inferred from
        ``atoms.arrays["mol-id"]`` / ``"layer"`` / ``"mol_id"`` or intralayer
        connectivity.
    style:
        Normal-vector convention: ``"auto"`` (default; selects ``"tmd"`` for
        TMD files such as ``MoS2.ILP`` / ``TMD.ILP`` and ``"graphene"`` for
        graphene / h-BN files), ``"graphene"`` (``ilp/graphene/hbn``), or
        ``"tmd"`` (``ilp/tmd`` 6-neighbour sublayer normals).
    sublayers:
        Optional explicit integer sublayer ID per atom for ``style="tmd"``;
        otherwise read from ``atoms.arrays["sublayer"]`` or inferred from 3D
        tri-atomic MX2 geometry.
    """

    name = "ilp"

    def __init__(
        self,
        potential: str | pathlib.Path | ILPParameters = "BNCH.ILP",
        cutoff: float = 16.0,
        *,
        taper: bool = True,
        layers: Sequence[int] | np.ndarray | None = None,
        style: str = "auto",
        sublayers: Sequence[int] | np.ndarray | None = None,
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
        params = (
            potential
            if isinstance(potential, ILPParameters)
            else read_ilp(resolve_potential(potential, self.data_subdir))
        )
        self.style = _resolve_ilp_style(params, style)
        self._use_tmd_normals = self.style == "tmd"
        super().__init__(
            params,
            cutoff,
            taper=taper,
            layers=layers,
            sublayers=sublayers,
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

    def _extra_table_options(self) -> tuple[Any, ...]:
        return (self.style,)

    @property
    def potential_params(self) -> ILPParameters:
        return self._potential_params

    @property
    def parameters(self) -> ILPParameters:
        return self._potential_params

    def _tables_for_symbols(self, syms: Sequence[str]) -> dict[str, Any]:
        s = len(syms)
        beta = np.ones((s, s))
        alpha = np.zeros((s, s))
        delta = np.ones((s, s))
        eps = np.zeros((s, s))
        C_val = np.zeros((s, s))
        d_val = np.ones((s, s))
        sr_reff = np.ones((s, s))
        C6 = np.zeros((s, s))
        S = np.ones((s, s))

        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                e = self._potential_params.entry(ei, ej)
                beta[i, j] = e.beta
                alpha[i, j] = e.alpha
                delta[i, j] = e.delta
                eps[i, j] = e.epsilon * MEV_TO_EV
                C_val[i, j] = e.C * MEV_TO_EV
                d_val[i, j] = e.d
                sr_reff[i, j] = e.sR * e.reff
                C6[i, j] = e.C6 * MEV_TO_EV
                S[i, j] = e.S

        is_sym = all(
            np.allclose(arr, arr.T, rtol=0.0, atol=0.0)
            for arr in (beta, alpha, delta, eps, C_val, d_val, sr_reff, C6, S)
        )
        return {
            "beta": self._to_backend(beta),
            "alpha": self._to_backend(alpha),
            "delta": self._to_backend(delta),
            "eps": self._to_backend(eps),
            "C": self._to_backend(C_val),
            "d": self._to_backend(d_val),
            "sr_reff": self._to_backend(sr_reff),
            "C6": self._to_backend(C6),
            "S": self._to_backend(S),
            "is_sym": is_sym,
        }

    def _ilp_terms(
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
        half_tbl = _ilp_half_table(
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
        vec = view.vectors

        normal_vec = (
            pair_view(system, normal_pairs).vectors
            if normal_pairs is not use_pairs
            else vec
        )
        use_pair_normals = "nb_pair_mask" in extras or "nb_pair_mask" in params
        if use_pair_normals:
            nb_edge_a = extras.get("nb_edge_a", params.get("nb_edge_a"))
            nb_edge_b = extras.get("nb_edge_b", params.get("nb_edge_b"))
            nb_pair_mask = extras.get(
                "nb_pair_mask", params.get("nb_pair_mask")
            )
            normals, n_cache = compute_normals_pairs(
                normal_vec,
                nb_edge_a,
                nb_edge_b,
                nb_pair_mask,
                with_cache=with_derivatives,
            )
        else:
            nb_edges = extras.get("nb_edges", params.get("nb_edges"))
            nb_count = extras.get("nb_count", params.get("nb_count"))
            normals, n_cache = compute_normals(
                normal_vec,
                nb_edges,
                nb_count,
                with_cache=with_derivatives,
            )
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

        if int(params["beta"].shape[0]) == 1:
            beta = params["beta"][0, 0]
            alpha = params["alpha"][0, 0]
            delta = params["delta"][0, 0]
            eps = params["eps"][0, 0]
            C_val = params["C"][0, 0]
            d_val = params["d"][0, 0]
            sr_reff = params["sr_reff"][0, 0]
            C6 = params["C6"][0, 0]
            S = params["S"][0, 0]
        else:
            beta = params["beta"][si, sj]
            alpha = params["alpha"][si, sj]
            delta = params["delta"][si, sj]
            eps = params["eps"][si, sj]
            C_val = params["C"][si, sj]
            d_val = params["d"][si, sj]
            sr_reff = params["sr_reff"][si, sj]
            C6 = params["C6"][si, sj]
            S = params["S"][si, sj]

        inv_d2 = 1.0 / (delta * delta)
        fi = do("exp", -rho2_i * inv_d2)
        fj = do("exp", -rho2_j * inv_d2)
        exp_r = do("exp", alpha * (1.0 - r_safe / beta))
        rep = exp_r * (eps + C_val * (fi + fj))

        # Fermi-Dirac damped r^-6 attraction
        arg = -d_val * (r_safe / sr_reff - 1.0)
        arg_c = do(
            "where",
            arg > 100.0,
            arg * 0.0 + 100.0,
            do("where", arg < -100.0, arg * 0.0 - 100.0, arg),
        )
        exp_fd = do("exp", arg_c)
        fd = 1.0 / (1.0 + exp_fd)
        inv_r2 = inv_r * inv_r
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        att = -fd * C6 * inv_r6

        v_raw = S * (rep + att)
        if self.taper:
            tap, dtap = taper_terms(r_safe, self.cutoff, with_derivatives)
        else:
            tap = r_safe * 0.0 + 1.0
            dtap = r_safe * 0.0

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

        w_pair = 1.0 if is_half else 0.5
        drep_dr = -(alpha / beta) * rep
        dfd_dr = (d_val / sr_reff) * fd * (1.0 - fd)
        datt_dr = -dfd_dr * C6 * inv_r6 + 6.0 * fd * C6 * inv_r6 * inv_r
        dv_dr = S * (drep_dr + datt_dr)

        dE_dr = w_pair * (dtap * v_raw + tap * dv_dr)
        w_rho_i = -w_pair * tap * S * exp_r * C_val * fi * inv_d2
        w_rho_j = -w_pair * tap * S * exp_r * C_val * fj * inv_d2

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

        if n_cache is not None:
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
            if use_pair_normals:
                nb_atom_a = extras.get("nb_atom_a", params.get("nb_atom_a"))
                nb_atom_b = extras.get("nb_atom_b", params.get("nb_atom_b"))
                f_n, v_n = normals_backward_pairs(
                    g_n,
                    n_cache,
                    nb_atom_a,
                    nb_atom_b,
                    n_atoms,
                    with_stress=with_stress,
                )
            else:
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
        energies, _, _, _ = self._ilp_terms(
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
        energies, forces, virial_atom, _ = self._ilp_terms(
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
