"""Interlayer Potential (ILP) for 2D layered materials (graphene, h-BN, TMDs).

Matches LAMMPS ``pair_style ilp/graphene/hbn``.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.interlayer import MEV_TO_EV, ILPParameters, read_ilp
from arrayff.models.base import Capabilities, Potential
from arrayff.models.interlayer.normals import (
    build_intralayer_triples,
    compute_normals,
    infer_layers,
    normals_backward,
    taper_terms,
)
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["ILP"]


def _active_indices(mask: Any) -> np.ndarray | None:
    """Return active edge indices on eager NumPy; ``None`` under tracing."""
    if type(mask) is np.ndarray:
        return np.flatnonzero(mask)
    return None


class ILP(Potential[dict[str, Any]]):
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
        ``atoms.arrays["mol-id"]`` / ``"layer"`` or intralayer connectivity.
    """

    name = "ilp"
    data_subdir: ClassVar[str] = "interlayer"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=False,
    )

    def __init__(
        self,
        potential: str | pathlib.Path | ILPParameters = "BNCH.ILP",
        cutoff: float = 16.0,
        *,
        taper: bool = True,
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
        if isinstance(potential, ILPParameters):
            self.parameters = potential
        else:
            self.parameters = read_ilp(
                resolve_potential(potential, self.data_subdir)
            )
        self.taper = bool(taper)
        self.explicit_layers = (
            None if layers is None else np.asarray(layers, dtype=np.int64)
        )
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self._topo_version: int = -1
        self._topo_cache: dict[str, Any] | None = None
        super().__init__(
            float(cutoff),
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

    def _batch_context(self, atoms_list: Sequence[Atoms]):
        raise ScopeError(
            f"{type(self).__name__} evaluates one structure at a time"
        )

    def _symbols(self, elements: np.ndarray) -> list[str]:
        mapped = self._map_elements(elements)
        return [chemical_symbols[int(z)] for z in mapped]

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        syms = self._symbols(elements)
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
        rcut_n = np.full((s, s), 2.0)

        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                e = self.parameters.entry(ei, ej)
                beta[i, j] = e.beta
                alpha[i, j] = e.alpha
                delta[i, j] = e.delta
                eps[i, j] = e.epsilon * MEV_TO_EV
                C_val[i, j] = e.C * MEV_TO_EV
                d_val[i, j] = e.d
                sr_reff[i, j] = e.sR * e.reff
                C6[i, j] = e.C6 * MEV_TO_EV
                S[i, j] = e.S
                rcut_n[i, j] = e.rcut

        out = {
            "beta": self._to_backend(beta),
            "alpha": self._to_backend(alpha),
            "delta": self._to_backend(delta),
            "eps": self._to_backend(eps),
            "C": self._to_backend(C_val),
            "d": self._to_backend(d_val),
            "sr_reff": self._to_backend(sr_reff),
            "C6": self._to_backend(C6),
            "S": self._to_backend(S),
            "_rcut_normal_np": rcut_n,
        }
        self._param_cache[key] = out
        return out

    def _context(
        self, atoms: Atoms
    ) -> tuple[System, Neighbors, dict[str, Any]]:
        system, nbrs, params = super()._context(atoms)
        ver = self._neighbors.version
        if self._topo_cache is None or self._topo_version != ver:
            from arrayff.neighbors._table import NeighborEdgeList

            pairs_np = nbrs.pairs.to_backend("numpy")
            assert isinstance(pairs_np, NeighborEdgeList)
            sys_np = System.from_atoms(atoms)
            view_np = pair_view(sys_np, pairs_np)
            src = np.asarray(pairs_np.source, dtype=np.int64)
            tgt = np.asarray(pairs_np.target, dtype=np.int64)
            dist = np.asarray(view_np.r, dtype=float)
            rcut_mat = params["_rcut_normal_np"]
            rcut_e = rcut_mat[sys_np.species[src], sys_np.species[tgt]]
            layers = infer_layers(
                atoms, src, tgt, dist, rcut_e, self.explicit_layers
            )
            edge_idx, nb_atoms, nb_count = build_intralayer_triples(
                len(atoms), src, tgt, dist, layers, rcut_e
            )
            sx = np.asarray(pairs_np.shift_x, dtype=np.int64)
            sy = np.asarray(pairs_np.shift_y, dtype=np.int64)
            sz = np.asarray(pairs_np.shift_z, dtype=np.int64)
            inter_idx = np.flatnonzero(layers[src] != layers[tgt])
            inter_pairs = NeighborEdgeList(
                source=src[inter_idx],
                target=tgt[inter_idx],
                shift_x=sx[inter_idx],
                shift_y=sy[inter_idx],
                shift_z=sz[inter_idx],
            ).to_backend(self.backend, device=self.device)
            # Compact intralayer edges to only the ~3N edges used by normals.
            if len(src) > 0:
                used_e, inv_e = np.unique(edge_idx, return_inverse=True)
                normal_pairs = NeighborEdgeList(
                    source=src[used_e],
                    target=tgt[used_e],
                    shift_x=sx[used_e],
                    shift_y=sy[used_e],
                    shift_z=sz[used_e],
                ).to_backend(self.backend, device=self.device)
                remapped_nb = inv_e.reshape(edge_idx.shape).astype(np.int64)
            else:
                normal_pairs = inter_pairs
                remapped_nb = edge_idx
            self._topo_cache = {
                "layers": self._to_backend(layers),
                "nb_edges": self._to_backend(remapped_nb),
                "nb_atoms": self._to_backend(nb_atoms),
                "nb_count": self._to_backend(nb_count),
                "inter_pairs": inter_pairs,
                "normal_pairs": normal_pairs,
            }
            self._topo_version = ver
        merged = {k: v for k, v in params.items() if k != "_rcut_normal_np"}
        merged.update(self._topo_cache)
        return system, nbrs, merged

    def clear_cache(self) -> None:
        super().clear_cache()
        self._topo_cache = None
        self._topo_version = -1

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
        inter_pairs = params.get("inter_pairs", nbrs.pairs)
        normal_pairs = params.get("normal_pairs", nbrs.pairs)
        view = pair_view(system, inter_pairs)
        n_atoms = int(system.positions.shape[0])
        assert isinstance(inter_pairs, NeighborEdgeList)
        src = inter_pairs.source
        tgt = inter_pairs.target
        si = species[src]
        sj = species[tgt]

        if "inter_pairs" in params:
            inside = view.valid(
                do("logical_and", view.r < self.cutoff, view.r > 0.0)
            )
        else:
            layers = params["layers"]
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
            if normal_pairs is not inter_pairs
            else vec
        )
        normals, n_cache = compute_normals(
            normal_vec,
            params["nb_edges"],
            params["nb_count"],
            with_cache=with_derivatives,
        )
        active = _active_indices(inside)
        if active is not None:
            if len(active) == 0:
                zeros_e = do("zeros", (n_atoms,), like=view.r)
                zeros_f = (
                    do("zeros", (n_atoms, 3), like=view.r)
                    if with_derivatives
                    else None
                )
                zeros_v = (
                    do("zeros", (n_atoms, 3, 3), like=view.r)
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
        energies = 0.5 * segment_sum(v_pair, src, n_atoms)
        if not with_derivatives:
            return energies, None, None, view

        drep_dr = -(alpha / beta) * rep
        dfd_dr = (d_val / sr_reff) * fd * (1.0 - fd)
        datt_dr = -dfd_dr * C6 * inv_r6 + 6.0 * fd * C6 * inv_r6 * inv_r
        dv_dr = S * (drep_dr + datt_dr)

        dE_dr = 0.5 * (dtap * v_raw + tap * dv_dr)
        w_rho_i = -0.5 * tap * S * exp_r * C_val * fi * inv_d2
        w_rho_j = -0.5 * tap * S * exp_r * C_val * fj * inv_d2

        g_vec = (
            (dE_dr * inv_r + 2.0 * (w_rho_i + w_rho_j))[:, None] * vec
            - (2.0 * w_rho_i * dot_i)[:, None] * n_i
            - (2.0 * w_rho_j * dot_j)[:, None] * n_j
        )
        g_vec = do("where", inside[:, None], g_vec, 0.0)

        forces = segment_sum(g_vec, src, n_atoms) - segment_sum(
            g_vec, tgt, n_atoms
        )
        virial_atom = None
        if with_stress:
            virial_atom = segment_sum(
                vec[:, :, None] * g_vec[:, None, :], src, n_atoms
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
            f_n, v_n = normals_backward(
                g_n,
                n_cache,
                params["nb_atoms"],
                n_atoms,
                with_stress=with_stress,
            )
            forces = forces + f_n
            if with_stress and virial_atom is not None and v_n is not None:
                virial_atom = virial_atom + v_n

        return energies, forces, virial_atom, view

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
            virial = graph_sum(virial_atom, system)
            virial = 0.5 * (virial + do("swapaxes", virial, -1, -2))
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
