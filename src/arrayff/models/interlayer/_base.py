"""Shared base class for 2D interlayer potentials (KC and ILP)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from ase import Atoms

from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.models.base import Capabilities, Potential
from arrayff.models.interlayer.normals import (
    build_intralayer_hex_neighbors,
    build_intralayer_triples,
    infer_layers,
    infer_tmd_sublayers,
)
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["_InterlayerPotential"]


class _InterlayerPotential(Potential[dict[str, Any]]):
    """Common neighbor, layer-topology, and parameter scaffolding for KC/ILP."""

    data_subdir: ClassVar[str] = "interlayer"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=False,
    )
    _needs_normals: bool = True
    _use_tmd_normals: bool = False

    def __init__(
        self,
        potential_params: Any,
        cutoff: float,
        *,
        taper: bool,
        layers: Sequence[int] | np.ndarray | None,
        sublayers: Sequence[int] | np.ndarray | None = None,
        backend: str,
        dtype: Any,
        device: Any,
        max_neighbors: int | None,
        builder: str,
        skin: float,
        jit: bool | None,
        method: str,
        element_map: Mapping[int | str, int | str] | None,
    ) -> None:
        self._potential_params = potential_params
        self.taper = bool(taper)
        self.explicit_layers = (
            None if layers is None else np.asarray(layers, dtype=np.int64)
        )
        self.explicit_sublayers = (
            None if sublayers is None else np.asarray(sublayers, dtype=np.int64)
        )
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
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
        return self._map_symbols(elements)

    def _rcut_normal_matrix(self, elements: np.ndarray) -> np.ndarray:
        syms = self._symbols(elements)
        s = len(syms)
        rcut_n = np.full((s, s), 2.0)
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                rcut_n[i, j] = self._potential_params.entry(ei, ej).rcut
        return rcut_n

    def _tables_for_symbols(self, syms: Sequence[str]) -> dict[str, Any]:
        raise NotImplementedError

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        out = self._tables_for_symbols(self._symbols(elements))
        self._param_cache[key] = out
        return out

    def _extra_table_options(self) -> tuple[Any, ...]:
        return ()

    def _table(self, atoms: Atoms) -> Neighbors:
        from arrayff.neighbors._table import NeighborEdgeList

        def build(cutoff: float) -> Neighbors:
            pairs = self._build_table(atoms, cutoff)
            pairs_np = pairs.to_backend("numpy")
            assert isinstance(pairs_np, NeighborEdgeList)
            sys_np = System.from_atoms(atoms)
            view_np = pair_view(sys_np, pairs_np)
            src = np.asarray(pairs_np.source, dtype=np.int64)
            tgt = np.asarray(pairs_np.target, dtype=np.int64)
            dist = np.asarray(view_np.r, dtype=float)
            rcut_mat = self._rcut_normal_matrix(sys_np.elements)
            rcut_e = rcut_mat[sys_np.species[src], sys_np.species[tgt]]
            layers = infer_layers(
                atoms,
                src,
                tgt,
                dist,
                rcut_e,
                self.explicit_layers,
                covalent=self._use_tmd_normals,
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
            topo: dict[str, Any] = {"inter_pairs": inter_pairs}
            if self._needs_normals and self._use_tmd_normals:
                vecs_np = np.asarray(view_np.vectors, dtype=float)
                sublayers = infer_tmd_sublayers(
                    atoms,
                    src,
                    tgt,
                    vecs_np,
                    dist,
                    layers,
                    rcut_e,
                    self.explicit_sublayers,
                )
                edge_a, edge_b, atom_a, atom_b, pair_mask = (
                    build_intralayer_hex_neighbors(
                        len(atoms),
                        src,
                        tgt,
                        vecs_np,
                        dist,
                        layers,
                        sublayers,
                        rcut_e,
                    )
                )
                if len(src) > 0:
                    stacked = np.concatenate(
                        [edge_a.ravel(), edge_b.ravel()]
                    )
                    used_e, inv_e = np.unique(stacked, return_inverse=True)
                    normal_pairs = NeighborEdgeList(
                        source=src[used_e],
                        target=tgt[used_e],
                        shift_x=sx[used_e],
                        shift_y=sy[used_e],
                        shift_z=sz[used_e],
                    ).to_backend(self.backend, device=self.device)
                    half_n = edge_a.size
                    remapped_a = inv_e[:half_n].reshape(edge_a.shape).astype(
                        np.int64
                    )
                    remapped_b = inv_e[half_n:].reshape(edge_b.shape).astype(
                        np.int64
                    )
                else:
                    normal_pairs = inter_pairs
                    remapped_a = edge_a
                    remapped_b = edge_b
                topo["nb_edge_a"] = self._to_backend(remapped_a)
                topo["nb_edge_b"] = self._to_backend(remapped_b)
                topo["nb_atom_a"] = self._to_backend(atom_a)
                topo["nb_atom_b"] = self._to_backend(atom_b)
                topo["nb_pair_mask"] = self._to_backend(pair_mask)
                topo["normal_pairs"] = normal_pairs
            elif self._needs_normals:
                edge_idx, nb_atoms, nb_count = build_intralayer_triples(
                    len(atoms), src, tgt, dist, layers, rcut_e
                )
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
                topo["nb_edges"] = self._to_backend(remapped_nb)
                topo["nb_atoms"] = self._to_backend(nb_atoms)
                topo["nb_count"] = self._to_backend(nb_count)
                topo["normal_pairs"] = normal_pairs
            return Neighbors(pairs=pairs, extras=topo)

        layer_sig: tuple[Any, ...] = (atoms.numbers.tobytes(),)
        if self.explicit_layers is not None:
            layer_sig += ("explicit", self.explicit_layers.tobytes())
        else:
            for lkey in ("mol-id", "layer", "mol_id"):
                if lkey in atoms.arrays:
                    arr = np.asarray(atoms.arrays[lkey], dtype=np.int64)
                    layer_sig += (lkey, arr.tobytes())
                    break
        if self._use_tmd_normals:
            if self.explicit_sublayers is not None:
                layer_sig += (
                    "explicit_sublayer",
                    self.explicit_sublayers.tobytes(),
                )
            elif "sublayer" in atoms.arrays:
                sub_arr = np.asarray(atoms.arrays["sublayer"], dtype=np.int64)
                layer_sig += ("sublayer", sub_arr.tobytes())

        return self._neighbors.get(
            atoms,
            self._cutoff_for(atoms),
            build,
            self._table_options() + self._extra_table_options() + layer_sig,
        )
