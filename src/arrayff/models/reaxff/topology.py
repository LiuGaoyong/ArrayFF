"""Bonded topology of a ReaxFF structure (built in numpy).

ReaxFF bonds are pairs whose uncorrected bond order reaches ``bo_cut``;
angles, torsions and hydrogen bonds are built on top of them.  All tables
store indices, so geometry and bond orders stay differentiable inside the
kernels.  The tables depend on the species (which element combinations have
parameters) and are rebuilt with the neighbour list.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Any

import numpy as np

from arrayff.core.dispatch import to_backend
from arrayff.neighbors._manybody import (
    QuadrupletList,
    TripletList,
    build_quadruplets,
    triplets_from_edges,
)

__all__ = ["ReaxFFTopology", "build_topology"]


@dc.dataclass(frozen=True)
class ReaxFFTopology:
    """Index tables of a ReaxFF structure.

    Attributes
    ----------
    bond_edge, bond_source, bond_target:
        ``(B,)`` pair-list edge and end atoms of every directed bond
        candidate (both directions are present).
    angles:
        Triplets (centre ``j``) whose edges index the bond arrays.
    torsions:
        Quadruplets whose edges index the bond arrays.
    hb_bond, hb_edge:
        Hydrogen bonds: the bond ``H -> donor`` and the pair-list edge
        ``H -> acceptor``.
    """

    bond_edge: Any
    bond_source: Any
    bond_target: Any
    angles: TripletList
    torsions: QuadrupletList
    hb_bond: Any
    hb_edge: Any

    def to_backend(self, backend: str, device: Any = None) -> ReaxFFTopology:
        def move(value: Any) -> Any:
            return to_backend(value, backend, device=device)

        return ReaxFFTopology(
            bond_edge=move(self.bond_edge),
            bond_source=move(self.bond_source),
            bond_target=move(self.bond_target),
            angles=self.angles.to_backend(backend, device),
            torsions=self.torsions.to_backend(backend, device),
            hb_bond=move(self.hb_bond),
            hb_edge=move(self.hb_edge),
        )


def _cross_by_source(
    source_a: np.ndarray, source_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """All ``(a, b)`` position pairs with ``source_a[a] == source_b[b]``."""
    if len(source_a) == 0 or len(source_b) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    size = int(max(source_a.max(), source_b.max())) + 1
    order_b = np.argsort(source_b, kind="stable")
    counts_b = np.bincount(source_b, minlength=size)
    start_b = np.cumsum(counts_b) - counts_b
    repeats = counts_b[source_a]
    a = np.repeat(np.arange(len(source_a)), repeats)
    local = np.arange(len(a)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    b = order_b[start_b[source_a[a]] + local]
    return a, b


def build_topology(
    source: np.ndarray,
    target: np.ndarray,
    shift: np.ndarray,
    distances: np.ndarray,
    species: np.ndarray,
    tables: dict[str, dict[str, np.ndarray]],
    radius: np.ndarray,
    *,
    skin: float,
    hbond_cut: float,
) -> ReaxFFTopology:
    """Bonds, angles, torsions and hydrogen bonds of an edge list (numpy)."""
    s_src, s_tgt = species[source], species[target]
    bond_edge = np.flatnonzero(distances < radius[s_src, s_tgt] + skin)
    b_src, b_tgt = source[bond_edge], target[bond_edge]
    b_shift = shift[bond_edge]

    angles = triplets_from_edges(b_src, b_tgt, np.ones(len(b_src), bool))
    active = tables["angle"]["active"].any(axis=-1)
    keep = active[
        species[angles.first], species[angles.center], species[angles.second]
    ]
    angles = TripletList(
        center=angles.center[keep],
        first=angles.first[keep],
        second=angles.second[keep],
        edge_first=angles.edge_first[keep],
        edge_second=angles.edge_second[keep],
    )

    torsions = build_quadruplets(
        b_src, b_tgt, b_shift, np.ones(len(b_src), bool)
    )
    present = tables["torsion"]["present"][
        species[torsions.i],
        species[torsions.j],
        species[torsions.k],
        species[torsions.l],
    ]
    torsions = QuadrupletList(
        **{
            f.name: getattr(torsions, f.name)[present]
            for f in dc.fields(torsions)
        }
    )

    hydrogen = tables["atom"]["hydrogen_type"]
    donors = np.flatnonzero(
        (hydrogen[species[b_src]] == 1) & (hydrogen[species[b_tgt]] == 2)
    )
    acceptors = np.flatnonzero(
        (hydrogen[s_src] == 1)
        & (hydrogen[s_tgt] == 2)
        & (distances <= hbond_cut + skin)
    )
    a, b = _cross_by_source(b_src[donors], source[acceptors])
    hb_bond, hb_edge = donors[a], acceptors[b]
    donor_atom, acceptor_atom = b_tgt[hb_bond], target[hb_edge]
    keep = (donor_atom != acceptor_atom) & tables["hbond"]["present"][
        species[donor_atom], species[b_src[hb_bond]], species[acceptor_atom]
    ]
    return ReaxFFTopology(
        bond_edge=bond_edge.astype(np.int64),
        bond_source=b_src.astype(np.int64),
        bond_target=b_tgt.astype(np.int64),
        angles=angles,
        torsions=torsions,
        hb_bond=hb_bond[keep].astype(np.int64),
        hb_edge=hb_edge[keep].astype(np.int64),
    )
