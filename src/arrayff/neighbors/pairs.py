"""Layout independent pair geometry for kernels.

:class:`PairView` gives a kernel the pair vectors and distances of either
neighbour layout together with the few operations a pair or embedded-atom
kernel needs (gather per-atom values onto pairs, reduce pairs onto atoms,
virial), so the same kernel runs on an edge list (memory proportional to the
number of pairs) and on a padded table (static shapes for JAX).
"""

from __future__ import annotations

from typing import Any, NamedTuple

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System, graph_sum, lattice_shift
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

__all__ = ["PairView", "pair_view"]


class PairView(NamedTuple):
    """Pair vectors ``r_j - r_i + S @ cell`` of one neighbour table.

    For a padded table every array has shape ``(N, M)`` (plus a trailing
    ``3`` for vectors) and ``mask`` marks the real entries; for an edge list
    the shape is ``(E,)`` and ``mask`` is ``None``.
    """

    vectors: Any
    r: Any
    mask: Any
    centre: Any  # (E,) source atoms; None for a padded table
    neighbour: Any  # (E,) target atoms or (N, M) indices
    n_atoms: int

    @property
    def padded(self) -> bool:
        return self.centre is None

    @property
    def size(self) -> int:
        shape = tuple(self.r.shape)
        count = 1
        for extent in shape:
            count *= int(extent)
        return count

    def gather_i(self, values: Any) -> Any:
        """Per-atom ``values`` of the centre atom of every pair."""
        if self.padded:
            return values[:, None]
        return values[self.centre]

    def gather_j(self, values: Any) -> Any:
        """Per-atom ``values`` of the neighbour atom of every pair."""
        return values[self.neighbour]

    def valid(self, condition: Any) -> Any:
        """``condition`` restricted to real (non padding) entries."""
        if self.mask is None:
            return condition
        return do("logical_and", self.mask, condition)

    def to_atoms(self, values: Any) -> Any:
        """Sum pair ``values`` (shape of ``r`` plus trailing axes) per atom."""
        if self.padded:
            return do("sum", values, axis=1)
        return segment_sum(values, self.centre, self.n_atoms)

    def forces(self, coefficient: Any) -> Any:
        """``F_i = sum_j c_ij d_ij`` for a full (both ways) table.

        ``coefficient`` is ``(dE/dr_ij) / r_ij`` of the pair energy summed
        over both directions.
        """
        return self.to_atoms(coefficient[..., None] * self.vectors)

    def virial(self, coefficient: Any, system: System) -> Any:
        """``(B, 3, 3)`` virial ``1/2 sum c_ij d_ij (x) d_ij`` per structure."""
        v = self.vectors
        if system.n_graphs == 1:
            if self.padded:
                cv = do("reshape", coefficient[..., None] * v, (-1, 3))
                v2 = do("reshape", v, (-1, 3))
                total = do("matmul", do("transpose", cv), v2)
            else:
                total = do(
                    "matmul", do("transpose", coefficient[:, None] * v), v
                )
            return 0.5 * do("reshape", total, (1, 3, 3))
        if self.padded:
            per_atom = do("einsum", "nm,nmi,nmj->nij", coefficient, v, v)
            return 0.5 * graph_sum(per_atom, system)
        outer = coefficient[:, None, None] * (v[:, :, None] * v[:, None, :])
        return 0.5 * segment_sum(
            outer, system.batch[self.centre], system.n_graphs
        )


def pair_view(system: System, table: Any) -> PairView:
    """Return the :class:`PairView` of ``table`` for ``system``."""
    positions = system.positions
    n_atoms = int(positions.shape[0])
    if isinstance(table, NeighborPaddedTable):
        vectors = positions[table.index] - positions[:, None, :]
        if table.index.shape[1] > 0 and system.has_pbc:
            centres = None
            if system.n_graphs > 1:
                centres = do("arange", n_atoms, like=system.species)
            vectors = vectors + lattice_shift(table.shift, system, centres)
        squared = do("sum", vectors * vectors, axis=-1)
        # Padding is replaced by 1.0 before the square root so that autodiff
        # never evaluates 1 / sqrt(0) (which would give 0 * inf).
        squared = do("where", table.mask, squared, 1.0)
        return PairView(
            vectors=vectors,
            r=do("sqrt", squared),
            mask=table.mask,
            centre=None,
            neighbour=table.index,
            n_atoms=n_atoms,
        )
    if not isinstance(table, NeighborEdgeList):
        raise TypeError(f"Unsupported neighbour table {type(table).__name__}")
    source, target = table.source, table.target
    vectors = positions[target] - positions[source]
    if len(source) > 0 and system.has_pbc:
        vectors = vectors + lattice_shift(table.shift, system, source)
    squared = do("sum", vectors * vectors, axis=-1)
    # Padding edges (masked edge list of a jit call) have zero length; as
    # for a padded table, 1.0 keeps sqrt and its derivative finite.
    mask = getattr(table, "mask", None)
    if mask is not None:
        squared = do("where", mask, squared, 1.0)
    return PairView(
        vectors=vectors,
        r=do("sqrt", squared),
        mask=mask,
        centre=source,
        neighbour=target,
        n_atoms=n_atoms,
    )
