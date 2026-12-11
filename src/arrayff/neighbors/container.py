"""Bundle of the neighbour tables a model needs.

:class:`Neighbors` is a dataclass of tables, so the generic pytree flattening
in :mod:`arrayff.core.tree` hands every table array to compiled kernels; new
many-body tables (triplets, quadruplets) are added as further fields.
"""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Sequence
from typing import Any

import numpy as np

from arrayff.core.backend import infer_backend
from arrayff.core.dispatch import device_of
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

__all__ = ["Neighbors", "concatenate_tables"]

PairTable = NeighborEdgeList | NeighborPaddedTable


@dc.dataclass(frozen=True)
class Neighbors:
    """Neighbour tables of one system (or one batch of systems).

    Attributes
    ----------
    pairs:
        Directed pairs within the cutoff (both directions).
    triplets:
        Optional :class:`~arrayff.neighbors._manybody.TripletList`.
    quadruplets:
        Optional :class:`~arrayff.neighbors._manybody.QuadrupletList`.
    reciprocal:
        Optional reciprocal lattice data of an Ewald sum.
    extras:
        Optional model specific tables (a dataclass of arrays).
    """

    pairs: PairTable
    triplets: Any = None
    quadruplets: Any = None
    reciprocal: Any = None
    extras: Any = None

    @property
    def layout(self) -> str:
        if isinstance(self.pairs, NeighborPaddedTable):
            return "padded"
        return "edges"

    def within(self, cutoff: float, system: Any) -> Neighbors:
        """Pairs shorter than ``cutoff`` (the skin shell is dropped).

        The filter is a numpy table operation: ``system`` only supplies the
        geometry and may live on any backend.  The result stays numpy; move
        it with ``to_backend``.  Many-body tables are cleared, the caller
        rebuilds them from the filtered pairs.
        """
        from arrayff.core.dispatch import to_numpy
        from arrayff.core.system import System
        from arrayff.neighbors.pairs import pair_view

        geometry = System(
            positions=np.asarray(to_numpy(system.positions), dtype=float),
            species=np.asarray(to_numpy(system.species)),
            cell=np.asarray(to_numpy(system.cell), dtype=float),
            elements=system.elements,
            pbc=system.pbc,
            batch=(
                None
                if system.batch is None
                else np.asarray(to_numpy(system.batch), dtype=int)
            ),
            n_graphs=system.n_graphs,
        )
        table = _numpy_table(self.pairs)
        view = pair_view(geometry, table)
        near = np.asarray(view.r) < float(cutoff)
        if isinstance(table, NeighborEdgeList):
            pairs: PairTable = NeighborEdgeList(
                source=np.asarray(table.source)[near],
                target=np.asarray(table.target)[near],
                shift_x=np.asarray(table.shift_x)[near],
                shift_y=np.asarray(table.shift_y)[near],
                shift_z=np.asarray(table.shift_z)[near],
            )
        else:
            mask = np.asarray(table.mask, dtype=bool) & near
            pairs = NeighborPaddedTable(
                index=np.asarray(table.index),
                shift=np.asarray(table.shift),
                mask=mask,
            )
        return dc.replace(
            self, pairs=pairs, triplets=None, quadruplets=None
        )


def _numpy_table(table: PairTable) -> PairTable:
    if infer_backend(table._first_array()) == "numpy":
        return table
    return table.to_backend("numpy")


def concatenate_tables(
    tables: Sequence[PairTable],
    offsets: Sequence[int],
    *,
    n_atoms: Sequence[int],
) -> PairTable:
    """Join per-structure tables into one table over the batched atoms.

    ``offsets[k]`` is the index of the first atom of structure ``k`` in the
    batch; the result lives on the backend/device of ``tables[0]``.
    """
    if not tables:
        raise ValueError("need at least one table")
    backend = infer_backend(tables[0]._first_array())
    device = device_of(tables[0]._first_array())
    numpy_tables = [_numpy_table(t) for t in tables]
    if isinstance(numpy_tables[0], NeighborEdgeList):
        joined = NeighborEdgeList(
            source=np.concatenate(
                [
                    np.asarray(t.source) + o  # type: ignore
                    for t, o in zip(numpy_tables, offsets)
                ]
            ),
            target=np.concatenate(
                [
                    np.asarray(t.target) + o  # type: ignore
                    for t, o in zip(numpy_tables, offsets)
                ]
            ),
            shift_x=np.concatenate(
                [np.asarray(t.shift_x) for t in numpy_tables]  # type: ignore
            ),
            shift_y=np.concatenate(
                [np.asarray(t.shift_y) for t in numpy_tables]  # type: ignore
            ),
            shift_z=np.concatenate(
                [np.asarray(t.shift_z) for t in numpy_tables]  # type: ignore
            ),
        )
    else:
        width = max(int(t.index.shape[1]) for t in numpy_tables)  # type: ignore
        index, shift, mask = [], [], []
        for table, offset, count in zip(numpy_tables, offsets, n_atoms):
            pad = width - int(table.index.shape[1])  # type: ignore
            idx = np.asarray(table.index) + offset  # type: ignore
            sft = np.asarray(table.shift)
            msk = np.asarray(table.mask, dtype=bool)  # type: ignore
            if pad:
                idx = np.pad(idx, ((0, 0), (0, pad)), constant_values=offset)
                sft = np.pad(sft, ((0, 0), (0, pad), (0, 0)))
                msk = np.pad(msk, ((0, 0), (0, pad)))
            index.append(idx.reshape(count, width))
            shift.append(sft.reshape(count, width, 3))
            mask.append(msk.reshape(count, width))
        joined = NeighborPaddedTable(
            index=np.concatenate(index),
            shift=np.concatenate(shift),
            mask=np.concatenate(mask),
        )
    if backend == "numpy":
        return joined
    return joined.to_backend(backend, device=device)
