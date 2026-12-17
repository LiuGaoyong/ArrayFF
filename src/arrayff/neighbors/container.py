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
            mask = getattr(table, "mask", None)
            if mask is not None:
                near = near & np.asarray(mask, dtype=bool)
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

    if backend == "torch":
        import torch
        import torch.nn.functional as F

        if isinstance(tables[0], NeighborEdgeList):
            srcs, tgts, sxs, sys_, szs = [], [], [], [], []
            for t, offset in zip(tables, offsets, strict=True):
                assert isinstance(t, NeighborEdgeList)
                mask = getattr(t, "mask", None)
                if mask is None:
                    srcs.append(t.source + offset)
                    tgts.append(t.target + offset)
                    sxs.append(t.shift_x)
                    sys_.append(t.shift_y)
                    szs.append(t.shift_z)
                else:
                    keep = mask.to(dtype=torch.bool)
                    srcs.append(t.source[keep] + offset)
                    tgts.append(t.target[keep] + offset)
                    sxs.append(t.shift_x[keep])
                    sys_.append(t.shift_y[keep])
                    szs.append(t.shift_z[keep])
            return NeighborEdgeList(
                source=torch.cat(srcs, dim=0),
                target=torch.cat(tgts, dim=0),
                shift_x=torch.cat(sxs, dim=0),
                shift_y=torch.cat(sys_, dim=0),
                shift_z=torch.cat(szs, dim=0),
            )
        width = max(int(t.index.shape[1]) for t in tables)  # type: ignore
        index_t, shift_t, mask_t = [], [], []
        for table, offset, count in zip(tables, offsets, n_atoms, strict=True):
            assert isinstance(table, NeighborPaddedTable)
            pad = width - int(table.index.shape[1])
            idx = table.index + offset
            sft = table.shift
            msk = table.mask.to(dtype=torch.bool)
            if pad:
                idx = F.pad(idx, (0, pad), value=offset)
                sft = F.pad(sft, (0, 0, 0, pad), value=0)
                msk = F.pad(msk, (0, pad), value=False)
            index_t.append(idx.reshape(count, width))
            shift_t.append(sft.reshape(count, width, 3))
            mask_t.append(msk.reshape(count, width))
        return NeighborPaddedTable(
            index=torch.cat(index_t, dim=0),
            shift=torch.cat(shift_t, dim=0),
            mask=torch.cat(mask_t, dim=0),
        )

    if backend == "jax":
        import jax.numpy as jnp

        if isinstance(tables[0], NeighborEdgeList):
            srcs, tgts, sxs, sys_, szs = [], [], [], [], []
            for t, offset in zip(tables, offsets, strict=True):
                assert isinstance(t, NeighborEdgeList)
                mask = getattr(t, "mask", None)
                if mask is None:
                    srcs.append(t.source + offset)
                    tgts.append(t.target + offset)
                    sxs.append(t.shift_x)
                    sys_.append(t.shift_y)
                    szs.append(t.shift_z)
                else:
                    keep = jnp.asarray(mask, dtype=bool)
                    srcs.append(t.source[keep] + offset)
                    tgts.append(t.target[keep] + offset)
                    sxs.append(t.shift_x[keep])
                    sys_.append(t.shift_y[keep])
                    szs.append(t.shift_z[keep])
            return NeighborEdgeList(
                source=jnp.concatenate(srcs, axis=0),
                target=jnp.concatenate(tgts, axis=0),
                shift_x=jnp.concatenate(sxs, axis=0),
                shift_y=jnp.concatenate(sys_, axis=0),
                shift_z=jnp.concatenate(szs, axis=0),
            )
        width = max(int(t.index.shape[1]) for t in tables)  # type: ignore
        index_j, shift_j, mask_j = [], [], []
        for table, offset, count in zip(tables, offsets, n_atoms, strict=True):
            assert isinstance(table, NeighborPaddedTable)
            pad = width - int(table.index.shape[1])
            idx = table.index + offset
            sft = table.shift
            msk = jnp.asarray(table.mask, dtype=bool)
            if pad:
                idx = jnp.pad(idx, ((0, 0), (0, pad)), constant_values=offset)
                sft = jnp.pad(sft, ((0, 0), (0, pad), (0, 0)))
                msk = jnp.pad(msk, ((0, 0), (0, pad)))
            index_j.append(idx.reshape(count, width))
            shift_j.append(sft.reshape(count, width, 3))
            mask_j.append(msk.reshape(count, width))
        return NeighborPaddedTable(
            index=jnp.concatenate(index_j, axis=0),
            shift=jnp.concatenate(shift_j, axis=0),
            mask=jnp.concatenate(mask_j, axis=0),
        )

    numpy_tables = [_numpy_table(t) for t in tables]
    if isinstance(numpy_tables[0], NeighborEdgeList):

        def _unmask(t: Any) -> tuple[Any, Any, Any, Any, Any]:
            mask = getattr(t, "mask", None)
            if mask is None:
                return (
                    np.asarray(t.source),
                    np.asarray(t.target),
                    np.asarray(t.shift_x),
                    np.asarray(t.shift_y),
                    np.asarray(t.shift_z),
                )
            keep = np.asarray(mask, dtype=bool)
            return (
                np.asarray(t.source)[keep],
                np.asarray(t.target)[keep],
                np.asarray(t.shift_x)[keep],
                np.asarray(t.shift_y)[keep],
                np.asarray(t.shift_z)[keep],
            )

        parts = [_unmask(t) for t in numpy_tables]
        joined = NeighborEdgeList(
            source=np.concatenate(
                [p[0] + o for p, o in zip(parts, offsets, strict=True)]
            ),
            target=np.concatenate(
                [p[1] + o for p, o in zip(parts, offsets, strict=True)]
            ),
            shift_x=np.concatenate([p[2] for p in parts]),
            shift_y=np.concatenate([p[3] for p in parts]),
            shift_z=np.concatenate([p[4] for p in parts]),
        )
    else:
        width = max(int(t.index.shape[1]) for t in numpy_tables)  # type: ignore
        index, shift, mask = [], [], []
        for table, offset, count in zip(
            numpy_tables, offsets, n_atoms, strict=True
        ):
            pad = width - int(table.index.shape[1])  # type: ignore
            idx = np.asarray(table.index) + offset  # type: ignore
            sft = np.asarray(table.shift)
            msk = np.asarray(table.mask, dtype=bool)  # type: ignore
            if pad:
                pad2 = np.array([[0, 0], [0, pad]], dtype=np.intp)
                pad3 = np.array([[0, 0], [0, pad], [0, 0]], dtype=np.intp)
                idx = np.pad(idx, pad2, constant_values=offset)
                sft = np.pad(sft, pad3)
                msk = np.pad(msk, pad2)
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
