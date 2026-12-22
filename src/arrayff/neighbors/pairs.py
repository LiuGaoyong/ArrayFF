"""Layout independent pair geometry for kernels.

:class:`PairView` gives a kernel the pair vectors and distances of either
neighbour layout together with the few operations a pair or embedded-atom
kernel needs (gather per-atom values onto pairs, reduce pairs onto atoms,
virial), so the same kernel runs on an edge list (memory proportional to the
number of pairs) and on a padded table (static shapes for JAX).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System, graph_sum, lattice_shift
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

__all__ = ["PairView", "half_edge_table", "pair_view"]


def half_edge_table(table: Any) -> NeighborEdgeList | None:
    """Return canonical undirected half-edge table on eager symmetric tables.

    Returns ``None`` on padded, masked, non-NumPy, empty, or asymmetric tables.
    Cached on ``table.__dict__["_half_edge_table"]`` and invalidated by
    :func:`~arrayff.neighbors.cache._apply_wrap_table`.
    """
    if not isinstance(table, NeighborEdgeList):
        return None
    if getattr(table, "mask", None) is not None:
        return None
    src = table.source
    tgt = table.target
    if type(src) is not np.ndarray or type(tgt) is not np.ndarray:
        return None
    n_edges = int(src.shape[0])
    if n_edges == 0:
        return None
    cache_dict: Any = table.__dict__
    cached = cache_dict.get("_half_edge_table")
    if cached is not None:
        return None if cached is False else cached
    sx = np.asarray(table.shift_x)
    sy = np.asarray(table.shift_y)
    sz = np.asarray(table.shift_z)
    pos_shift = (
        (sx > 0)
        | ((sx == 0) & (sy > 0))
        | ((sx == 0) & (sy == 0) & (sz > 0))
    )
    neg_shift = (
        (sx < 0)
        | ((sx == 0) & (sy < 0))
        | ((sx == 0) & (sy == 0) & (sz < 0))
    )
    pos_mask = (src < tgt) | ((src == tgt) & pos_shift)
    neg_mask = (src > tgt) | ((src == tgt) & neg_shift)
    idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(neg_mask)
    if (
        int(idx.shape[0]) * 2 != n_edges
        or int(neg_idx.shape[0]) != int(idx.shape[0])
    ):
        cache_dict["_half_edge_table"] = False
        return None
    # Exact multiset bijection check: {(u, v, S) in pos} == {(v, u, -S) in neg}.
    p_src = src[idx]
    p_tgt = tgt[idx]
    p_sx = sx[idx]
    p_sy = sy[idx]
    p_sz = sz[idx]
    n_src = tgt[neg_idx]
    n_tgt = src[neg_idx]
    n_sx = -sx[neg_idx]
    n_sy = -sy[neg_idx]
    n_sz = -sz[neg_idx]
    max_atom = int(max(src.max(), tgt.max()))
    max_shift = int(
        max(np.abs(sx).max(), np.abs(sy).max(), np.abs(sz).max())
    )
    if max_atom < (1 << 19) and max_shift < 127:
        p_key = (
            (p_src.astype(np.int64) << 43)
            | (p_tgt.astype(np.int64) << 24)
            | ((p_sx.astype(np.int64) + 128) << 16)
            | ((p_sy.astype(np.int64) + 128) << 8)
            | (p_sz.astype(np.int64) + 128)
        )
        n_key = (
            (n_src.astype(np.int64) << 43)
            | (n_tgt.astype(np.int64) << 24)
            | ((n_sx.astype(np.int64) + 128) << 16)
            | ((n_sy.astype(np.int64) + 128) << 8)
            | (n_sz.astype(np.int64) + 128)
        )
        p_key.sort()
        n_key.sort()
        is_sym = bool(np.array_equal(p_key, n_key))
    else:
        dt = np.dtype(
            [
                ("u", np.int64),
                ("v", np.int64),
                ("x", np.int64),
                ("y", np.int64),
                ("z", np.int64),
            ]
        )
        p_arr = np.empty(idx.shape[0], dtype=dt)
        p_arr["u"], p_arr["v"] = p_src, p_tgt
        p_arr["x"], p_arr["y"], p_arr["z"] = p_sx, p_sy, p_sz
        n_arr = np.empty(neg_idx.shape[0], dtype=dt)
        n_arr["u"], n_arr["v"] = n_src, n_tgt
        n_arr["x"], n_arr["y"], n_arr["z"] = n_sx, n_sy, n_sz
        p_arr.sort()
        n_arr.sort()
        is_sym = bool(np.array_equal(p_arr, n_arr))
    if not is_sym:
        cache_dict["_half_edge_table"] = False
        return None
    half = NeighborEdgeList(
        source=p_src,
        target=p_tgt,
        shift_x=p_sx,
        shift_y=p_sy,
        shift_z=p_sz,
    )
    cache_dict["_half_edge_table"] = half
    return half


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


def _try_pair_view_numpy(system: System, table: Any) -> PairView | None:
    """Fast eager NumPy path using sparse nonzero shift offsets + einsum."""
    if not isinstance(table, NeighborEdgeList):
        return None
    if getattr(table, "mask", None) is not None or system.n_graphs != 1:
        return None
    positions = system.positions
    source = table.source
    target = table.target
    if (
        type(positions) is not np.ndarray
        or type(source) is not np.ndarray
        or type(target) is not np.ndarray
    ):
        return None
    n_atoms = int(positions.shape[0])
    vectors = positions[target]
    vectors -= positions[source]
    if len(source) > 0 and system.has_pbc:
        cell = system.cell
        if type(cell) is not np.ndarray:
            return None
        cell0 = cell[0]
        out_dtype = np.result_type(positions.dtype, cell0.dtype)
        if vectors.dtype != out_dtype:
            vectors = vectors.astype(out_dtype, copy=False)
        cell_key = (cell0.tobytes(), out_dtype)
        cache_dict: Any = table.__dict__
        cache = cache_dict.get("_nz_shift_cache")
        if cache is None:
            sx = np.asarray(table.shift_x)
            sy = np.asarray(table.shift_y)
            sz = np.asarray(table.shift_z)
            nz_idx = np.flatnonzero((sx != 0) | (sy != 0) | (sz != 0))
            if nz_idx.size > 0:
                nz_shifts = np.column_stack(
                    (sx[nz_idx], sy[nz_idx], sz[nz_idx])
                ).astype(out_dtype, copy=False)
                nz_cart = nz_shifts @ cell0.astype(out_dtype, copy=False)
            else:
                nz_shifts = np.empty((0, 3), dtype=out_dtype)
                nz_cart = np.empty((0, 3), dtype=out_dtype)
            cache_dict["_nz_shift_cache"] = (
                nz_idx,
                nz_shifts,
                cell_key,
                nz_cart,
            )
        else:
            nz_idx, nz_shifts, prev_key, nz_cart = cache
            if prev_key != cell_key and nz_idx.size > 0:
                nz_cart = nz_shifts.astype(
                    out_dtype, copy=False
                ) @ cell0.astype(out_dtype, copy=False)
                cache_dict["_nz_shift_cache"] = (
                    nz_idx,
                    nz_shifts,
                    cell_key,
                    nz_cart,
                )
        if nz_idx.size > 0:
            vectors[nz_idx] += nz_cart
    r = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    return PairView(
        vectors=vectors,
        r=r,
        mask=None,
        centre=source,
        neighbour=target,
        n_atoms=n_atoms,
    )


def pair_view(system: System, table: Any) -> PairView:
    """Return the :class:`PairView` of ``table`` for ``system``."""
    fast = _try_pair_view_numpy(system, table)
    if fast is not None:
        return fast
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
