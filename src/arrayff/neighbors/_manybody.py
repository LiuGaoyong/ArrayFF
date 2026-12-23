"""Many-body neighbour tables built on top of the directed pair list.

A triplet ``(i; j, k)`` is a centre atom ``i`` with two different neighbours
``j`` and ``k``; it stores the indices of the two pair-list edges ``i -> j``
and ``i -> k``, so kernels reuse the pair vectors (periodic images and batch
cells included) and get ``r_jk`` as ``d_ik - d_ij``.  Each unordered pair of
edges appears once.

Edge indices refer to the flattened pair table: the position in an edge
list, or ``i * M + m`` in an ``(N, M)`` padded table.

Tables are flat (memory proportional to the number of triplets); for
JAX's static shapes :meth:`TripletList.padded` pads them to a fixed length
with a mask.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Any, Self

import numpy as np

from arrayff.core.backend import infer_backend
from arrayff.core.dispatch import to_backend, to_numpy
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

__all__ = [
    "QuadrupletList",
    "TripletList",
    "build_quadruplets",
    "build_triplets",
    "flat_pairs",
    "triplets_from_edges",
]


def flat_pairs(table: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(source, target, valid)`` of every flattened edge (numpy)."""
    if isinstance(table, NeighborPaddedTable):
        index = np.asarray(to_numpy(table.index))
        n_atoms, width = index.shape
        source = np.repeat(np.arange(n_atoms), width)
        return (
            source,
            index.reshape(-1),
            np.asarray(to_numpy(table.mask), dtype=bool).reshape(-1),
        )
    if isinstance(table, NeighborEdgeList):
        source = np.asarray(to_numpy(table.source))
        mask = getattr(table, "mask", None)
        valid = (
            np.ones(len(source), dtype=bool)
            if mask is None
            else np.asarray(to_numpy(mask), dtype=bool)
        )
        return source, np.asarray(to_numpy(table.target)), valid
    raise TypeError(f"Unsupported neighbour table {type(table).__name__}")


@dc.dataclass(frozen=True)
class TripletList:
    """Triplets ``(center; first, second)`` with their pair-list edges.

    ``mask`` is ``None`` for an unpadded list and marks the real entries of
    a padded one.
    """

    center: Any
    first: Any
    second: Any
    edge_first: Any
    edge_second: Any
    mask: Any = None

    def __len__(self) -> int:
        return int(self.center.shape[0])

    def to_backend(self, backend: str, device: Any = None) -> Self:
        if backend == "numpy" and infer_backend(self.center) == "numpy":
            return self
        values = {}
        for field in dc.fields(self):
            value = getattr(self, field.name)
            if value is not None:
                value = to_backend(to_numpy(value), backend, device=device)
            values[field.name] = value
        return type(self)(**values)

    def padded(self, size: int) -> Self:
        """Pad (numpy) to ``size`` entries; padding is masked out."""
        count = len(self)
        if size < count:
            raise ValueError(
                f"max_triplets={size} is smaller than the number of "
                f"triplets ({count})"
            )
        pad = size - count

        def grow(value: Any) -> np.ndarray:
            return np.pad(np.asarray(value), (0, pad))

        mask = np.ones(count, dtype=bool) if self.mask is None else self.mask
        return type(self)(
            center=grow(self.center),
            first=grow(self.first),
            second=grow(self.second),
            edge_first=grow(self.edge_first),
            edge_second=grow(self.edge_second),
            mask=np.pad(np.asarray(mask, dtype=bool), (0, pad)),
        )


def build_triplets(
    table: Any, distances: np.ndarray, cutoff: float
) -> TripletList:
    """All triplets whose two edges are shorter than ``cutoff`` (numpy).

    ``distances`` holds the length of every flattened edge (see
    :func:`flat_pairs`).
    """
    source, target, valid = flat_pairs(table)
    distances = np.asarray(distances, dtype=float).reshape(-1)
    return triplets_from_edges(source, target, valid & (distances < cutoff))


def _is_sorted(arr: np.ndarray) -> bool:
    n = len(arr)
    if n < 2:
        return True
    probe = min(n, 32)
    return bool(
        arr[0] <= arr[-1]
        and np.all(arr[: probe - 1] <= arr[1:probe])
        and np.all(arr[:-1] <= arr[1:])
    )


def _pairs_within_groups(
    source: np.ndarray, keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Every unordered pair of kept edges sharing a source (positions)."""
    if len(keep) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    all_kept = bool(np.all(keep))
    if all_kept:
        if _is_sorted(source):
            order = None
            centres = source
        else:
            order = np.argsort(source, kind="stable")
            centres = source[order]
    else:
        kept = np.flatnonzero(keep)
        if len(kept) == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        sub = source[kept]
        if _is_sorted(sub):
            order = kept
            centres = sub
        else:
            perm = np.argsort(sub, kind="stable")
            order = kept[perm]
            centres = sub[perm]
    n_ord = len(centres)
    counts = np.bincount(centres)
    group_start = np.cumsum(counts) - counts
    local = np.arange(n_ord, dtype=np.int64) - group_start[centres]
    later = counts[centres] - local - 1
    first_pos = np.repeat(np.arange(n_ord, dtype=np.int64), later)
    block_start = np.repeat(np.cumsum(later) - later, later)
    second_pos = np.arange(len(first_pos), dtype=np.int64)
    second_pos -= block_start
    second_pos += first_pos
    second_pos += 1
    if order is None:
        return first_pos, second_pos
    return order[first_pos], order[second_pos]


def triplets_from_edges(
    source: np.ndarray, target: np.ndarray, keep: np.ndarray
) -> TripletList:
    """Triplets of kept edges with a common source (vectorised, numpy).

    Edges are grouped by centre and every edge is paired with the later
    edges of its group; edge indices refer to the given arrays.
    """
    source = np.asarray(source, dtype=np.int64)
    target = np.asarray(target, dtype=np.int64)
    first, second = _pairs_within_groups(source, np.asarray(keep, bool))
    return TripletList(
        center=source[first],
        first=target[first],
        second=target[second],
        edge_first=first.astype(np.int64, copy=False),
        edge_second=second.astype(np.int64, copy=False),
    )


@dc.dataclass(frozen=True)
class QuadrupletList:
    """Dihedrals ``i-j-k-l`` around the central edge ``j -> k``.

    ``edge_ji``, ``edge_jk`` and ``edge_kl`` index the edges ``j -> i``,
    ``j -> k`` and ``k -> l`` of the edge arrays the list was built from.
    """

    i: Any
    j: Any
    k: Any
    l: Any  # noqa: E741
    edge_ji: Any
    edge_jk: Any
    edge_kl: Any

    def __len__(self) -> int:
        return int(self.i.shape[0])

    def to_backend(self, backend: str, device: Any = None) -> Self:
        if backend == "numpy" and isinstance(self.i, np.ndarray):
            return self
        return type(self)(
            **{
                f.name: to_backend(
                    to_numpy(getattr(self, f.name)), backend, device=device
                )
                for f in dc.fields(self)
            }
        )


def _edge_codes(
    source: np.ndarray, target: np.ndarray, shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sortable keys of ``(source, target, shift)`` and of the reverse edge."""
    n = int(max(source.max(initial=0), target.max(initial=0))) + 1
    reach = int(np.abs(shift).max(initial=0)) + 1
    width = 2 * reach + 1

    # Guard against int64 overflow on large systems or huge periodic shifts.
    if n * n * (width**3) < (1 << 62):

        def code(s, t, sh):
            value = s.astype(np.int64) * n + t
            for axis in range(3):
                value = value * width + (sh[:, axis] + reach)
            return value

        return code(source, target, shift), code(target, source, -shift)

    rec_dtype = np.dtype(
        [
            ("s", "<i8"),
            ("t", "<i8"),
            ("x", "<i8"),
            ("y", "<i8"),
            ("z", "<i8"),
        ]
    )

    def struct_code(s, t, sh):
        out = np.empty(len(s), dtype=rec_dtype)
        out["s"] = s
        out["t"] = t
        out["x"] = sh[:, 0]
        out["y"] = sh[:, 1]
        out["z"] = sh[:, 2]
        return out

    return (
        struct_code(source, target, shift),
        struct_code(target, source, -shift),
    )


def build_quadruplets(
    source: np.ndarray,
    target: np.ndarray,
    shift: np.ndarray,
    keep: np.ndarray,
) -> QuadrupletList:
    """Dihedrals over kept edges (numpy, vectorised).

    Every central bond is used once, oriented ``j < k`` (edges between two
    images of one atom are skipped, as in LAMMPS ReaxFF).  ``i`` runs over
    the other kept edges of ``j``, ``l`` over the other kept edges of ``k``;
    combinations where ``i`` and ``l`` are the same atom image are dropped.
    """
    source = np.asarray(source, dtype=np.int64)
    target = np.asarray(target, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64).reshape(-1, 3)
    kept = np.flatnonzero(np.asarray(keep, bool))
    empty = np.zeros(0, dtype=np.int64)
    if len(kept) == 0:
        return QuadrupletList(*([empty] * 7))
    s, t, sh = source[kept], target[kept], shift[kept]
    codes, reverse_codes = _edge_codes(s, t, sh)
    sorter = np.argsort(codes, kind="stable")
    sorted_codes = codes[sorter]
    found = np.searchsorted(sorted_codes, reverse_codes)
    found = np.minimum(found, len(codes) - 1)
    has_reverse = sorted_codes[found] == reverse_codes
    reverse = np.where(has_reverse, sorter[found], -1)

    order = np.argsort(s, kind="stable")
    counts = np.bincount(s, minlength=int(max(s.max(), t.max())) + 1)
    group_start = np.cumsum(counts) - counts

    central = np.flatnonzero((s < t) & has_reverse)
    deg_j = counts[s[central]]
    deg_k = counts[t[central]]
    sizes = deg_j * deg_k
    c = np.repeat(central, sizes)
    local = np.arange(len(c)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    width = np.repeat(deg_k, sizes)
    a = order[group_start[s[c]] + local // width]
    b = order[group_start[t[c]] + local % width]
    valid = (a != c) & (b != reverse[c])
    same_image = (t[a] == t[b]) & np.all(sh[a] == sh[c] + sh[b], axis=1)
    valid &= ~same_image
    a, b, c = a[valid], b[valid], c[valid]
    return QuadrupletList(
        i=t[a],
        j=s[c],
        k=t[c],
        l=t[b],
        edge_ji=kept[a],
        edge_jk=kept[c],
        edge_kl=kept[b],
    )
