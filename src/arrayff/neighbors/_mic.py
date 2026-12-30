"""Minimum-image neighbour and distance queries with arbitrary PBC.

Provides a unified ghost-image ``KDTree`` implementation and cached
minimum-image displacement helpers handling non-periodic structures, fully
periodic triclinic cells, singular low-dimensional cells and mixed PBC
(such as slabs with ``pbc=[True, True, False]``).
"""

from __future__ import annotations

import itertools
import threading
from collections import OrderedDict
from typing import Any, Literal, cast

import numpy as np
from ase.geometry import minkowski_reduce
from scipy.spatial import KDTree

__all__ = [
    "MICKDTree",
    "PeriodicImageTree",
    "aabb_mic_candidates",
    "cartesian_lattice_shifts",
    "complete_cell",
    "displacements_mic",
    "is_periodic",
    "lattice_shifts",
    "mic_pairs_within",
    "mic_self_pairs_within",
    "wrap_positions_periodic",
]

_DIST_CHUNK = 32_768
_REDUCED_LOCK = threading.Lock()
_REDUCED: OrderedDict[
    bytes, tuple[np.ndarray, np.ndarray, np.ndarray, float]
] = OrderedDict()
_REDUCED_LIMIT = 64


def _is_orthorhombic_axes(
    cell: np.ndarray, axes: np.ndarray, tol: float = 1e-10
) -> bool:
    """Return whether periodic rows are axis-aligned and orthogonal to rest."""
    per_axes = np.flatnonzero(axes)
    non_per = np.flatnonzero(~axes)
    for axis in per_axes:
        row = cell[axis]
        if row[axis] <= tol:
            return False
        for k in range(3):
            if k != axis and abs(row[k]) >= tol:
                return False
        for other in non_per:
            if abs(cell[other, axis]) >= tol:
                return False
    return True


def is_periodic(
    cell: np.ndarray | None,
    pbc: np.ndarray | bool | None = None,
) -> bool:
    """Return whether a cell has at least one non-zero periodic axis.

    Args:
        cell: A ``(3, 3)`` cell matrix or ``None``.
        pbc: Optional ``(3,)`` boolean periodic-axis mask or single bool.

    Returns:
        bool: True when at least one periodic axis has a non-zero lattice
        vector.
    """
    if cell is None:
        return False
    _, periodic = _normalize_cell_pbc(cell, pbc)
    return bool(np.any(periodic))


def _normalize_cell_pbc(
    cell: np.ndarray | None,
    pbc: np.ndarray | bool | None,
) -> tuple[np.ndarray, np.ndarray]:
    if cell is None:
        cell_array = np.zeros((3, 3), dtype=float)
    else:
        cell_array = np.asarray(cell, dtype=float)
        if cell_array.shape != (3, 3):
            raise ValueError(
                f"cell must have shape (3, 3); got {cell_array.shape}."
            )
    nonzero = np.any(cell_array != 0.0, axis=1)
    if pbc is None:
        pbc_arr = nonzero
    elif isinstance(pbc, bool | np.bool_):
        pbc_arr = np.full(3, bool(pbc), dtype=bool) & nonzero
    else:
        pbc_arr = np.asarray(pbc, dtype=bool).reshape(3) & nonzero
    return cell_array, pbc_arr


def complete_cell(cell: np.ndarray, periodic: np.ndarray) -> np.ndarray:
    """Return a full-rank cell whose periodic rows equal ``cell``.

    Non-periodic rows are replaced by unit vectors orthogonal to the periodic
    rows whenever needed to make the matrix invertible.

    Args:
        cell: ``(3, 3)`` cell matrix with lattice vectors as rows.
        periodic: ``(3,)`` boolean periodic flags.

    Returns:
        ``(3, 3)`` full-rank cell matrix.

    Raises:
        ValueError: If the periodic cell vectors are linearly dependent.
    """
    full = np.array(cell, dtype=float)
    if full.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3); got {full.shape}.")
    periodic = np.asarray(periodic, dtype=bool).reshape(3)
    if np.linalg.matrix_rank(full[periodic]) < int(periodic.sum()):
        raise ValueError("The periodic cell vectors are linearly dependent.")
    if np.linalg.matrix_rank(full) == 3:
        return full
    basis = full[periodic]
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    complement = vt[len(basis) :]
    full[np.flatnonzero(~periodic)] = complement[: int((~periodic).sum())]
    return full


def _orthogonal_periodic_cell(
    cell: np.ndarray, periodic: np.ndarray
) -> np.ndarray:
    """Return a full-rank cell with non-periodic rows orthonormal to periodic.

    For mixed-PBC cells (1D wires or 2D slabs), replacing non-periodic rows
    with unit vectors in the orthogonal complement of ``cell[periodic]`` keeps
    periodic fractional coordinates decoupled from non-periodic projections so
    minimum-image wrapping, ghost-image bounds, and AABB pruning remain exact
    even when the original non-periodic lattice vector is tilted.
    """
    full = np.array(cell, dtype=float)
    if full.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3); got {full.shape}.")
    periodic = np.asarray(periodic, dtype=bool).reshape(3)
    n_per = int(periodic.sum())
    if n_per == 0:
        return np.eye(3, dtype=float)
    if np.linalg.matrix_rank(full[periodic]) < n_per:
        raise ValueError("The periodic cell vectors are linearly dependent.")
    if n_per == 3:
        return full
    basis = full[periodic]
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    complement = vt[n_per:]
    full[np.flatnonzero(~periodic)] = complement[: 3 - n_per]
    return full


def _reduced_cell(
    cell: np.ndarray, pbc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return cached ``(rcell, inv_rcell, vrvecs, half_min_len)``."""
    key = cell.tobytes() + pbc.tobytes()
    with _REDUCED_LOCK:
        hit = _REDUCED.get(key)
        if hit is not None:
            _REDUCED.move_to_end(key)
            return hit
    work = _orthogonal_periodic_cell(cell, pbc)
    pbc_arg = cast(Any, tuple(bool(x) for x in pbc))
    rcell_raw, _ = minkowski_reduce(work, pbc=pbc_arg)
    rcell = np.asarray(rcell_raw, dtype=float)
    inv_rcell = np.linalg.inv(rcell)
    ranges = [range(-int(p), int(p) + 1) for p in pbc]
    hkls = np.array([(0, 0, 0), *itertools.product(*ranges)], dtype=float)
    vrvecs = hkls @ rcell
    per_lengths = np.linalg.norm(rcell[pbc], axis=1)
    half_min_len = 0.5 * float(per_lengths.min()) if per_lengths.size else 0.0
    entry = (rcell, inv_rcell, vrvecs, half_min_len)
    with _REDUCED_LOCK:
        _REDUCED[key] = entry
        _REDUCED.move_to_end(key)
        while len(_REDUCED) > _REDUCED_LIMIT:
            _REDUCED.popitem(last=False)
    return entry


def _general_mic(
    v: np.ndarray, cell: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    """Return exact minimum-image displacements using a Minkowski cell cache."""
    pbc = np.asarray(cell, dtype=bool).any(1) & np.asarray(axes, dtype=bool)
    if not pbc.any() or len(v) == 0:
        return v.copy()
    rcell, inv_rcell, vrvecs, half_min_len = _reduced_cell(cell, pbc)
    frac = v @ inv_rcell
    if pbc.all():
        frac -= np.floor(frac + 0.5)
        vmin = frac @ rcell
        # In 3D a Minkowski-reduced basis contains the shortest nonzero lattice
        # vector, so any vector inside the inscribed sphere of radius
        # 0.5 * min(||rcell||) is guaranteed to lie inside the Voronoi cell.
        d2 = np.einsum("ij,ij->i", vmin, vmin)
        thresh2 = max(0.0, half_min_len - 1e-12) ** 2
        if bool((d2 < thresh2).all()):
            return vmin
        need = np.flatnonzero(d2 >= thresh2)
        out = vmin.copy()
        for start in range(0, len(need), _DIST_CHUNK):
            idx_chunk = need[start : start + _DIST_CHUNK]
            sub = vmin[idx_chunk]
            x = sub[None, :, :] + vrvecs[:, None, :]
            best = np.argmin(np.einsum("ijk,ijk->ij", x, x), axis=0)
            out[idx_chunk] = x[best, np.arange(len(sub)), :]
        return out

    # Mixed PBC: wrap periodic fractional coordinates into [0, 1) to match
    # ase.geometry.general_find_mic and evaluate the Voronoi translations in
    # bounded chunks.
    frac[:, pbc] -= np.floor(frac[:, pbc])
    vmin = frac @ rcell
    n = len(vmin)
    if n <= _DIST_CHUNK:
        x = vmin[None, :, :] + vrvecs[:, None, :]
        best = np.argmin(np.einsum("ijk,ijk->ij", x, x), axis=0)
        return x[best, np.arange(n), :]
    out = np.empty_like(vmin)
    for start in range(0, n, _DIST_CHUNK):
        end = min(start + _DIST_CHUNK, n)
        sub = vmin[start:end]
        x = sub[None, :, :] + vrvecs[:, None, :]
        best = np.argmin(np.einsum("ijk,ijk->ij", x, x), axis=0)
        out[start:end] = x[best, np.arange(end - start), :]
    return out


def displacements_mic(
    vectors: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
) -> np.ndarray:
    """Return minimum-image displacements of Cartesian vectors.

    Uses an exact diagonal fast path for orthorhombic cells and a cached
    Minkowski reduction for oblique cells. Supports arbitrary mixed PBC and
    singular non-periodic axes.

    Args:
        vectors: Displacements of shape ``(..., 3)``.
        cell: Optional ``(3, 3)`` cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask or bool.

    Returns:
        np.ndarray: Minimum-image displacements with the same shape as
        ``vectors``.
    """
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 3:
        raise ValueError(f"The last axis must be 3, got {v.shape}.")
    if cell is None:
        return v.copy()
    c, axes = _normalize_cell_pbc(cell, pbc)
    if not axes.any():
        return v.copy()
    if _is_orthorhombic_axes(c, axes):
        out = v.copy()
        for axis in np.flatnonzero(axes):
            length = float(c[axis, axis])
            out[..., axis] -= length * np.round(out[..., axis] / length)
        return out
    full = complete_cell(c, axes)
    flat = v.reshape(-1, 3)
    out = _general_mic(flat, full, axes)
    return out.reshape(v.shape)


def wrap_positions_periodic(
    positions: np.ndarray,
    cell: np.ndarray,
    inverse: np.ndarray,
    axes: np.ndarray,
) -> np.ndarray:
    """Wrap Cartesian positions into the unit cell along ``axes``."""
    frac = np.asarray(positions, dtype=float) @ inverse
    frac[:, axes] -= np.floor(frac[:, axes])
    return frac @ cell


def lattice_shifts(
    cell: np.ndarray,
    periodic: np.ndarray,
    reach: float,
) -> np.ndarray:
    """Return integer image shifts that may bring a wrapped vector within reach.

    Args:
        cell: ``(3, 3)`` full-rank cell matrix.
        periodic: ``(3,)`` periodic flags.
        reach: Search radius in Angstrom.

    Returns:
        ``(n_shifts, 3)`` float array of integer lattice shifts.
    """
    reach_f = float(reach)
    if not np.isfinite(reach_f) or reach_f < 0.0:
        raise ValueError(
            f"reach must be a finite non-negative number; got {reach}."
        )
    reciprocal = np.linalg.inv(cell).T
    nmax = 1 + np.floor(reach_f * np.linalg.norm(reciprocal, axis=1))
    nmax = np.where(periodic, nmax, 0).astype(int)
    grid = np.meshgrid(*[np.arange(-k, k + 1) for k in nmax], indexing="ij")
    return np.column_stack([g.reshape(-1) for g in grid]).astype(float)


def cartesian_lattice_shifts(
    cell: np.ndarray,
    pbc: np.ndarray | bool | None,
    reach: float,
    *,
    inverse: np.ndarray | None = None,
) -> np.ndarray:
    """Return Cartesian lattice translations that may bring images within reach.

    Args:
        cell: ``(3, 3)`` cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask or bool; all axes when None.
        reach: Search radius in Angstrom.
        inverse: Optional precomputed ``np.linalg.inv(cell)``.

    Returns:
        ``(n_shifts, 3)`` Cartesian translation vectors (a single zero row when
        no axis is periodic).
    """
    reach_f = float(reach)
    if not np.isfinite(reach_f) or reach_f < 0.0:
        raise ValueError(
            f"reach must be a finite non-negative number; got {reach}."
        )
    matrix, mask = _normalize_cell_pbc(cell, pbc)
    if not mask.any():
        return np.zeros((1, 3), dtype=float)
    if inverse is None:
        full = _orthogonal_periodic_cell(matrix, mask)
        inv = np.linalg.inv(full)
    else:
        full = matrix
        inv = inverse
    spacing = 1.0 / np.linalg.norm(inv.T, axis=1)
    counts = np.where(mask, 1 + np.floor(reach_f / spacing).astype(int), 0)
    ranges = [
        np.arange(-int(count), int(count) + 1, dtype=int) for count in counts
    ]
    grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid.astype(float) @ full


def _kd_workers(workers: int) -> int:
    """Translate our ``workers`` convention (<=0 means all cores) for scipy."""
    workers = int(workers)
    return -1 if workers <= 0 else workers


def _flatten_hits(
    hits: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten per-point hit lists into ``(i, j, counts)`` arrays."""
    counts = np.fromiter((len(h) for h in hits), dtype=np.intp, count=len(hits))
    total = int(counts.sum())
    if total == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, counts
    i = np.repeat(np.arange(len(hits), dtype=np.intp), counts)
    j = np.fromiter(
        itertools.chain.from_iterable(hits), dtype=np.intp, count=total
    )
    return i, j, counts


def _chunked_distances_and_filter(
    p1: np.ndarray,
    p2: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    cutoff: float,
    *,
    orig2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Euclidean distances for pairs ``(i, j)`` in bounded chunks."""
    total = len(i)
    if total == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=float)
    cutoff2 = cutoff * cutoff
    if total <= _DIST_CHUNK:
        diff = p2[j] - p1[i]
        d2 = np.einsum("ij,ij->i", diff, diff)
        keep = d2 <= cutoff2
        d = np.sqrt(d2[keep])
        j_out = orig2[j[keep]] if orig2 is not None else j[keep]
        return i[keep], j_out, d
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    d_parts: list[np.ndarray] = []
    for s in range(0, total, _DIST_CHUNK):
        e = min(s + _DIST_CHUNK, total)
        ii = i[s:e]
        jj = j[s:e]
        diff = p2[jj] - p1[ii]
        d2 = np.einsum("ij,ij->i", diff, diff)
        keep = d2 <= cutoff2
        if np.any(keep):
            i_parts.append(ii[keep])
            j_parts.append(orig2[jj[keep]] if orig2 is not None else jj[keep])
            d_parts.append(np.sqrt(d2[keep]))
    if not i_parts:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=float)
    return (
        np.concatenate(i_parts),
        np.concatenate(j_parts),
        np.concatenate(d_parts),
    )


def _collapse_closest_pairs(
    i: np.ndarray,
    j: np.ndarray,
    d: np.ndarray,
    n_targets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the shortest periodic image for each ``(i, j)`` pair."""
    if i.size <= 1:
        return i, j, d
    key = i.astype(np.int64) * int(n_targets) + j.astype(np.int64)
    order = np.lexsort((d, key))
    key_sorted = key[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = key_sorted[1:] != key_sorted[:-1]
    sel = order[first]
    return i[sel], j[sel], d[sel]


def _reduce_for_ghosts(
    full: np.ndarray, periodic: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return a Minkowski-reduced work cell and its inverse for ghost tiling."""
    if _is_orthorhombic_axes(full, periodic):
        return full, np.linalg.inv(full)
    pbc_arg = cast(Any, tuple(bool(x) for x in periodic))
    rcell_raw, _ = minkowski_reduce(full, pbc=pbc_arg)
    rcell = np.asarray(rcell_raw, dtype=float)
    return rcell, np.linalg.inv(rcell)


def _wrap_with_ghosts(
    points: np.ndarray,
    full: np.ndarray,
    periodic: np.ndarray,
    cutoff: float,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Wrap ``points`` into a reduced cell and generate boundary-skin ghosts.

    Returns ``(wrapped_pos, all_pts, orig, ghost_shifts, work_cell, inv_work)``.
    ``ghost_shifts`` has shape ``(len(all_pts) - n, 3)`` of integer shifts for
    the ghost atoms only.
    """
    n = len(points)
    work_cell, inv_work = _reduce_for_ghosts(full, periodic)
    frac = points @ inv_work
    wrapped_frac = np.where(periodic, frac % 1.0, frac)
    wrapped_pos = wrapped_frac @ work_cell
    empty_shifts = np.empty((0, 3), dtype=np.int64)
    if not np.any(periodic):
        return (
            wrapped_pos,
            wrapped_pos,
            np.arange(n, dtype=np.intp),
            empty_shifts,
            work_cell,
            inv_work,
        )

    recip_norms = np.linalg.norm(inv_work, axis=0)
    skin = np.where(periodic, cutoff * recip_norms + 1e-7, 0.0)
    shifts = lattice_shifts(work_cell, periodic, cutoff + 1e-6)

    pts_list = [wrapped_pos]
    orig_list = [np.arange(n, dtype=np.intp)]
    shift_list: list[np.ndarray] = []
    for s in shifts:
        if not np.any(s):
            continue
        mask = np.ones(n, dtype=bool)
        for k in range(3):
            if not periodic[k]:
                continue
            sk = float(s[k])
            if sk > 0:
                mask &= wrapped_frac[:, k] <= 1.0 + skin[k] - sk
            elif sk < 0:
                mask &= wrapped_frac[:, k] >= -skin[k] - sk
        idx = np.flatnonzero(mask)
        if idx.size:
            pts_list.append(wrapped_pos[idx] + (s @ work_cell))
            orig_list.append(idx)
            s_int = s.astype(np.int64)
            shift_list.append(
                np.broadcast_to(s_int, (len(idx), 3)).copy()
            )
    if len(pts_list) == 1:
        return (
            wrapped_pos,
            wrapped_pos,
            orig_list[0],
            empty_shifts,
            work_cell,
            inv_work,
        )
    return (
        wrapped_pos,
        np.vstack(pts_list),
        np.concatenate(orig_list),
        np.vstack(shift_list),
        work_cell,
        inv_work,
    )


class MICKDTree:
    """Reusable ghost-image ``KDTree`` for repeated MIC distance queries.

    Handles non-periodic, fully periodic triclinic and mixed-PBC cells while
    keeping only the small boundary skin of ghost atoms needed for ``cutoff``.
    """

    __slots__ = (
        "_all_pts",
        "_cell_matches_work",
        "_full",
        "_inv_work",
        "_orig",
        "_periodic",
        "_tree",
        "_work_cell",
        "cutoff",
        "natoms",
    )

    def __init__(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        pbc: np.ndarray | bool | None = None,
        cutoff: float = 6.0,
    ) -> None:
        pos = np.asarray(positions, dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                f"positions must have shape (n, 3); got {pos.shape}."
            )
        self.natoms = len(pos)
        self.cutoff = float(cutoff)
        if self.cutoff < 0:
            raise ValueError(f"cutoff must be non-negative; got {cutoff}.")
        cell_array, periodic = _normalize_cell_pbc(cell, pbc)
        if not np.isfinite(self.cutoff) and np.any(periodic):
            raise ValueError("cutoff must be finite for periodic queries.")
        self._periodic = periodic
        if self.natoms == 0:
            self._full: np.ndarray | None = (
                complete_cell(cell_array, periodic)
                if np.any(periodic)
                else None
            )
            self._work_cell: np.ndarray | None = None
            self._inv_work: np.ndarray | None = None
            self._cell_matches_work = True
            self._all_pts = pos
            self._orig = np.empty(0, dtype=np.intp)
            self._tree: KDTree | None = None
            return

        if np.any(periodic):
            full = complete_cell(cell_array, periodic)
            ortho_cell = _orthogonal_periodic_cell(cell_array, periodic)
            self._full = full
            _, all_pts, orig, _, work_cell, inv_work = _wrap_with_ghosts(
                pos, ortho_cell, periodic, self.cutoff
            )
            self._work_cell = work_cell
            self._inv_work = inv_work
            per_match = bool(
                np.allclose(
                    work_cell[periodic], full[periodic], atol=1e-12, rtol=0.0
                )
            )
            if per_match and not bool(np.all(periodic)):
                # Only treat input already wrapped in ``full`` as wrapped in
                # ``work_cell`` when non-periodic axes are orthogonal to the
                # periodic plane (so periodic fractional coords coincide).
                cross = full[~periodic] @ full[periodic].T
                per_match = bool(np.allclose(cross, 0.0, atol=1e-12, rtol=0.0))
            self._cell_matches_work = per_match
            self._all_pts = all_pts
            self._orig = orig
        else:
            self._full = None
            self._work_cell = None
            self._inv_work = None
            self._cell_matches_work = True
            self._all_pts = pos
            self._orig = np.arange(self.natoms, dtype=np.intp)
        self._tree = KDTree(self._all_pts)

    @property
    def periodic(self) -> bool:
        """Whether any axis is periodic."""
        return bool(np.any(self._periodic))

    @property
    def pbc(self) -> np.ndarray:
        """Per-axis boolean periodic flags."""
        return self._periodic

    @property
    def cell(self) -> np.ndarray | None:
        """Completed full-rank ``(3, 3)`` cell, or ``None`` if non-periodic."""
        return self._full

    @property
    def image_owners(self) -> np.ndarray:
        """Read-only mapping from internal ghost-tree index to atom index."""
        view = self._orig.view()
        view.setflags(write=False)
        return view

    @property
    def kdtree(self) -> KDTree | None:
        """Underlying ``scipy.spatial.KDTree`` over wrapped + ghost points."""
        return self._tree

    @property
    def work_cell(self) -> np.ndarray | None:
        """Read-only Minkowski-reduced working cell used for ghost tiling."""
        if self._work_cell is None:
            return None
        view = self._work_cell.view()
        view.setflags(write=False)
        return view

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap Cartesian ``positions`` into the work cell on periodic axes."""
        pts = np.asarray(positions, dtype=float)
        if self._work_cell is None or self._inv_work is None:
            return pts
        frac = pts @ self._inv_work
        wrapped_frac = np.where(self._periodic, frac % 1.0, frac)
        return wrapped_frac @ self._work_cell

    def query_points(
        self,
        p1: np.ndarray,
        cutoff: float | None = None,
        *,
        workers: int = 1,
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return closest MIC pairs ``(i, j, d)`` between ``p1`` and tree.

        Args:
            p1: ``(m, 3)`` query coordinates.
            cutoff: Search radius (``<= self.cutoff``). Defaults to
                ``self.cutoff``.
            workers: Threads passed to ``KDTree.query_ball_point``.
            wrapped: Set ``True`` if ``p1`` was already wrapped via
                :meth:`wrap`.
        """
        p1_arr = np.asarray(p1, dtype=float)
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(f"p1 must have shape (m, 3); got {p1_arr.shape}.")
        q_cut = self.cutoff if cutoff is None else float(cutoff)
        if q_cut < 0 or self.natoms == 0 or len(p1_arr) == 0:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty, np.empty(0, dtype=float)
        if q_cut > self.cutoff + 1e-12:
            raise ValueError(
                f"Query cutoff {q_cut} exceeds MICKDTree cutoff {self.cutoff}."
            )
        q_pts = (
            p1_arr
            if (wrapped and self._cell_matches_work)
            else self.wrap(p1_arr)
        )
        assert self._tree is not None
        kd_w = _kd_workers(workers)
        if kd_w == 1 and len(q_pts) >= 64 and np.isfinite(q_cut):
            pairs = KDTree(q_pts).sparse_distance_matrix(
                self._tree, q_cut, output_type="ndarray"
            )
            i_f = np.asarray(pairs["i"], dtype=np.intp)
            idx_all = np.asarray(pairs["j"], dtype=np.intp)
            d_f = np.asarray(pairs["v"], dtype=float)
            j_f = self._orig[idx_all]
        else:
            hits = self._tree.query_ball_point(q_pts, r=q_cut, workers=kd_w)
            i, idx_all, _ = _flatten_hits(hits)
            if i.size == 0:
                empty = np.empty(0, dtype=np.intp)
                return empty, empty, np.empty(0, dtype=float)
            i_f, j_f, d_f = _chunked_distances_and_filter(
                q_pts, self._all_pts, i, idx_all, q_cut, orig2=self._orig
            )
        if not self.periodic or len(self._all_pts) == self.natoms:
            return i_f, j_f, d_f
        return _collapse_closest_pairs(i_f, j_f, d_f, self.natoms)

    def query_all_images(
        self,
        p1: np.ndarray,
        cutoff: float | None = None,
        *,
        workers: int = 1,
        wrapped: bool = False,
        vector_convention: Literal[
            "target_minus_query", "query_minus_target"
        ] = "target_minus_query",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return every periodic image within ``cutoff`` with displacements.

        Args:
            p1: ``(m, 3)`` query coordinates.
            cutoff: Search radius (``<= self.cutoff``).
            workers: Threads passed to ``KDTree.query_ball_point``.
            wrapped: Set ``True`` if ``p1`` was already wrapped via
                :meth:`wrap`.
            vector_convention: Sign convention for returned displacements:
                ``"target_minus_query"`` (default) gives
                ``target_image - query_point``; ``"query_minus_target"`` gives
                ``query_point - target_image``.

        Returns:
            ``(i, j_orig, d, displacements)``.
        """
        if vector_convention not in (
            "target_minus_query",
            "query_minus_target",
        ):
            raise ValueError(
                f"Unknown vector_convention={vector_convention!r}."
            )
        p1_arr = np.asarray(p1, dtype=float)
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(f"p1 must have shape (m, 3); got {p1_arr.shape}.")
        q_cut = self.cutoff if cutoff is None else float(cutoff)
        if q_cut < 0 or self.natoms == 0 or len(p1_arr) == 0:
            empty = np.empty(0, dtype=np.intp)
            return (
                empty,
                empty,
                np.empty(0, dtype=float),
                np.empty((0, 3), dtype=float),
            )
        if q_cut > self.cutoff + 1e-12:
            raise ValueError(
                f"Query cutoff {q_cut} exceeds MICKDTree cutoff {self.cutoff}."
            )
        q_pts = (
            p1_arr
            if (wrapped and self._cell_matches_work)
            else self.wrap(p1_arr)
        )
        assert self._tree is not None
        hits = self._tree.query_ball_point(
            q_pts, r=q_cut, workers=_kd_workers(workers)
        )
        i, idx_all, _ = _flatten_hits(hits)
        if i.size == 0:
            empty = np.empty(0, dtype=np.intp)
            return (
                empty,
                empty,
                np.empty(0, dtype=float),
                np.empty((0, 3), dtype=float),
            )
        if vector_convention == "target_minus_query":
            disp = self._all_pts[idx_all] - q_pts[i]
        else:
            disp = q_pts[i] - self._all_pts[idx_all]
        d2 = np.einsum("ij,ij->i", disp, disp)
        keep = d2 <= q_cut * q_cut
        return (
            i[keep],
            self._orig[idx_all[keep]],
            np.sqrt(d2[keep]),
            disp[keep],
        )

    def query_nearest(
        self,
        p1: np.ndarray,
        k: int = 1,
        *,
        distance_upper_bound: float = np.inf,
        workers: int = 1,
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return up to ``k`` nearest unique MIC neighbors for each query point.

        Uses ``scipy.spatial.KDTree.query`` with ``distance_upper_bound`` for
        $O(\\log N)$ branch-and-bound pruning.

        Args:
            p1: ``(m, 3)`` (or ``(3,)``) query Cartesian coordinates.
            k: Number of nearest unique target atoms to return (``>= 1``).
            distance_upper_bound: Maximum search distance (defaults to
                ``self.cutoff`` when periodic and ``np.inf`` is passed).
            workers: Threads passed to ``KDTree.query``.
            wrapped: Set ``True`` if ``p1`` was already wrapped via
                :meth:`wrap`.

        Returns:
            ``(distances, indices)`` of shape ``(m,)`` when ``k == 1`` and
            ``p1`` is 2D (or ``(m, k)`` when ``k > 1``; scalar / ``(k,)`` when
            ``p1`` is 1D). Missing entries carry distance ``np.inf`` and index
            ``-1``.
        """
        k_int = int(k)
        if k_int < 1:
            raise ValueError(f"k must be >= 1; got {k}.")
        p1_raw = np.asarray(p1, dtype=float)
        single = p1_raw.ndim == 1
        p1_arr = p1_raw.reshape(1, 3) if single else p1_raw
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(
                f"p1 must have shape (m, 3) or (3,); got {p1_raw.shape}."
            )
        m = len(p1_arr)
        bound = float(distance_upper_bound)
        if self.periodic:
            if not np.isfinite(bound):
                bound = self.cutoff
            elif bound > self.cutoff + 1e-12:
                raise ValueError(
                    f"distance_upper_bound {bound} exceeds MICKDTree cutoff "
                    f"{self.cutoff}."
                )
        if m == 0 or self.natoms == 0 or bound < 0.0:
            if k_int == 1:
                d_out = np.full(m, np.inf, dtype=float)
                i_out = np.full(m, -1, dtype=np.intp)
                if single:
                    return np.asarray(d_out[0]), np.asarray(i_out[0])
                return d_out, i_out
            d_out = np.full((m, k_int), np.inf, dtype=float)
            i_out = np.full((m, k_int), -1, dtype=np.intp)
            return (d_out[0], i_out[0]) if single else (d_out, i_out)

        q_pts = (
            p1_arr
            if (wrapped and self._cell_matches_work)
            else self.wrap(p1_arr)
        )
        assert self._tree is not None
        kd_w = _kd_workers(workers)
        n_tree = len(self._all_pts)
        # scipy's distance_upper_bound is strict (<); pad by 1e-12 so points
        # at exact distance == bound are included, then filter <= bound.
        if self.periodic:
            q_ub = min(self.cutoff + 1e-9, bound + 1e-12)
        elif np.isfinite(bound):
            q_ub = bound + 1e-12
        else:
            q_ub = np.inf

        if k_int == 1 or not self.periodic or n_tree == self.natoms:
            k_eff = min(k_int, n_tree)
            dists_raw, raw_idx = self._tree.query(
                q_pts,
                k=k_eff,
                distance_upper_bound=q_ub,
                workers=kd_w,
            )
            dists_arr = np.asarray(dists_raw, dtype=float)
            idx_arr = np.asarray(raw_idx, dtype=np.intp)
            valid = idx_arr < n_tree
            if np.isfinite(bound):
                valid &= dists_arr <= bound + 1e-12
            mapped = np.full(idx_arr.shape, -1, dtype=np.intp)
            if np.any(valid):
                mapped[valid] = self._orig[idx_arr[valid]]
            dists_arr = np.where(valid, dists_arr, np.inf)
            if k_int > k_eff:
                d_pad = np.full((m, k_int), np.inf, dtype=float)
                i_pad = np.full((m, k_int), -1, dtype=np.intp)
                if k_eff == 1:
                    d_pad[:, 0] = dists_arr
                    i_pad[:, 0] = mapped
                else:
                    d_pad[:, :k_eff] = dists_arr
                    i_pad[:, :k_eff] = mapped
                dists_arr, mapped = d_pad, i_pad
            if single:
                return dists_arr[0], mapped[0]
            return dists_arr, mapped

        # Periodic k > 1: deduplicate periodic images of the same original atom,
        # adaptively doubling k_probe for rows that hit duplicate images before
        # filling k unique owners.
        d_out = np.full((m, k_int), np.inf, dtype=float)
        i_out = np.full((m, k_int), -1, dtype=np.intp)
        k_probe = min(n_tree, max(k_int * 4, k_int + 8))
        pending_rows = np.arange(m, dtype=np.intp)
        while pending_rows.size > 0:
            dists_raw, raw_idx = self._tree.query(
                q_pts[pending_rows],
                k=k_probe,
                distance_upper_bound=q_ub,
                workers=kd_w,
            )
            dists_2d = np.asarray(dists_raw, dtype=float).reshape(
                len(pending_rows), k_probe
            )
            idx_2d = np.asarray(raw_idx, dtype=np.intp).reshape(
                len(pending_rows), k_probe
            )
            still_incomplete: list[int] = []
            for local_r, row in enumerate(pending_rows):
                seen: set[int] = set()
                filled = 0
                exhausted = False
                for col in range(k_probe):
                    ridx = int(idx_2d[local_r, col])
                    if ridx >= n_tree:
                        exhausted = True
                        break
                    dist_val = float(dists_2d[local_r, col])
                    if np.isfinite(bound) and dist_val > bound + 1e-12:
                        exhausted = True
                        break
                    orig_j = int(self._orig[ridx])
                    if orig_j in seen:
                        continue
                    seen.add(orig_j)
                    d_out[row, filled] = dist_val
                    i_out[row, filled] = orig_j
                    filled += 1
                    if filled == k_int:
                        break
                if filled < k_int and not exhausted and k_probe < n_tree:
                    still_incomplete.append(int(row))
            if not still_incomplete:
                break
            pending_rows = np.asarray(still_incomplete, dtype=np.intp)
            k_probe = min(n_tree, k_probe * 2)
        if single:
            return d_out[0], i_out[0]
        return d_out, i_out

    def has_any_within(
        self,
        p1: np.ndarray,
        radii: float | np.ndarray,
        *,
        exclude_indices: np.ndarray
        | list[int]
        | tuple[int, ...]
        | set[int]
        | None = None,
        wrapped: bool = False,
        strict: bool = False,
        workers: int = 1,
    ) -> bool:
        """Return True if any point in ``p1`` has a neighbor within ``radii``.

        Uses branch-and-bound ``KDTree.query(..., distance_upper_bound=...)``
        for $O(\\log N)$ early-exit clash detection.

        Args:
            p1: ``(m, 3)`` (or ``(3,)``) query coordinates.
            radii: Scalar radius or ``(m,)`` per-query distance threshold.
            exclude_indices: Optional target atom indices to ignore.
            wrapped: Set ``True`` if ``p1`` was already wrapped via
                :meth:`wrap`.
            strict: Use strict ``<`` comparison when True, ``<=`` when False.
            workers: Threads passed to ``KDTree.query``.
        """
        p1_raw = np.asarray(p1, dtype=float)
        p1_arr = p1_raw.reshape(1, 3) if p1_raw.ndim == 1 else p1_raw
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(
                f"p1 must have shape (m, 3) or (3,); got {p1_raw.shape}."
            )
        m = len(p1_arr)
        if m == 0 or self.natoms == 0:
            return False

        r_arr = np.asarray(radii, dtype=float)
        if r_arr.ndim == 0:
            r_vec = np.full(m, float(r_arr), dtype=float)
        else:
            r_vec = r_arr.reshape(-1)
            if len(r_vec) != m:
                raise ValueError(
                    f"radii length {len(r_vec)} does not match p1 length {m}."
                )
        max_r = float(np.max(r_vec))
        if max_r < 0.0 or (strict and max_r <= 0.0):
            return False
        if self.periodic and max_r > self.cutoff + 1e-12:
            raise ValueError(
                f"Query radius {max_r} exceeds MICKDTree cutoff {self.cutoff}."
            )

        q_pts = (
            p1_arr
            if (wrapped and self._cell_matches_work)
            else self.wrap(p1_arr)
        )
        assert self._tree is not None
        kd_w = _kd_workers(workers)
        n_tree = len(self._all_pts)
        # scipy's distance_upper_bound is strict (<), so add tiny epsilon for <=
        ub = (
            max_r
            if strict
            else min(self.cutoff + 1e-9, max_r + 1e-12)
            if self.periodic
            else max_r + 1e-12
        )
        dists, raw_idx = self._tree.query(
            q_pts, k=1, distance_upper_bound=ub, workers=kd_w
        )
        dists = np.asarray(dists, dtype=float).reshape(m)
        raw_idx = np.asarray(raw_idx, dtype=np.intp).reshape(m)
        within = (
            (raw_idx < n_tree) & (dists < r_vec)
            if strict
            else (raw_idx < n_tree) & (dists <= r_vec + 1e-12)
        )
        if not np.any(within):
            return False
        if exclude_indices is None:
            return True

        excl = {int(x) for x in exclude_indices}
        if not excl:
            return True
        hit_rows = np.flatnonzero(within)
        for row in hit_rows:
            orig_j = int(self._orig[int(raw_idx[row])])
            if orig_j not in excl:
                return True
        # Every k=1 hit was an excluded atom; inspect remaining neighbors only
        # for those rows.
        for row in hit_rows:
            r_i = float(r_vec[row])
            if r_i < 0.0 or (strict and r_i <= 0.0):
                continue
            cand = self._tree.query_ball_point(
                q_pts[row], r=r_i if strict else (r_i + 1e-12)
            )
            for c_idx in cand:
                if int(self._orig[c_idx]) in excl:
                    continue
                if not strict:
                    return True
                diff = self._all_pts[c_idx] - q_pts[row]
                if float(np.dot(diff, diff)) < r_i * r_i:
                    return True
        return False


PeriodicImageTree = MICKDTree


def aabb_mic_candidates(
    positions: np.ndarray,
    seeds: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Return atom indices that may lie within ``cutoff`` of any seed.

    Uses a zero-KD-tree vectorized box / Cauchy-Schwarz fractional filter
    guaranteed to have zero false negatives for non-periodic, orthogonal
    or triclinic cells.
    """
    n = len(positions)
    cutoff_f = float(cutoff)
    if n == 0 or len(seeds) == 0 or cutoff_f < 0.0:
        return np.empty(0, dtype=np.intp)
    periodic = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
    if not np.isfinite(cutoff_f) and np.any(periodic):
        raise ValueError("cutoff must be finite for periodic queries.")
    cutoff = cutoff_f
    if not np.any(periodic):
        lo = seeds.min(axis=0) - cutoff - 1e-6
        hi = seeds.max(axis=0) + cutoff + 1e-6
        mask = (
            (positions[:, 0] >= lo[0])
            & (positions[:, 0] <= hi[0])
            & (positions[:, 1] >= lo[1])
            & (positions[:, 1] <= hi[1])
            & (positions[:, 2] >= lo[2])
            & (positions[:, 2] <= hi[2])
        )
        return np.flatnonzero(mask)
    if len(seeds) > 64:
        try:
            tree = MICKDTree(
                positions, cell=cell, pbc=periodic, cutoff=cutoff + 1e-6
            )
        except (ValueError, np.linalg.LinAlgError):
            return np.arange(n, dtype=np.intp)
        assert tree._tree is not None
        hits = tree._tree.query_ball_point(tree.wrap(seeds), r=cutoff + 1e-6)
        _, idx_all, _ = _flatten_hits(hits)
        if idx_all.size == 0:
            return np.empty(0, dtype=np.intp)
        return np.unique(tree._orig[idx_all])
    try:
        full = _orthogonal_periodic_cell(cell, periodic)
        inv_full = np.linalg.inv(full)
    except (ValueError, np.linalg.LinAlgError):
        return np.arange(n, dtype=np.intp)
    recip_norms = np.linalg.norm(inv_full, axis=0)
    df = cutoff * recip_norms + 1e-6
    f_all = positions @ inv_full
    f_seed = seeds @ inv_full
    active = np.arange(n, dtype=np.intp)
    axis_order = [k for k in range(3) if not periodic[k]] + [
        k for k in range(3) if periodic[k]
    ]
    for k in axis_order:
        if len(active) == 0:
            break
        fk = f_all[active, k]
        sk = f_seed[:, k]
        if not periodic[k]:
            lo_k = float(sk.min()) - float(df[k])
            hi_k = float(sk.max()) + float(df[k])
            keep = (fk >= lo_k) & (fk <= hi_k)
        else:
            if float(df[k]) >= 0.5:
                continue
            fk_w = fk % 1.0
            sk_w = sk % 1.0
            diff = np.abs(((fk_w[:, None] - sk_w[None, :] + 0.5) % 1.0) - 0.5)
            keep = np.any(diff <= float(df[k]), axis=1)
        active = active[keep]
    return active


def _all_mic_pairs(
    p1: np.ndarray,
    p2: np.ndarray,
    cell_array: np.ndarray,
    periodic: np.ndarray,
    cutoff: float,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(i, j, d, has_ghosts)`` for every image within ``cutoff``."""
    m, n = len(p1), len(p2)
    empty_i = np.empty(0, dtype=np.intp)
    if m == 0 or n == 0 or cutoff < 0:
        return empty_i, empty_i, np.empty(0, dtype=float), False

    kd_workers = _kd_workers(workers)
    if not np.any(periodic):
        tree = KDTree(p2)
        if kd_workers == 1 and m >= 64 and np.isfinite(cutoff):
            pairs = KDTree(p1).sparse_distance_matrix(
                tree, cutoff, output_type="ndarray"
            )
            return (
                np.asarray(pairs["i"], dtype=np.intp),
                np.asarray(pairs["j"], dtype=np.intp),
                np.asarray(pairs["v"], dtype=float),
                False,
            )
        hits = tree.query_ball_point(p1, r=cutoff, workers=kd_workers)
        i, j, _ = _flatten_hits(hits)
        ii, jj, dd = _chunked_distances_and_filter(p1, p2, i, j, cutoff)
        return ii, jj, dd, False

    full = _orthogonal_periodic_cell(cell_array, periodic)
    _, all_pts, orig2, _, work_cell, inv_work = _wrap_with_ghosts(
        p2, full, periodic, cutoff
    )
    frac1 = p1 @ inv_work
    w1 = np.where(periodic, frac1 % 1.0, frac1) @ work_cell
    tree = KDTree(all_pts)
    has_ghosts = len(all_pts) > n
    if kd_workers == 1 and m >= 64 and np.isfinite(cutoff):
        pairs = KDTree(w1).sparse_distance_matrix(
            tree, cutoff, output_type="ndarray"
        )
        return (
            np.asarray(pairs["i"], dtype=np.intp),
            orig2[np.asarray(pairs["j"], dtype=np.intp)],
            np.asarray(pairs["v"], dtype=float),
            has_ghosts,
        )
    hits = tree.query_ball_point(w1, r=cutoff, workers=kd_workers)
    i, idx_all, _ = _flatten_hits(hits)
    ii, jj, dd = _chunked_distances_and_filter(
        w1, all_pts, i, idx_all, cutoff, orig2=orig2
    )
    return ii, jj, dd, has_ghosts


def mic_pairs_within(
    p1: np.ndarray,
    p2: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    cutoff: float = 6.0,
    *,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find closest minimum-image distances between ``p1`` and ``p2``.

    Handles non-periodic systems, fully periodic triclinic cells and mixed
    PBC (e.g. slabs with ``pbc=[True, True, False]``).
    """
    p1_arr = np.asarray(p1, dtype=float)
    p2_arr = np.asarray(p2, dtype=float)
    if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
        raise ValueError(f"p1 must have shape (m, 3); got {p1_arr.shape}.")
    if p2_arr.ndim != 2 or p2_arr.shape[1] != 3:
        raise ValueError(f"p2 must have shape (n, 3); got {p2_arr.shape}.")
    cutoff = float(cutoff)
    cell_array, periodic = _normalize_cell_pbc(cell, pbc)
    if not np.isfinite(cutoff) and np.any(periodic):
        raise ValueError("cutoff must be finite for periodic queries.")
    i, j, d, has_ghosts = _all_mic_pairs(
        p1_arr, p2_arr, cell_array, periodic, cutoff, workers
    )
    if not has_ghosts:
        return i, j, d
    return _collapse_closest_pairs(i, j, d, len(p2_arr))


def mic_self_pairs_within(
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    cutoff: float = 6.0,
    *,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all undirected periodic/non-periodic point pairs within ``cutoff``.

    Preserves distinct periodic images (including half-space self-images
    ``i == j`` with lexicographically positive lattice shift so each
    undirected image pair is counted once).
    """
    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (n, 3); got {pos.shape}.")
    n = len(pos)
    cutoff = float(cutoff)
    cell_array, periodic = _normalize_cell_pbc(cell, pbc)
    if not np.isfinite(cutoff) and np.any(periodic):
        raise ValueError("cutoff must be finite for periodic queries.")
    empty_i = np.empty(0, dtype=np.intp)
    if n == 0 or cutoff < 0:
        return empty_i, empty_i, np.empty(0, dtype=float)

    if not np.any(periodic):
        tree = KDTree(pos)
        pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
        if len(pairs) == 0:
            return empty_i, empty_i, np.empty(0, dtype=float)
        i = pairs[:, 0].astype(np.intp, copy=False)
        j = pairs[:, 1].astype(np.intp, copy=False)
        return _chunked_distances_and_filter(pos, pos, i, j, cutoff)

    full = _orthogonal_periodic_cell(cell_array, periodic)
    w, all_pts, orig, ghost_shifts, _, _ = _wrap_with_ghosts(
        pos, full, periodic, cutoff
    )
    tree_base = KDTree(w)
    pairs0 = tree_base.query_pairs(r=cutoff, output_type="ndarray")
    i0 = pairs0[:, 0].astype(np.intp, copy=False)
    j0 = pairs0[:, 1].astype(np.intp, copy=False)
    i0_f, j0_f, d0_f = _chunked_distances_and_filter(w, w, i0, j0, cutoff)
    i_parts = [i0_f]
    j_parts = [j0_f]
    d_parts = [d0_f]

    if len(all_pts) > n:
        ghost_pts = all_pts[n:]
        ghost_orig = orig[n:]
        kd_workers = _kd_workers(workers)
        hits = tree_base.query_ball_point(
            ghost_pts, r=cutoff, workers=kd_workers
        )
        g_idx, b_idx, _ = _flatten_hits(hits)
        if g_idx.size:
            og = ghost_orig[g_idx]
            gs = ghost_shifts[g_idx]
            pos_half = (
                (gs[:, 0] > 0)
                | ((gs[:, 0] == 0) & (gs[:, 1] > 0))
                | ((gs[:, 0] == 0) & (gs[:, 1] == 0) & (gs[:, 2] > 0))
            )
            keep_dir = (b_idx < og) | ((b_idx == og) & pos_half)
            b_idx = b_idx[keep_dir]
            g_idx = g_idx[keep_dir]
            b_f, g_f, d1_f = _chunked_distances_and_filter(
                w, ghost_pts, b_idx, g_idx, cutoff, orig2=ghost_orig
            )
            i_parts.append(b_f)
            j_parts.append(g_f)
            d_parts.append(d1_f)

    return (
        np.concatenate(i_parts),
        np.concatenate(j_parts),
        np.concatenate(d_parts),
    )
