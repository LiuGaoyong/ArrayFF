"""Minimum-image neighbour and distance queries with arbitrary PBC.

Provides a unified ghost-image ``cKDTree`` implementation and cached
minimum-image displacement helpers handling non-periodic structures, fully
periodic triclinic cells, singular low-dimensional cells and mixed PBC
(such as slabs with ``pbc=[True, True, False]``).
"""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
from ase.geometry import (
    complete_cell as _ase_complete_cell,
)
from ase.geometry import (
    minkowski_reduce,
    wrap_positions,
)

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
_REDUCED: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
_REDUCED_LIMIT = 64


def _is_orthorhombic(cell: np.ndarray, tol: float = 1e-10) -> bool:
    """Return whether ``cell`` is diagonal with positive lengths."""
    off = cell - np.diag(np.diag(cell))
    return bool(np.all(np.abs(off) < tol) and np.all(np.diag(cell) > tol))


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


def _reduced_cell(
    cell: np.ndarray, pbc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cached Minkowski-reduced cell and its Voronoi translations."""
    key = cell.tobytes() + pbc.tobytes()
    hit = _REDUCED.get(key)
    if hit is not None:
        return hit
    rcell, _ = minkowski_reduce(_ase_complete_cell(cell), pbc=pbc)
    ranges = [np.arange(-1 * int(p), int(p) + 1) for p in pbc]
    hkls = np.array([(0, 0, 0), *itertools.product(*ranges)])
    if len(_REDUCED) >= _REDUCED_LIMIT:
        _REDUCED.clear()
    _REDUCED[key] = (rcell, hkls @ rcell)
    return _REDUCED[key]


def _general_mic(
    v: np.ndarray, cell: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    """Return ``ase.geometry.find_mic(v, cell, axes)[0]`` using a cell cache."""
    pbc = np.asarray(cell, dtype=bool).any(1) & np.asarray(axes, dtype=bool)
    if not pbc.any() or len(v) == 0:
        return v.copy()
    if pbc.all():
        frac = np.linalg.solve(cell.T, v.T).T
        frac -= np.floor(frac + 0.5)
        vmin = frac @ cell
        lengths = np.linalg.norm(cell, axis=1)
        if (np.linalg.norm(vmin, axis=1) < 0.5 * lengths.min()).all():
            return vmin
    rcell, vrvecs = _reduced_cell(cell, pbc)
    positions = wrap_positions(v, rcell, pbc=pbc, eps=0)
    x = positions + vrvecs[:, None]
    indices = np.argmin(np.linalg.norm(x, axis=2), axis=0)
    return x[indices, np.arange(len(positions)), :]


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
    full = complete_cell(c, axes)
    if _is_orthorhombic(full):
        lengths = np.diag(full)
        out = v.copy()
        for axis in np.flatnonzero(axes):
            length = lengths[axis]
            out[..., axis] -= length * np.round(out[..., axis] / length)
        return out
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
    reciprocal = np.linalg.inv(cell).T
    nmax = np.ceil(reach * np.linalg.norm(reciprocal, axis=1) + 0.5)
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
    matrix, mask = _normalize_cell_pbc(cell, pbc)
    if not mask.any():
        return np.zeros((1, 3), dtype=float)
    if inverse is None:
        full = complete_cell(matrix, mask)
        inv = np.linalg.inv(full)
    else:
        full = matrix
        inv = inverse
    spacing = 1.0 / np.linalg.norm(inv.T, axis=1)
    counts = np.where(
        mask, 1 + np.ceil(float(reach) / spacing).astype(int), 0
    )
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
    j = np.fromiter((x for h in hits for x in h), dtype=np.intp, count=total)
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
    if total <= _DIST_CHUNK:
        d = np.linalg.norm(p2[j] - p1[i], axis=1)
        keep = d <= cutoff
        j_out = orig2[j[keep]] if orig2 is not None else j[keep]
        return i[keep], j_out, d[keep]
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    d_parts: list[np.ndarray] = []
    for s in range(0, total, _DIST_CHUNK):
        e = min(s + _DIST_CHUNK, total)
        ii = i[s:e]
        jj = j[s:e]
        d = np.linalg.norm(p2[jj] - p1[ii], axis=1)
        keep = d <= cutoff
        if np.any(keep):
            i_parts.append(ii[keep])
            j_parts.append(orig2[jj[keep]] if orig2 is not None else jj[keep])
            d_parts.append(d[keep])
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
    if i.size == 0:
        return i, j, d
    key = i.astype(np.int64) * int(n_targets) + j.astype(np.int64)
    order = np.lexsort((d, key))
    key_sorted = key[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = key_sorted[1:] != key_sorted[:-1]
    sel = order[first]
    return i[sel], j[sel], d[sel]


def _wrap_with_ghosts(
    points: np.ndarray,
    full: np.ndarray,
    periodic: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap ``points`` and generate boundary-skin periodic ghost images."""
    n = len(points)
    inv_full = np.linalg.inv(full)
    frac = points @ inv_full
    wrapped_frac = np.where(periodic, frac % 1.0, frac)
    wrapped_pos = wrapped_frac @ full
    if not np.any(periodic):
        return wrapped_pos, wrapped_pos, np.arange(n, dtype=np.intp)

    recip_norms = np.linalg.norm(inv_full, axis=0)
    skin = np.where(periodic, cutoff * recip_norms + 1e-7, 0.0)
    shifts = lattice_shifts(full, periodic, cutoff + 1e-6)

    pts_list = [wrapped_pos]
    orig_list = [np.arange(n, dtype=np.intp)]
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
            pts_list.append(wrapped_pos[idx] + (s @ full))
            orig_list.append(idx)
    if len(pts_list) == 1:
        return wrapped_pos, wrapped_pos, orig_list[0]
    return wrapped_pos, np.vstack(pts_list), np.concatenate(orig_list)


class MICKDTree:
    """Reusable ghost-image ``cKDTree`` for repeated MIC distance queries.

    Handles non-periodic, fully periodic triclinic and mixed-PBC cells while
    keeping only the small boundary skin of ghost atoms needed for ``cutoff``.
    """

    __slots__ = (
        "_all_pts",
        "_full",
        "_inv_full",
        "_orig",
        "_periodic",
        "_tree",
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
            self._full: np.ndarray | None = None
            self._inv_full: np.ndarray | None = None
            self._all_pts = pos
            self._orig = np.empty(0, dtype=np.intp)
            self._tree: object | None = None
            return
        from scipy.spatial import cKDTree  # type: ignore[attr-defined]

        if np.any(periodic):
            full = complete_cell(cell_array, periodic)
            self._full = full
            self._inv_full = np.linalg.inv(full)
            _, all_pts, orig = _wrap_with_ghosts(
                pos, full, periodic, self.cutoff
            )
            self._all_pts = all_pts
            self._orig = orig
        else:
            self._full = None
            self._inv_full = None
            self._all_pts = pos
            self._orig = np.arange(self.natoms, dtype=np.intp)
        self._tree = cKDTree(self._all_pts)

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

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap Cartesian ``positions`` into the cell along periodic axes."""
        pts = np.asarray(positions, dtype=float)
        if self._full is None or self._inv_full is None:
            return pts
        frac = pts @ self._inv_full
        wrapped_frac = np.where(self._periodic, frac % 1.0, frac)
        return wrapped_frac @ self._full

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
            workers: Threads passed to ``cKDTree.query_ball_point``.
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
        q_pts = p1_arr if wrapped else self.wrap(p1_arr)
        assert self._tree is not None
        hits = self._tree.query_ball_point(  # type: ignore[attr-defined]
            q_pts, r=q_cut, workers=_kd_workers(workers)
        )
        i, idx_all, _ = _flatten_hits(hits)
        if i.size == 0:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty, np.empty(0, dtype=float)
        i_f, j_f, d_f = _chunked_distances_and_filter(
            q_pts, self._all_pts, i, idx_all, q_cut, orig2=self._orig
        )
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
            workers: Threads passed to ``cKDTree.query_ball_point``.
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
        q_pts = p1_arr if wrapped else self.wrap(p1_arr)
        assert self._tree is not None
        hits = self._tree.query_ball_point(  # type: ignore[attr-defined]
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
        d = np.linalg.norm(disp, axis=1)
        keep = d <= q_cut
        return i[keep], self._orig[idx_all[keep]], d[keep], disp[keep]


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
    if n == 0 or len(seeds) == 0:
        return np.empty(0, dtype=np.intp)
    periodic = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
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
        _, j, _ = mic_pairs_within(
            seeds, positions, cell=cell, pbc=periodic, cutoff=cutoff + 1e-6
        )
        return np.unique(j)
    try:
        full = complete_cell(cell, periodic)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return every minimum-image pair ``(i, j, d)`` within ``cutoff``."""
    m, n = len(p1), len(p2)
    empty_i = np.empty(0, dtype=np.intp)
    if m == 0 or n == 0 or cutoff < 0:
        return empty_i, empty_i, np.empty(0, dtype=float)
    from scipy.spatial import cKDTree  # type: ignore[attr-defined]

    kd_workers = _kd_workers(workers)
    if not np.any(periodic):
        tree = cKDTree(p2)
        hits = tree.query_ball_point(p1, r=cutoff, workers=kd_workers)
        i, j, _ = _flatten_hits(hits)
        return _chunked_distances_and_filter(p1, p2, i, j, cutoff)

    full = complete_cell(cell_array, periodic)
    inv_full = np.linalg.inv(full)
    frac1 = p1 @ inv_full
    w1 = np.where(periodic, frac1 % 1.0, frac1) @ full
    _, all_pts, orig2 = _wrap_with_ghosts(p2, full, periodic, cutoff)
    tree = cKDTree(all_pts)
    hits = tree.query_ball_point(w1, r=cutoff, workers=kd_workers)
    i, idx_all, _ = _flatten_hits(hits)
    return _chunked_distances_and_filter(
        w1, all_pts, i, idx_all, cutoff, orig2=orig2
    )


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
    if not np.isfinite(cutoff) and pbc is not None:
        raise ValueError("cutoff must be finite for periodic queries.")
    cell_array, periodic = _normalize_cell_pbc(cell, pbc)
    i, j, d = _all_mic_pairs(
        p1_arr, p2_arr, cell_array, periodic, cutoff, workers
    )
    return _collapse_closest_pairs(i, j, d, len(p2_arr))


def mic_self_pairs_within(
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    cutoff: float = 6.0,
    *,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all periodic/non-periodic point pairs within ``cutoff``.

    Preserves distinct periodic images (including self-images ``i == j`` with
    non-zero lattice shift).
    """
    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (n, 3); got {pos.shape}.")
    n = len(pos)
    empty_i = np.empty(0, dtype=np.intp)
    if n == 0 or cutoff < 0:
        return empty_i, empty_i, np.empty(0, dtype=float)
    from scipy.spatial import cKDTree  # type: ignore[attr-defined]

    cell_array, periodic = _normalize_cell_pbc(cell, pbc)
    if not np.any(periodic):
        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
        if len(pairs) == 0:
            return empty_i, empty_i, np.empty(0, dtype=float)
        i = pairs[:, 0].astype(np.intp, copy=False)
        j = pairs[:, 1].astype(np.intp, copy=False)
        return _chunked_distances_and_filter(pos, pos, i, j, cutoff)

    full = complete_cell(cell_array, periodic)
    w, all_pts, orig = _wrap_with_ghosts(pos, full, periodic, cutoff)
    tree_base = cKDTree(w)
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
            keep_dir = b_idx <= og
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
