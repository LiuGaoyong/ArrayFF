import itertools
from collections.abc import Callable
from typing import Literal

import numpy as np
from ase.atoms import Atoms
from ase.cell import Cell
from ase.geometry import minkowski_reduce
from ase.neighborlist import build_neighbor_list as __build_neighbor_list_ase
from ase.neighborlist import neighbor_list as _ase_neighbor_list_3loop
from numpy.typing import ArrayLike
from scipy.spatial import KDTree

from arrayff.core.exceptions import MissingBackendError
from arrayff.core.optional import is_available

__all__ = [
    "neighbor_list",
    "distance_pairs",
    "resolve_builder",
]

_VESIN_AVAILABLE: bool | None = None


def _normalize_pbc_for_cell(
    cell_arr: np.ndarray, pbc: ArrayLike | None
) -> np.ndarray:
    """Normalize scalar or 3-element ``pbc`` and mask out zero cell vectors."""
    nonzero = np.linalg.norm(cell_arr, axis=1) > 0.0
    if pbc is None:
        return nonzero
    if isinstance(pbc, bool | np.bool_):
        return np.full(3, bool(pbc), dtype=bool) & nonzero
    pbc_arr = np.asarray(pbc, dtype=bool)
    if pbc_arr.ndim == 0:
        return np.full(3, bool(pbc_arr), dtype=bool) & nonzero
    return pbc_arr.reshape(3) & nonzero


def resolve_builder(
    backend: str,
    *,
    a: Atoms | None = None,
    indices: ArrayLike | None = None,
    self_interaction: bool = False,
    cutoff: float = 1.0,
) -> str:
    """Resolve ``"auto"`` to ``"vesin"`` when supported, else ``"scipy"``."""
    global _VESIN_AVAILABLE
    if backend != "auto":
        return backend
    if indices is not None or self_interaction or float(cutoff) <= 0.0:
        return "scipy"
    if _VESIN_AVAILABLE is None:
        _VESIN_AVAILABLE = is_available("vesin")
    if not _VESIN_AVAILABLE:
        return "scipy"
    if a is not None:
        pbc = np.asarray(a.pbc, dtype=bool)
        if pbc.any() and (not pbc.all() or a.cell.rank != 3):
            return "scipy"
    return "vesin"

_QueryBallPoint = Callable[
    [np.ndarray, np.ndarray | None, float, bool],
    tuple[np.ndarray, np.ndarray, np.ndarray | None],
]


#############################################################
# scipy KDTree for `distance_pairs`
def _kdtree_query_ball_point(
    p1: np.ndarray,
    p2: np.ndarray | None = None,
    max_distance: float = float("inf"),
    return_distance: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Query ball point by distance with :class:`scipy.spatial.KDTree`.

    Args:
        p1 (np.ndarray): The query point or points.
        p2 (np.ndarray): The query point or points.
        max_distance (float): Maximum distance of neighborhoods.
        return_distance (bool, optional): Whether to return distance.

    Returns ``(row, col, distance)`` with ``row`` indexing ``p1`` and ``col``
    indexing ``p2``; zero-distance pairs are kept.
    """
    p1 = np.asarray(p1, dtype=float)
    p2_ = p1 if p2 is None else np.asarray(p2, dtype=float)
    tree1 = KDTree(p1)
    tree2 = tree1 if p2 is None else KDTree(p2_)
    pairs = tree1.sparse_distance_matrix(
        tree2, float(max_distance), output_type="ndarray"
    )
    row = np.asarray(pairs["i"], dtype=np.int64)
    col = np.asarray(pairs["j"], dtype=np.int64)
    d = np.asarray(pairs["v"], dtype=float) if return_distance else None
    return row, col, d


#############################################################
# sklearn for `distance_pairs`
def _sklearn_query_ball_point(
    p1: np.ndarray,
    p2: np.ndarray | None = None,
    max_distance: float = float("inf"),
    return_distance: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Query ball point by distance with scikit-learn's ``NearestNeighbors``.

    Same contract as :func:`_kdtree_query_ball_point`.
    """
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise MissingBackendError(
            "scikit-learn is required for builder='sklearn'; "
            "install it with `pip install arrayff[sklearn]`"
        ) from exc
    p1 = np.asarray(p1, dtype=float)
    p2_ = p1 if p2 is None else np.asarray(p2, dtype=float)
    nn = NearestNeighbors().fit(p2_)
    graph = nn.radius_neighbors_graph(
        p1, radius=float(max_distance), mode="distance"
    ).tocoo()
    row = np.asarray(graph.row, dtype=np.int64)
    col = np.asarray(graph.col, dtype=np.int64)
    d = np.asarray(graph.data, dtype=float) if return_distance else None
    return row, col, d


_QUERIES: dict[str, _QueryBallPoint] = {
    "scipy": _kdtree_query_ball_point,
    "sklearn": _sklearn_query_ball_point,
}


def _mixed_pbc_aux_cell(
    p1: np.ndarray,
    p2: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Pad non-periodic axes with orthogonal vacuum > ``span + 2 * cutoff``."""
    per_axes = np.flatnonzero(pbc)
    open_axes = np.flatnonzero(~pbc)
    basis = cell[per_axes]
    if np.linalg.matrix_rank(basis) < len(per_axes):
        raise ValueError("The periodic cell vectors are linearly dependent.")
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    perp = vt[len(per_axes) :]
    aux_cell = np.array(cell, dtype=float, copy=True)
    if len(p1) > 0 and len(p2) > 0:
        all_pos = np.vstack([p1, p2])
    elif len(p1) > 0:
        all_pos = p1
    else:
        all_pos = p2
    for axis, unit in zip(open_axes, perp, strict=True):
        proj = all_pos @ unit
        span = float(proj.max() - proj.min()) if len(all_pos) > 0 else 0.0
        aux_cell[axis] = (span + 2.0 * float(cutoff) + 1.0) * unit
    return aux_cell


def _tree_get_distance_pairs(
    p1: np.ndarray,
    p2: np.ndarray | None = None,
    cell: np.ndarray | Cell | None = None,
    max_distance: float = float("inf"),
    return_distance: bool = True,
    pbc: np.ndarray | None = None,
    query: _QueryBallPoint = _kdtree_query_ball_point,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if not isinstance(cell, Cell):
        cell = Cell.new(cell=cell)
    cell_arr = np.asarray(cell, dtype=float)
    pbc = _normalize_pbc_for_cell(cell_arr, pbc)
    p1 = np.asarray(p1, dtype=float)
    p2_arr = p1 if p2 is None else np.asarray(p2, dtype=float)
    if len(p1) == 0 or len(p2_arr) == 0:
        empty_i = np.empty(0, dtype=int)
        return (
            empty_i,
            empty_i,
            np.empty((0, 3), dtype=int),
            np.empty(0, dtype=float) if return_distance else None,
        )
    if not pbc.any():
        source, target, dist = query(
            p1, p2, max_distance, bool(return_distance)
        )
        shift = np.zeros((len(source), 3), int)
        return source, target, shift, dist
    if not np.isfinite(max_distance):
        raise ValueError("max_distance must be finite for periodic cell.")
    if not pbc.all():
        work_cell = Cell.new(
            _mixed_pbc_aux_cell(p1, p2_arr, cell_arr, pbc, float(max_distance))
        )
    else:
        work_cell = cell
    # The Minkowski-reduced cell is used for the periodic expansion,
    # while the returned shift vectors are expressed in the original cell.
    rcell, op = minkowski_reduce(work_cell, pbc=pbc)  # type: ignore[arg-type]
    rcell = np.asarray(rcell, dtype=float)
    op = np.asarray(op, dtype=int)
    p2 = p2_arr
    l1 = p1.shape[0]
    # Wrap the points into the reduced cell along periodic axes and record the
    # integer cell offsets, i.e. p_wrapped = p + offset @ rcell.
    inv_rcell = np.linalg.pinv(rcell)
    offset1 = np.zeros((l1, 3), dtype=int)
    offset2 = np.zeros((len(p2), 3), dtype=int)
    per_idx = np.flatnonzero(pbc)
    if per_idx.size:
        offset1[:, per_idx] = -np.floor(
            p1 @ inv_rcell[:, per_idx]
        ).astype(int)
        offset2[:, per_idx] = -np.floor(
            p2 @ inv_rcell[:, per_idx]
        ).astype(int)
    p1_wrapped = p1 + offset1 @ rcell
    p2_wrapped = p2 + offset2 @ rcell
    # Enumerate periodic images of p1, keeping only atoms whose fractional
    # coordinates lie within the ghost-layer margin of [0, 1)^3.
    # Use 1 + floor(cutoff * ||inv_rcell_col||) so exact boundary distances
    # (cutoff == k * L) with points rounding onto frac == 1.0 are never missed.
    n = (
        1
        + np.floor(
            float(max_distance) * np.linalg.norm(inv_rcell, axis=0) + 1e-9
        )
    ).astype(int)
    nrange3 = [
        range(-int(i), int(i) + 1) if pbc[a] else range(1)
        for a, i in enumerate(n)
    ]
    shift_vectors = np.array(list(itertools.product(*nrange3)), dtype=int)
    frac1 = p1_wrapped @ inv_rcell
    margin = max_distance * np.linalg.norm(inv_rcell, axis=0) + 1e-9
    pts_list: list[np.ndarray] = []
    idx_list: list[np.ndarray] = []
    sv_list: list[np.ndarray] = []
    all_idx = np.arange(l1, dtype=int)
    for sv in shift_vectors:
        if sv[0] == 0 and sv[1] == 0 and sv[2] == 0:
            pts_list.append(p1_wrapped)
            idx_list.append(all_idx)
            sv_list.append(np.zeros((l1, 3), dtype=int))
            continue
        keep = np.ones(l1, dtype=bool)
        for axis in range(3):
            s_a = int(sv[axis])
            if s_a > 0:
                keep &= frac1[:, axis] <= 1.0 + margin[axis] - s_a
            elif s_a < 0:
                keep &= frac1[:, axis] >= -margin[axis] - s_a
        kept = np.flatnonzero(keep)
        if len(kept) == 0:
            continue
        pts_list.append(p1_wrapped[kept] + sv @ rcell)
        idx_list.append(kept)
        sv_list.append(np.broadcast_to(sv, (len(kept), 3)))
    if not pts_list:
        empty_i = np.empty(0, dtype=int)
        return (
            empty_i,
            empty_i,
            np.empty((0, 3), dtype=int),
            np.empty(0, dtype=float) if return_distance else None,
        )
    arr_p1 = np.concatenate(pts_list, axis=0)
    orig_idx = np.concatenate(idx_list, axis=0)
    orig_sv = np.concatenate(sv_list, axis=0)
    source, target, dist = query(
        arr_p1, p2_wrapped, max_distance, bool(return_distance)
    )
    src_sv = orig_sv[source]
    source = orig_idx[source]
    # The distance vector in the reduced cell is
    #     D = p2[target] - p1[source] + shift_rcell @ rcell,
    # and it is converted to the original cell by `rcell = op @ work_cell`,
    # i.e. shift = shift_rcell @ op, so that
    #     D = p2[target] - p1[source] + shift @ cell
    shift_rcell = offset2[target] - offset1[source] - src_sv
    shift = shift_rcell @ op
    return (
        source.astype(int),
        target.astype(int),
        shift.astype(int),
        dist,
    )


#############################################################
# pymatgen for `distance_pairs`
def _pymatgen_get_distance_pairs(
    p1: np.ndarray,
    p2: np.ndarray | None = None,
    cell: np.ndarray | Cell | None = None,
    max_distance: float = float("inf"),
    return_distance: bool = True,
    pbc: np.ndarray | None = None,
    self_interaction: bool = False,
    same_set: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if not isinstance(cell, Cell):
        cell = Cell.new(cell=cell)
    p1 = np.asarray(p1, dtype=float)
    if p2 is None:
        p2 = p1
    else:
        p2 = np.asarray(p2, dtype=float)
    if p1.ndim != 2 or p2.ndim != 2:
        raise ValueError("p1 and p2 must be 2D coordinate arrays")
    if p1.shape[1] != 3 or p2.shape[1] != 3:
        raise ValueError("p1 and p2 must have shape (N, 3)")
    l1, l2 = p1.shape[0], p2.shape[0]
    max_distance = float(max_distance)
    if max_distance < 0.0:
        raise ValueError(
            f"max_distance must be non-negative, got {max_distance}"
        )
    cell_arr = np.asarray(cell, dtype=float)
    pbc = _normalize_pbc_for_cell(cell_arr, pbc)
    if l1 == 0 or l2 == 0:
        empty_i = np.empty(0, dtype=int)
        return (
            empty_i,
            empty_i,
            np.empty((0, 3), dtype=int),
            np.empty(0, dtype=float) if return_distance else None,
        )

    if not pbc.any() or max_distance == 0.0:
        source, target, shift, dist = _tree_get_distance_pairs(
            p1=p1,
            p2=p2,
            cell=cell,
            max_distance=max_distance,
            return_distance=return_distance,
            pbc=pbc,
        )
        # Match find_points_in_spheres sign convention:
        # D = p1[source] - p2[target] - shift @ cell (distance_pairs swaps
        # p1/p2 so D = p2[j] - p1[i] + S @ cell).
        shift = -shift
        if not self_interaction and same_set and len(source) > 0:
            zero_s = (
                (shift[:, 0] == 0) & (shift[:, 1] == 0) & (shift[:, 2] == 0)
            )
            keep = ~((source == target) & zero_s)
            source = source[keep]
            target = target[keep]
            shift = shift[keep]
            if dist is not None:
                dist = dist[keep]
        return source, target, shift, dist
    if not pbc.all():
        work_lattice = _mixed_pbc_aux_cell(
            p1, p2, cell_arr, pbc, max_distance
        )
        work_pbc = np.array([1, 1, 1], dtype=np.int64)
    else:
        work_lattice = cell_arr
        work_pbc = np.ascontiguousarray(pbc, dtype=np.int64)
    try:
        import pymatgen  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Cannot import `pymatgen` module. Please install it first."
        ) from exc
    try:
        from pymatgen.optimization.neighbors import (  # type: ignore
            find_points_in_spheres,
        )
    except ImportError as exc:
        raise ImportError(
            "Cannot import `find_points_in_spheres` from "
            "`pymatgen.optimization.neighbors` module. Please "
            "upgrade your pymatgen to 2022.0.10 or later."
        ) from exc
    target, source, shift, distance = find_points_in_spheres(
        np.ascontiguousarray(p1, dtype=float),
        np.ascontiguousarray(p2, dtype=float),
        r=max_distance,
        pbc=work_pbc,
        lattice=np.ascontiguousarray(work_lattice, dtype=float),
        tol=1e-8,
    )
    shift = np.asarray(shift, int)
    target = np.asarray(target, int)
    source = np.asarray(source, int)
    distance = np.asarray(distance, float)
    assert distance.shape == (len(source),), "Impossible"
    assert source.shape == (len(source),), "Impossible"
    assert target.shape == (len(target),), "Impossible"
    assert shift.shape == (len(source), 3), "Impossible"
    if len(source) > 0:
        assert source.max() < l1 and target.max() < l2
    if self_interaction or not same_set or len(source) == 0:
        return (
            source,
            target,
            shift if cell.rank != 0 else np.zeros((len(source), 3), dtype=int),
            distance if return_distance else None,
        )
    zero_s = (shift[:, 0] == 0) & (shift[:, 1] == 0) & (shift[:, 2] == 0)
    self_pair = (source == target) & zero_s
    cond = np.logical_not(self_pair)  # exclude self pair
    return (
        source[cond],
        target[cond],
        shift[cond] if cell.rank != 0 else np.zeros((int(cond.sum()), 3), int),
        distance[cond] if return_distance else None,
    )


#############################################################
# interface for `distance_pairs`
def distance_pairs(
    quantities: str,
    p1: np.ndarray,
    p2: np.ndarray | None = None,
    cell: np.ndarray | Cell | None = None,
    cutoff: float = 6.0,
    backend: str | Literal["scipy", "sklearn", "pmg", "pymatgen"] = "scipy",
    pbc: ArrayLike | None = None,
    *,
    self_interaction: bool = False,
) -> tuple[np.ndarray, ...]:
    """Compute distance pairs for two points set.

    Parameters
    ----------
    quantities: str
        Quantities to compute by the neighbor list algorithm. Each character
        in this string defines a quantity. They are returned in a tuple of
        the same order. Possible quantities are:

        * 'i' : first atom index
        * 'j' : second atom index
        * 'd' : absolute distance
        * 'D' : distance vector
        * 'S' : shift vector (number of cell boundaries crossed by the bond
            between atom i and j). With the shift vector S, the
            distances D between atoms can be computed from:
                D = p2[j] - p1[i] + S @ a.cell
    p1: np.ndarray
        the first points set.
    p2: np.ndarray | None
        the second points set. if none, p2 is p1.
    cell: np.ndarray | Cell | None
        the periodic lattice.
    cutoff: float
        This is a global cutoff for all points pair.
    backend: str
        The backend for computation.

    Returns:
    -------
    i, j, ...: array
        Tuple with arrays for each quantity specified above. Indices in `i`
        are returned in ascending order 0..len(a), but the order of (i,j)
        pairs is not guaranteed.
    """
    p1 = np.asarray(p1, dtype=float)
    same_set = p2 is None or p2 is p1
    if p2 is None:
        p2 = p1
    else:
        p2 = np.asarray(p2, dtype=float)
    if p1.ndim != 2 or p2.ndim != 2:
        raise ValueError("p1 and p2 must be 2D coordinate arrays")
    if p1.shape[1] != 3 or p2.shape[1] != 3:
        raise ValueError("p1 and p2 must have shape (N, 3)")
    cell = Cell.new(cell)
    pbc = _normalize_pbc_for_cell(np.asarray(cell, dtype=float), pbc)
    if pbc.any() and not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite for a periodic cell")

    if backend.lower() in _QUERIES:
        i, j, S, d = _tree_get_distance_pairs(
            p1=p1,
            p2=p2,
            cell=cell,
            max_distance=cutoff,
            return_distance=bool("d" in quantities),
            pbc=pbc,
            query=_QUERIES[backend.lower()],
        )
        if not self_interaction and same_set and len(i) > 0:
            zero_s = (S[:, 0] == 0) & (S[:, 1] == 0) & (S[:, 2] == 0)
            self_cand = (i == j) & zero_s
            if np.any(self_cand):
                keep = ~self_cand
                i = i[keep]
                j = j[keep]
                S = S[keep]
                if d is not None:
                    d = d[keep]
    elif backend.lower() in ("pmg", "pymatgen"):
        j, i, S, d = _pymatgen_get_distance_pairs(
            p1=p2,
            p2=p1,
            cell=cell,
            max_distance=cutoff,
            return_distance=bool("d" in quantities),
            pbc=pbc,
            self_interaction=self_interaction,
            same_set=same_set,
        )
        # Swap i-j & p1-p2 for that the result match:
        #       D = p2[j] - p1[i] + S @ a.cell
    else:
        raise NotImplementedError(
            f"Invalid backend='{backend}', only 'scipy', 'sklearn',"
            " 'pmg' and 'pymatgen' are supported."
        )
    dct = dict(zip("ijS", [i, j, S], strict=True))
    if "D" in quantities:
        dct["D"] = p2[j] - p1[i] + S @ cell
    if "d" in quantities:
        assert isinstance(d, np.ndarray)
        dct["d"] = d  # absolute distance
    return tuple(dct[q] for q in quantities)


#############################################################
# ASE for `neighbor_list`
def _ase_neighbor_list_kdtree(
    quantities: str,
    a: Atoms,
    cutoff: float,
    indices: np.ndarray | None = None,
    self_interaction: bool = False,
    bothways: bool = True,
    sorted: bool = True,
) -> tuple[np.ndarray, ...]:
    if indices is None:
        indices = np.arange(len(a))
    nl = __build_neighbor_list_ase(
        atoms=a,
        cutoffs=[float(cutoff / 2)] * len(a),
        self_interaction=self_interaction,
        bothways=bothways,
        sorted=sorted,
        skin=0,
    )
    i_parts: list[np.ndarray] = [np.empty(0, dtype=int)]
    j_parts: list[np.ndarray] = [np.empty(0, dtype=int)]
    s_parts: list[np.ndarray] = [np.zeros((0, 3), dtype=int)]
    for idx in indices:
        jj, SS = nl.get_neighbors(idx)
        j_parts.append(np.asarray(jj, dtype=int))
        s_parts.append(np.asarray(SS, dtype=int).reshape(-1, 3))
        i_parts.append(np.full(len(jj), idx, dtype=int))
    i = np.concatenate(i_parts)
    j = np.concatenate(j_parts)
    S = np.concatenate(s_parts)
    dct: dict[str, np.ndarray] = {
        "i": i,
        "j": j,
        "S": S,
    }
    if "d" in quantities.lower():
        v = a.positions[j] - a.positions[i]
        dct["D"] = D = v + S @ a.cell
        if "d" in quantities:
            dct["d"] = np.linalg.norm(D, axis=1)
    return tuple(dct[q] for q in quantities)


#############################################################
# matscipy for `neighbor_list`
def _matscipy_neighbor_list(
    quantities: str,
    a: Atoms,
    cutoff: float,
    self_interaction: bool = False,
) -> tuple[np.ndarray, ...]:
    try:
        from matscipy.neighbours import (  # type: ignore
            neighbour_list as _matscipy_neighbour_list,
        )
    except ImportError as exc:
        raise MissingBackendError(
            "matscipy is required for builder='matscipy'; "
            "install it with `pip install arrayff[builders]`"
        ) from exc
    cell_arr = np.asarray(a.cell.array, dtype=float)
    pbc = _normalize_pbc_for_cell(cell_arr, a.pbc)
    target_atoms: Atoms | None = None
    if pbc.all() and a.cell.rank == 3:
        target_atoms = a
    elif pbc.any() and not pbc.all():
        target_atoms = _mixed_pbc_aux_atoms(a, float(cutoff))
    if target_atoms is not None and float(cutoff) > 0.0:
        res = list(
            _matscipy_neighbour_list(
                quantities=quantities,
                cutoff=cutoff,
                atoms=target_atoms,
            )
        )
        if self_interaction and len(a) > 0:
            n_atoms = len(a)
            self_idx = np.arange(n_atoms, dtype=int)
            zero_s = np.zeros((n_atoms, 3), dtype=int)
            zero_d = np.zeros(n_atoms, dtype=float)
            zero_v = np.zeros((n_atoms, 3), dtype=float)
            for k, q in enumerate(quantities):
                if q in ("i", "j"):
                    res[k] = np.concatenate([res[k], self_idx])
                elif q == "S":
                    res[k] = np.concatenate([res[k], zero_s], axis=0)
                elif q == "d":
                    res[k] = np.concatenate([res[k], zero_d])
                elif q == "D":
                    res[k] = np.concatenate([res[k], zero_v], axis=0)
        return tuple(res)
    return distance_pairs(
        quantities,
        p1=a.positions,
        p2=a.positions,
        cutoff=float(cutoff),
        backend="scipy",
        cell=a.cell if pbc.any() else None,
        pbc=pbc,
        self_interaction=self_interaction,
    )


#############################################################
# VESIN for `neighbor_list`
def _mixed_pbc_aux_atoms(a: Atoms, cutoff: float) -> Atoms | None:
    """Pad non-periodic axes with orthogonal vacuum > ``span + 2 * cutoff``.

    Returns an all-periodic :class:`ase.Atoms` whose periodic neighbor list
    within ``cutoff`` is identical to ``a``'s mixed-PBC neighbor list (every
    returned shift along a non-periodic axis is guaranteed zero).  Returns
    ``None`` when the periodic lattice vectors are rank-deficient.
    """
    cell = np.asarray(a.cell.array, dtype=float)
    pbc = _normalize_pbc_for_cell(cell, a.pbc)
    per_axes = np.flatnonzero(pbc)
    open_axes = np.flatnonzero(~pbc)
    basis = cell[per_axes]
    if np.linalg.matrix_rank(basis) < len(per_axes):
        return None
    # Orthonormal basis for the orthogonal complement of ``basis``.
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    perp = vt[len(per_axes) :]  # (len(open_axes), 3)
    pos = np.asarray(a.positions, dtype=float)
    aux_cell = cell.copy()
    for axis, unit in zip(open_axes, perp, strict=True):
        proj = pos @ unit
        span = float(proj.max() - proj.min()) if len(pos) > 0 else 0.0
        aux_cell[axis] = (span + 2.0 * float(cutoff) + 1.0) * unit
    return Atoms(
        numbers=a.numbers,
        positions=pos,
        cell=aux_cell,
        pbc=(True, True, True),
    )


def _vesin_neighbor_list(
    quantities: str,
    a: Atoms,
    cutoff: float,
    self_interaction: bool = False,
    max_nbins: int = 0,
) -> tuple[np.ndarray, ...]:
    try:
        from vesin import ase_neighbor_list  # type: ignore
    except ImportError as exc:
        raise MissingBackendError(
            "vesin is required for builder='vesin'; "
            "install it with `pip install arrayff[builders]`"
        ) from exc
    return tuple(
        ase_neighbor_list(
            quantities=quantities,
            a=a,
            cutoff=cutoff,
            self_interaction=self_interaction,
            max_nbins=max_nbins,
        )
    )


#############################################################
# interface for `neighbor_list`
type NeighborListBackendType = (
    str
    | Literal[
        "auto",
        "vesin",
        "matscipy",
        "ase_3loop",
        "ase_kdtree",
        "pymatgen",
        "scipy",
        "sklearn",
    ]
)


def neighbor_list(
    quantities: str,
    a: Atoms,
    cutoff: float,
    backend: NeighborListBackendType = "auto",
    self_interaction: bool = False,
    bothways: bool = True,
    sorted: bool = True,
    *,
    max_nbins: int = int(1e6),
    indices: ArrayLike | None = None,
) -> tuple[np.ndarray, ...]:
    """Compute a neighbor list for an atomic configuration.

    Atoms outside periodic boundaries are mapped into the box. Atoms
    outside nonperiodic boundaries are included in the neighbor list
    but complexity of neighbor list search for those can become n^2.

    The neighbor list is sorted by first atom index 'i', but not by second
    atom index 'j'.

    Parameters
    ----------
    quantities: str
        Quantities to compute by the neighbor list algorithm. Each character
        in this string defines a quantity. They are returned in a tuple of
        the same order. Possible quantities are:

        * 'i' : first atom index
        * 'j' : second atom index
        * 'd' : absolute distance
        * 'D' : distance vector
        * 'S' : shift vector (number of cell boundaries crossed by the bond
            between atom i and j). With the shift vector S, the
            distances D between atoms can be computed from:
            D = a.positions[j] - a.positions[i] + S @ a.cell
    a: :class:`ase.Atoms`
        Atomic configuration.
    cutoff: float or dict
        This is a global cutoff for all elements.
    self_interaction: bool
        Return the atom itself as its own neighbor if set to true.
        Default: False
    bothways: bool
        Return all neighbors.  Default is to return only "half" of
        the neighbors.
    sorted: bool
        Sort the neighbor list by first atom index 'i', second atom
        index 'j' and shift vector 'S'. Default: True
    max_nbins: int
        Maximum number of bins used in neighbor search. This is used to limit
        the maximum amount of memory required by the neighbor list.
    indices: np.ndarray | None
        Indices of atoms to use in the neighbor list.
        If None, all atoms are.
    backend: str
        The backend for computation.

    Returns:
    -------
    i, j, ...: array
        Tuple with arrays for each quantity specified above. Indices in `i`
        are returned in ascending order 0..len(a), but the order of (i,j)
        pairs is not guaranteed.
    """
    if not isinstance(a, Atoms):
        raise TypeError(
            f"The `a` must be ase.Atoms, but {a.__class__.__name__} got"
        )
    if not all(i in "ijdDS" for i in quantities):
        raise ValueError(
            "The `quantities` must be elements of 'ijdDS', "
            f"but got {quantities!r}"
        )
    old_quantities = quantities
    for s in "ijS":
        if s not in quantities:
            quantities += s

    if len(a) == 0 or (
        len(a) == 1
        and not self_interaction
        and not np.asarray(a.pbc, dtype=bool).any()
    ):
        empty: list[np.ndarray] = []
        for quantity in old_quantities:
            if quantity in ("i", "j"):
                empty.append(np.empty(0, dtype=np.int64))
            elif quantity == "S":
                empty.append(np.empty((0, 3), dtype=np.int64))
            elif quantity == "D":
                empty.append(np.empty((0, 3), dtype=float))
            else:  # "d"
                empty.append(np.empty(0, dtype=float))
        return tuple(empty)

    if indices is not None:
        indices = np.asarray(indices, dtype=int)
        indices = np.unique(indices.flatten())
        if len(indices) == 0:
            empty_map: dict[str, np.ndarray] = {
                "i": np.empty(0, dtype=int),
                "j": np.empty(0, dtype=int),
                "d": np.empty(0, dtype=float),
                "D": np.empty((0, 3), dtype=float),
                "S": np.empty((0, 3), dtype=int),
            }
            return tuple(empty_map[k] for k in old_quantities)
        else:
            if not (0 <= indices.min() <= indices.max() < len(a)):
                raise ValueError("indices must be in range [0, len(a))")
            if len(indices) == len(a):
                indices = None
    if indices is not None and bothways is not True:
        raise ValueError("indices is only supported with bothways=True")

    requested_backend = str(backend)
    backend = resolve_builder(
        requested_backend,
        a=a,
        indices=indices,
        self_interaction=self_interaction,
        cutoff=float(cutoff),
    )
    msg = "The {} backend is not supported for non-empty indices."
    if backend == "ase_kdtree":
        result = _ase_neighbor_list_kdtree(
            quantities=quantities,
            a=a,
            cutoff=float(cutoff),
            indices=indices,
            self_interaction=self_interaction,
            bothways=bothways,
            sorted=sorted,
        )
        if sorted:
            dct = {k: result[idx_k] for idx_k, k in enumerate(quantities)}
            i, j, (Sx, Sy, Sz) = dct["i"], dct["j"], dct["S"].T
            if len(i) > 0:
                order: np.ndarray = np.lexsort((Sx, Sy, Sz, j, i))
                dct = {k: v[order] for k, v in dct.items()}
            return tuple(dct[k] for k in old_quantities)
        dct = {k: result[idx_k] for idx_k, k in enumerate(quantities)}
        return tuple(dct[k] for k in old_quantities)
    elif backend == "ase_3loop":
        if indices is not None:
            raise ValueError(msg.format(backend))
        result = _ase_neighbor_list_3loop(
            quantities=quantities,
            a=a,
            cutoff=float(cutoff),
            self_interaction=self_interaction,
            max_nbins=int(max_nbins),
        )  # type: ignore
    elif backend in ("scipy", "sklearn", "pmg", "pymatgen"):
        pbc = _normalize_pbc_for_cell(
            np.asarray(a.cell.array, dtype=float), a.pbc
        )
        if pbc.any() and not pbc.all():
            aux = _mixed_pbc_aux_atoms(a, float(cutoff))
            if aux is not None:
                use_vesin = False
                if (
                    requested_backend == "auto"
                    and indices is None
                    and not self_interaction
                    and float(cutoff) > 0.0
                ):
                    global _VESIN_AVAILABLE
                    if _VESIN_AVAILABLE is None:
                        _VESIN_AVAILABLE = is_available("vesin")
                    use_vesin = bool(_VESIN_AVAILABLE)
                if use_vesin:
                    result = _vesin_neighbor_list(
                        quantities=quantities,
                        a=aux,
                        cutoff=float(cutoff),
                        self_interaction=self_interaction,
                        max_nbins=int(max_nbins),
                    )
                else:
                    selected = indices
                    p1 = (
                        aux.positions
                        if selected is None
                        else aux.positions[selected]
                    )
                    result = distance_pairs(
                        quantities=quantities,
                        p1=p1,
                        p2=aux.positions,
                        cell=aux.cell,
                        cutoff=cutoff,
                        backend=backend,
                        pbc=np.array([True, True, True]),
                        self_interaction=(
                            True if selected is not None else self_interaction
                        ),
                    )
                    if selected is not None:
                        res_list = list(result)
                        i_index = quantities.index("i")
                        res_list[i_index] = selected[res_list[i_index]]
                        result = tuple(res_list)
            elif indices is not None:
                raise ValueError(
                    "mixed pbc with rank-deficient cell and indices is only "
                    "supported by backend='ase_kdtree'"
                )
            else:
                result = _ase_neighbor_list_3loop(
                    quantities=quantities,
                    a=a,
                    cutoff=float(cutoff),
                    self_interaction=self_interaction,
                    max_nbins=int(max_nbins),
                )  # type: ignore
        else:
            selected = indices
            p1 = a.positions if selected is None else a.positions[selected]
            result = distance_pairs(
                quantities=quantities,
                p1=p1,
                p2=a.positions,
                cell=a.cell,
                cutoff=cutoff,
                backend=backend,
                pbc=pbc,
                self_interaction=(
                    True if selected is not None else self_interaction
                ),
            )
            if selected is not None:
                res_list = list(result)
                i_index = quantities.index("i")
                res_list[i_index] = selected[res_list[i_index]]
                result = tuple(res_list)
    elif backend == "vesin":
        if indices is not None:
            raise ValueError(msg.format(backend))
        pbc = _normalize_pbc_for_cell(
            np.asarray(a.cell.array, dtype=float), a.pbc
        )
        if float(cutoff) <= 0.0:
            result = distance_pairs(
                quantities=quantities,
                p1=a.positions,
                p2=a.positions,
                cell=a.cell,
                cutoff=float(cutoff),
                backend="scipy",
                pbc=pbc,
                self_interaction=self_interaction,
            )
        elif pbc.any() and not pbc.all():
            aux = _mixed_pbc_aux_atoms(a, float(cutoff))
            if aux is not None:
                result = _vesin_neighbor_list(
                    quantities=quantities,
                    a=aux,
                    cutoff=float(cutoff),
                    self_interaction=self_interaction,
                    max_nbins=int(max_nbins),
                )
            else:
                result = _ase_neighbor_list_3loop(
                    quantities=quantities,
                    a=a,
                    cutoff=float(cutoff),
                    self_interaction=self_interaction,
                    max_nbins=int(max_nbins),
                )  # type: ignore
        else:
            vesin_atoms = (
                Atoms(numbers=a.numbers, positions=a.positions, pbc=False)
                if not pbc.any() and np.asarray(a.pbc, dtype=bool).any()
                else a
            )
            result = _vesin_neighbor_list(
                quantities=quantities,
                a=vesin_atoms,
                cutoff=float(cutoff),
                self_interaction=self_interaction,
                max_nbins=int(max_nbins),
            )  # type: ignore
    elif backend == "matscipy":
        if indices is not None:
            raise ValueError(msg.format(backend))
        result = _matscipy_neighbor_list(
            quantities=quantities,
            a=a,
            cutoff=float(cutoff),
            self_interaction=self_interaction,
        )
    else:
        raise RuntimeError(f"Unknown neighbor list backend: {backend}")

    dct = {k: result[i] for i, k in enumerate(quantities)}
    assert set(dct.keys()) >= set("ijS"), "Impossible."
    i, j, (Sx, Sy, Sz) = dct["i"], dct["j"], dct["S"].T
    drop = None
    if not self_interaction and len(i) > 0:
        same_ij = i == j
        if np.any(same_ij):
            drop = same_ij & (Sx == 0) & (Sy == 0) & (Sz == 0)
            if not np.any(drop):
                drop = None
    if not bothways and len(i) > 0:
        bw_drop = (
            (Sx < 0)
            | ((Sx == 0) & (Sy < 0))
            | ((Sx == 0) & (Sy == 0) & (Sz < 0))
            | ((Sx == 0) & (Sy == 0) & (Sz == 0) & (i > j))
        )
        drop = bw_drop if drop is None else (drop | bw_drop)
    if drop is not None and np.any(drop):
        keep = ~drop
        dct = {k: v[keep] for k, v in dct.items()}
    if sorted:
        i, j, (Sx, Sy, Sz) = dct["i"], dct["j"], dct["S"].T
        idx: np.ndarray = np.lexsort((Sx, Sy, Sz, j, i))
        dct = {k: v[idx] for k, v in dct.items()}
    return tuple(dct[k] for k in old_quantities)
