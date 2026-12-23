"""Local layer-normal computation and analytic backpropagation for 2D sheets."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from ase.data import covalent_radii

from arrayff.core.dispatch import do, segment_sum

__all__ = [
    "build_intralayer_hex_neighbors",
    "build_intralayer_triples",
    "compute_normals",
    "compute_normals_pairs",
    "infer_layers",
    "infer_tmd_sublayers",
    "normals_backward",
    "normals_backward_pairs",
    "taper_terms",
]

#: Chalcogen atomic numbers (S, Se, Te) forming outer sublayers in MX2 TMDs.
_CHALCOGEN_Z = frozenset({16, 34, 52})


def infer_layers(
    atoms: Atoms,
    source: np.ndarray,
    target: np.ndarray,
    distances: np.ndarray,
    rcut_pair: np.ndarray,
    explicit: np.ndarray | None = None,
    *,
    covalent: bool = False,
) -> np.ndarray:
    """Return integer layer (molecule) ID per atom.

    Uses ``explicit`` if provided, then ``atoms.arrays["mol-id"]``,
    ``"layer"`` or ``"mol_id"``, and otherwise assigns connected components of
    intralayer covalent bonds (``distances < rcut_pair`` for mono-atomic
    sheets, or ``1.2 * (r_cov_i + r_cov_j)`` when ``covalent=True`` for
    multi-sublayer TMDs whose normal-vector ``rcut`` exceeds interlayer
    chalcogen-chalcogen spacing).
    """
    n = len(atoms)
    if explicit is not None:
        return np.asarray(explicit, dtype=np.int64)
    for key in ("mol-id", "layer", "mol_id"):
        if key in atoms.arrays:
            return np.asarray(atoms.arrays[key], dtype=np.int64)
    if covalent and source.size > 0:
        rcov = np.asarray(covalent_radii, dtype=float)[atoms.numbers]
        rcov_cut = 1.2 * (rcov[source] + rcov[target])
        intra = (distances > 0.0) & (distances < rcov_cut)
    else:
        intra = (distances > 0.0) & (distances < rcut_pair)
    src_i = source[intra]
    tgt_i = target[intra]
    if src_i.size == 0:
        return np.arange(n, dtype=np.int64)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    ones = np.ones(src_i.size, dtype=np.int8)
    adj = csr_matrix((ones, (src_i, tgt_i)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels.astype(np.int64, copy=False)


def infer_tmd_sublayers(
    atoms: Atoms,
    source: np.ndarray,
    target: np.ndarray,
    vectors: np.ndarray,
    distances: np.ndarray,
    layers: np.ndarray,
    rcut_pair: np.ndarray,
    explicit: np.ndarray | None = None,
) -> np.ndarray:
    """Return integer sublayer ID per atom for ``ilp/tmd``.

    Uses ``explicit`` if provided, then ``atoms.arrays["sublayer"]``, and
    otherwise separates each TMD monolayer into its middle metal sublayer and
    two outer chalcogen sublayers using 3D rotation-invariant local outward
    vectors from each chalcogen's bonded metal centroid.
    """
    n = len(atoms)
    if explicit is not None:
        return np.asarray(explicit, dtype=np.int64)
    if "sublayer" in atoms.arrays:
        return np.asarray(atoms.arrays["sublayer"], dtype=np.int64)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    is_chalc = np.isin(numbers, list(_CHALCOGEN_Z))
    rcov = np.asarray(covalent_radii, dtype=float)[numbers]

    # Compute local outward vector u_x = r_x - mean(r_M) for each chalcogen
    # relative to its bonded same-layer metal neighbours.
    same_layer = (layers[source] == layers[target]) & (distances > 0.0)
    xm_cov = (
        same_layer
        & is_chalc[source]
        & (~is_chalc[target])
        & (distances < 1.3 * (rcov[source] + rcov[target]))
    )
    outward = np.zeros((n, 3), dtype=float)
    has_outward = np.zeros(n, dtype=bool)
    xm_idx = np.flatnonzero(xm_cov)
    if xm_idx.size > 0:
        src_xm = source[xm_idx]
        # vectors[e] = r_M - r_X, so -vectors[e] points outward from M to X.
        np.add.at(outward, src_xm, -vectors[xm_idx])
        counts = np.bincount(src_xm, minlength=n)
        has_outward = counts > 0
        outward[has_outward] /= counts[has_outward, None]

    # Fallback for stretched chalcogens with no covalent-range metal bond:
    # use the nearest same-layer non-chalcogen neighbour if any exists.
    missing_x = np.flatnonzero(is_chalc & (~has_outward))
    if missing_x.size > 0:
        xm_any = np.flatnonzero(
            same_layer & is_chalc[source] & (~is_chalc[target])
        )
        if xm_any.size > 0:
            order = np.lexsort((distances[xm_any], source[xm_any]))
            xm_any = xm_any[order]
            seen: set[int] = set()
            missing_set = {int(i) for i in missing_x}
            for e in xm_any:
                s = int(source[e])
                if s in missing_set and s not in seen:
                    outward[s] = -vectors[e]
                    has_outward[s] = True
                    seen.add(s)

    # Connect same-layer atoms belonging to the same sublayer:
    # - metal/non-chalcogen <-> metal/non-chalcogen within rcut_pair;
    # - chalcogen <-> chalcogen within rcut_pair when outward vectors agree
    #   (dot(u_i, u_j) > 0), or when neither has a metal reference plane.
    sub_cand = same_layer & (distances < rcut_pair)
    cand = np.flatnonzero(sub_cand)
    if cand.size == 0:
        return np.arange(n, dtype=np.int64)
    src_c = source[cand]
    tgt_c = target[cand]
    both_metal = (~is_chalc[src_c]) & (~is_chalc[tgt_c])
    both_chalc = is_chalc[src_c] & is_chalc[tgt_c]
    dots = np.einsum("ij,ij->i", outward[src_c], outward[tgt_c])
    chalc_same_side = both_chalc & (
        (has_outward[src_c] & has_outward[tgt_c] & (dots > 0.0))
        | ((~has_outward[src_c]) & (~has_outward[tgt_c]))
    )
    keep = both_metal | chalc_same_side
    src_k = src_c[keep]
    tgt_k = tgt_c[keep]
    if src_k.size == 0:
        return np.arange(n, dtype=np.int64)
    ones = np.ones(src_k.size, dtype=np.int8)
    adj = csr_matrix((ones, (src_k, tgt_k)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels.astype(np.int64, copy=False)


def build_intralayer_hex_neighbors(
    n_atoms: int,
    source: np.ndarray,
    target: np.ndarray,
    vectors: np.ndarray,
    distances: np.ndarray,
    layers: np.ndarray,
    sublayers: np.ndarray,
    rcut_pair: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select up to 6 nearest same-sublayer neighbours per atom for ``ilp/tmd``.

    Orders neighbours cyclically in the local sublayer plane and emits the
    cross-product pairs matching LAMMPS ``pair_style ilp/tmd``:
    - 6 neighbours: closed 6-cycle ``(0,1), (1,2), ..., (5,0)``;
    - 3..5 neighbours: open chain dropping the largest angular gap;
    - 2 neighbours: single pair ``(0,1)``;
    - 0 or 1 neighbour: no pairs (normal falls back to ``(0, 0, 1)``).

    Returns ``(edge_a, edge_b, atom_a, atom_b, pair_mask)`` each of shape
    ``(N, 6)``.
    """
    edge_a = np.zeros((n_atoms, 6), dtype=np.int64)
    edge_b = np.zeros((n_atoms, 6), dtype=np.int64)
    atom_a = np.zeros((n_atoms, 6), dtype=np.int64)
    atom_b = np.zeros((n_atoms, 6), dtype=np.int64)
    pair_mask = np.zeros((n_atoms, 6), dtype=bool)

    same_sub = (
        (layers[source] == layers[target])
        & (sublayers[source] == sublayers[target])
        & (distances > 0.0)
        & (distances < rcut_pair)
    )
    cand = np.flatnonzero(same_sub)
    if cand.size == 0:
        return edge_a, edge_b, atom_a, atom_b, pair_mask

    order = np.lexsort((distances[cand], source[cand]))
    cand = cand[order]
    src_c = source[cand]
    tgt_c = target[cand]

    counts = np.bincount(src_c, minlength=n_atoms)
    starts = np.empty(n_atoms, dtype=np.int64)
    starts[0] = 0
    if n_atoms > 1:
        np.cumsum(counts[:-1], out=starts[1:])

    two_pi = 2.0 * np.pi
    for i in range(n_atoms):
        c = int(counts[i])
        if c < 2:
            continue
        m = min(c, 6)
        s0 = int(starts[i])
        e_i = cand[s0 : s0 + m]
        t_i = tgt_c[s0 : s0 + m]
        if m == 2:
            edge_a[i, 0] = e_i[0]
            edge_b[i, 0] = e_i[1]
            atom_a[i, 0] = t_i[0]
            atom_b[i, 0] = t_i[1]
            pair_mask[i, 0] = True
            continue
        vs = vectors[e_i]
        _, _, vh = np.linalg.svd(vs, full_matrices=False)
        n0 = vh[-1]
        if abs(float(n0[2])) > 1e-6:
            if n0[2] < 0.0:
                n0 = -n0
        elif abs(float(n0[1])) > 1e-6:
            if n0[1] < 0.0:
                n0 = -n0
        elif n0[0] < 0.0:
            n0 = -n0
        u1 = vh[0]
        u2 = np.cross(n0, u1)
        ang = np.arctan2(vs @ u2, vs @ u1)
        cyc = np.argsort(ang)
        e_ord = e_i[cyc]
        t_ord = t_i[cyc]
        a_ord = ang[cyc]
        if m == 6:
            for k in range(6):
                nxt = (k + 1) % 6
                edge_a[i, k] = e_ord[k]
                edge_b[i, k] = e_ord[nxt]
                atom_a[i, k] = t_ord[k]
                atom_b[i, k] = t_ord[nxt]
                pair_mask[i, k] = True
        else:
            gaps = np.empty(m, dtype=float)
            for k in range(m):
                gaps[k] = (a_ord[(k + 1) % m] - a_ord[k]) % two_pi
            gmax = int(np.argmax(gaps))
            p_out = 0
            for k in range(m):
                if k == gmax:
                    continue
                nxt = (k + 1) % m
                edge_a[i, p_out] = e_ord[k]
                edge_b[i, p_out] = e_ord[nxt]
                atom_a[i, p_out] = t_ord[k]
                atom_b[i, p_out] = t_ord[nxt]
                pair_mask[i, p_out] = True
                p_out += 1
    return edge_a, edge_b, atom_a, atom_b, pair_mask


def build_intralayer_triples(
    n_atoms: int,
    source: np.ndarray,
    target: np.ndarray,
    distances: np.ndarray,
    layers: np.ndarray,
    rcut_pair: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select up to 3 nearest intralayer neighbour edges per atom (numpy).

    Returns ``(edge_idx (N, 3), target_idx (N, 3), count (N,))``.
    """
    edge_idx = np.zeros((n_atoms, 3), dtype=np.int64)
    nb_atoms = np.zeros((n_atoms, 3), dtype=np.int64)

    same_layer = (layers[source] == layers[target]) & (distances < rcut_pair)
    cand = np.flatnonzero(same_layer)
    if len(cand) == 0:
        return edge_idx, nb_atoms, np.zeros(n_atoms, dtype=np.int64)

    # Sort candidates by (source, distance) so we pick up to 3 closest per atom.
    order = np.lexsort((distances[cand], source[cand]))
    cand = cand[order]
    src_c = source[cand]
    tgt_c = target[cand]

    counts = np.bincount(src_c, minlength=n_atoms)
    starts = np.empty(n_atoms, dtype=np.int64)
    starts[0] = 0
    if n_atoms > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    rank = np.arange(src_c.size, dtype=np.int64) - starts[src_c]
    keep = rank < 3
    edge_idx[src_c[keep], rank[keep]] = cand[keep]
    nb_atoms[src_c[keep], rank[keep]] = tgt_c[keep]
    count = np.minimum(counts, 3).astype(np.int64, copy=False)
    return edge_idx, nb_atoms, count


def _cross(a: Any, b: Any) -> Any:
    return do(
        "stack",
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def compute_normals(
    vectors: Any,
    edge_idx: Any,
    nb_count: Any,
    *,
    with_cache: bool,
) -> tuple[Any, Any]:
    """Compute per-atom unit layer normals ``n (N, 3)`` (backend-agnostic).

    Matches LAMMPS ``ilp/graphene/hbn`` and ``kolmogorov/crespi/full``:
    - 3 neighbours: ``N = (v1 x v2 + v2 x v3 + v3 x v1) / 3``
    - 2 neighbours: ``N = v1 x v2``
    - 0 or 1 neighbour: ``n = (0, 0, 1)``
    """
    n_atoms = int(nb_count.shape[0])
    z_axis = do("zeros", (n_atoms, 3), like=vectors)
    z_axis = do(
        "stack",
        [z_axis[:, 0], z_axis[:, 1], z_axis[:, 2] + 1.0],
        axis=-1,
    )
    if int(vectors.shape[0]) == 0:
        if not with_cache:
            return z_axis, None
        zero_v = do("zeros", (n_atoms, 3), like=vectors)
        false_m = nb_count < 0
        ones_n = do("ones", (n_atoms,), like=vectors)
        return z_axis, (
            zero_v,
            zero_v,
            zero_v,
            false_m,
            false_m,
            false_m,
            ones_n,
            z_axis,
        )
    v1 = vectors[edge_idx[:, 0]]
    v2 = vectors[edge_idx[:, 1]]
    v3 = vectors[edge_idx[:, 2]]

    n3 = (1.0 / 3.0) * (_cross(v1, v2) + _cross(v2, v3) + _cross(v3, v1))
    n2 = _cross(v1, v2)

    is3 = nb_count == 3
    is2 = nb_count == 2
    raw = do("where", is3[:, None], n3, do("where", is2[:, None], n2, z_axis))
    norm2 = do("sum", raw * raw, axis=-1)
    valid = norm2 > 1e-24
    norm = do("sqrt", do("where", valid, norm2, norm2 * 0.0 + 1.0))
    unit = do("where", valid[:, None], raw / norm[:, None], z_axis)
    if not with_cache:
        return unit, None
    return unit, (v1, v2, v3, is3, is2, valid, norm, unit)


def normals_backward(
    g_n: Any,
    cache: Any,
    nb_atoms: Any,
    n_atoms: int,
    *,
    with_stress: bool = True,
) -> tuple[Any, Any]:
    """Backpropagate ``dE / dn (N, 3)`` to atomic forces ``(N, 3)`` and
    per-atom virial ``(N, 3, 3)``."""
    v1, v2, v3, is3, is2, valid, norm, unit = cache
    # dE / dN = (g_n - (g_n . n) n) / |N|
    dot = do("sum", g_n * unit, axis=-1)
    g_raw = do(
        "where",
        valid[:, None],
        (g_n - dot[:, None] * unit) / norm[:, None],
        g_n * 0.0,
    )
    # 3-neighbour branch: N = (v1 x v2 + v2 x v3 + v3 x v1) / 3
    g1_3 = (1.0 / 3.0) * _cross(v2 - v3, g_raw)
    g2_3 = (1.0 / 3.0) * _cross(v3 - v1, g_raw)
    g3_3 = (1.0 / 3.0) * _cross(v1 - v2, g_raw)
    # 2-neighbour branch: N = v1 x v2
    g1_2 = _cross(v2, g_raw)
    g2_2 = _cross(g_raw, v1)
    zero = g_raw * 0.0

    gv1 = do("where", is3[:, None], g1_3, do("where", is2[:, None], g1_2, zero))
    gv2 = do("where", is3[:, None], g2_3, do("where", is2[:, None], g2_2, zero))
    gv3 = do("where", is3[:, None], g3_3, zero)

    # Each v_m = r_{nb_m} - r_i contributes +gv_m to F_i, -gv_m to F_{nb_m},
    # and v_m (x) gv_m to virial.
    forces = (
        gv1
        + gv2
        + gv3
        - segment_sum(gv1, nb_atoms[:, 0], n_atoms)
        - segment_sum(gv2, nb_atoms[:, 1], n_atoms)
        - segment_sum(gv3, nb_atoms[:, 2], n_atoms)
    )
    virial_atom = None
    if with_stress:
        virial_atom = (
            v1[:, :, None] * gv1[:, None, :]
            + v2[:, :, None] * gv2[:, None, :]
            + v3[:, :, None] * gv3[:, None, :]
        )
    return forces, virial_atom


def compute_normals_pairs(
    vectors: Any,
    edge_a: Any,
    edge_b: Any,
    pair_mask: Any,
    *,
    with_cache: bool,
) -> tuple[Any, Any]:
    """Compute per-atom unit layer normals from ``(N, K)`` cross-product pairs.

    Backend-agnostic (pure ``do``), supporting ``ilp/tmd`` (up to 6
    same-sublayer neighbours, closed 6-ring or open chain for ``m < 6``).
    """
    n_atoms = int(pair_mask.shape[0])
    z_axis = do("zeros", (n_atoms, 3), like=vectors)
    z_axis = do(
        "stack",
        [z_axis[:, 0], z_axis[:, 1], z_axis[:, 2] + 1.0],
        axis=-1,
    )
    if int(vectors.shape[0]) == 0 or n_atoms == 0:
        if not with_cache:
            return z_axis, None
        zero_v = do(
            "zeros", (n_atoms, int(pair_mask.shape[1]), 3), like=vectors
        )
        false_m = pair_mask[:, 0] & False
        ones_n = do("ones", (n_atoms,), like=vectors)
        return z_axis, (zero_v, zero_v, pair_mask, false_m, ones_n, z_axis)
    va = vectors[edge_a]
    vb = vectors[edge_b]
    cross = _cross(va, vb)
    raw = do(
        "sum",
        do("where", pair_mask[..., None], cross, cross * 0.0),
        axis=1,
    )
    norm2 = do("sum", raw * raw, axis=-1)
    valid = norm2 > 1e-24
    norm = do("sqrt", do("where", valid, norm2, norm2 * 0.0 + 1.0))
    unit = do("where", valid[:, None], raw / norm[:, None], z_axis)
    if not with_cache:
        return unit, None
    return unit, (va, vb, pair_mask, valid, norm, unit)


def normals_backward_pairs(
    g_n: Any,
    cache: Any,
    atom_a: Any,
    atom_b: Any,
    n_atoms: int,
    *,
    with_stress: bool = True,
) -> tuple[Any, Any]:
    """Backpropagate ``dE / dn (N, 3)`` via :func:`compute_normals_pairs`."""
    va, vb, pair_mask, valid, norm, unit = cache
    dot = do("sum", g_n * unit, axis=-1)
    g_raw = do(
        "where",
        valid[:, None],
        (g_n - dot[:, None] * unit) / norm[:, None],
        g_n * 0.0,
    )
    g_raw_b = g_raw[:, None, :]
    mask3 = pair_mask[..., None]
    ga = do("where", mask3, _cross(vb, g_raw_b), va * 0.0)
    gb = do("where", mask3, _cross(g_raw_b, va), vb * 0.0)
    forces = (
        do("sum", ga + gb, axis=1)
        - segment_sum(
            do("reshape", ga, (-1, 3)),
            do("reshape", atom_a, (-1,)),
            n_atoms,
        )
        - segment_sum(
            do("reshape", gb, (-1, 3)),
            do("reshape", atom_b, (-1,)),
            n_atoms,
        )
    )
    virial_atom = None
    if with_stress:
        virial_atom = do(
            "sum",
            va[..., :, None] * ga[..., None, :]
            + vb[..., :, None] * gb[..., None, :],
            axis=1,
        )
    return forces, virial_atom


def taper_terms(r: Any, rcut: float, with_deriv: bool) -> tuple[Any, Any]:
    """LAMMPS 7th-order interlayer taper function ``Tap(r / rcut)``."""
    x = r / rcut
    x2 = x * x
    x3 = x2 * x
    x4 = x2 * x2
    tap = (((20.0 * x - 70.0) * x + 84.0) * x - 35.0) * x4 + 1.0
    if not with_deriv:
        return tap, None
    dtap = (((140.0 * x - 420.0) * x + 420.0) * x - 140.0) * x3 / rcut
    return tap, dtap
