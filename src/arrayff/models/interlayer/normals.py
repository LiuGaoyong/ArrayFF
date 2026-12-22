"""Local layer-normal computation and analytic backpropagation for 2D sheets."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do, segment_sum

__all__ = [
    "build_intralayer_triples",
    "compute_normals",
    "infer_layers",
    "normals_backward",
    "taper_terms",
]


def infer_layers(
    atoms: Atoms,
    source: np.ndarray,
    target: np.ndarray,
    distances: np.ndarray,
    rcut_pair: np.ndarray,
    explicit: np.ndarray | None = None,
) -> np.ndarray:
    """Return integer layer (molecule) ID per atom.

    Uses ``explicit`` if provided, then ``atoms.arrays["mol-id"]`` or
    ``atoms.arrays["layer"]``, and otherwise assigns connected components of
    intralayer covalent bonds (``distances < rcut_pair``).
    """
    n = len(atoms)
    if explicit is not None:
        return np.asarray(explicit, dtype=np.int64)
    for key in ("mol-id", "layer", "mol_id"):
        if key in atoms.arrays:
            return np.asarray(atoms.arrays[key], dtype=np.int64)
    intra = distances < rcut_pair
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
