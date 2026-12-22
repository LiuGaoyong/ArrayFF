"""Array kernels of the UF3 two- and three-body terms.

Two-body: ``E_2 = sum_{i != j} V_ab(r_ij)`` over the directed pair list (each
unordered pair counts twice, the LAMMPS ``pair_style uf3`` convention),
``V_ab(r) = sum_n c_n B_n(r)``.

Three-body: ``E_3 = sum_i sum_{j < k} V_abc(r_ij, r_ik, r_jk)`` over the
triplet list, ``V = sum_lmn c_lmn B_l(r_ij) B_m(r_ik) B_n(r_jk)``.  The
coefficient table of an element triple is stored once with its two
neighbours in canonical order; triplets whose neighbours come in the other
order swap ``r_ij`` and ``r_ik`` (flag ``triple_swap``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from arrayff.core.bspline import bspline_basis
from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import PairView, pair_view

__all__ = [
    "ThreeBody",
    "TwoBody",
    "pack_triple_cells",
    "three_body",
    "three_body_forces",
    "three_body_virial",
    "two_body",
]


def pack_triple_cells(coeff: Any) -> tuple[Any, tuple[int, int, int]]:
    """Pre-pack ``(R, N1, N2, N3)`` 3B spline coefficients into 1D cells.

    Returns ``(cells, (s1, s2, s3))`` where ``cells`` has shape
    ``(R * s1 * s2 * s3, 16, 4)`` and ``s_k = N_k - 3`` is the number of
    cubic intervals along axis ``k``.  Each cell holds the 64 contiguous
    coefficients ``coeff[r, f1:f1+4, f2:f2+4, f3:f3+4]``, replacing 4D
    broadcast fancy indexing with a single 1D gather.
    """
    _, n1, n2, n3 = coeff.shape
    s1, s2, s3 = int(n1) - 3, int(n2) - 3, int(n3) - 3
    if hasattr(coeff, "unfold"):
        # Zero-copy sliding window view on PyTorch tensors.
        cells = coeff.unfold(1, 4, 1).unfold(2, 4, 1).unfold(3, 4, 1)
        return cells.reshape(-1, 16, 4), (s1, s2, s3)
    w1 = do("stack", [coeff[:, i : s1 + i, :, :] for i in range(4)], axis=2)
    w2 = do(
        "stack", [w1[:, :, :, j : s2 + j, :] for j in range(4)], axis=4
    )
    w3 = do(
        "stack", [w2[:, :, :, :, :, k : s3 + k] for k in range(4)], axis=6
    )
    # (R, s1, 4, s2, 4, s3, 4) -> (R, s1, s2, s3, 4, 4, 4) -> (-1, 16, 4)
    cells = do("transpose", w3, (0, 1, 3, 5, 2, 4, 6))
    return do("reshape", cells, (-1, 16, 4)), (s1, s2, s3)


class TwoBody(NamedTuple):
    view: PairView
    value: Any  # directed pair energies V(r), masked; E_2 = sum(value)
    coefficient: Any  # 2 dV/dr / r, masked (None unless requested)


class ThreeBody(NamedTuple):
    value: Any  # (T,) triplet energies, masked
    grad_ij: Any  # (T, 3) dE/d d_ij (None unless requested)
    grad_ik: Any  # (T, 3) dE/d d_ik
    d_ij: Any
    d_ik: Any
    center: Any  # (T,) centre atom indices (after optional active filtering)
    first: Any  # (T,) first neighbour atom indices
    second: Any  # (T,) second neighbour atom indices


def two_body(
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    *,
    with_derivative: bool,
) -> TwoBody:
    view = pair_view(system, nbrs.pairs)
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    cutoff2 = params.get("cutoff2")
    inside = view.valid(
        do("logical_and", view.r < cutoff2, view.r > 0.0)
        if cutoff2 is not None
        else view.r > 0.0
    )
    act = (
        active_indices(inside, keep_empty=True)
        if (not view.padded and cutoff2 is not None)
        else None
    )
    pair_coeff = params["pair_coeff"]
    flat = do("reshape", pair_coeff, (-1,))
    if act is not None:
        n_edges = int(view.r.shape[0])
        if int(act.shape[0]) == 0:
            zeros_e = do("zeros", (n_edges,), like=view.r)
            return TwoBody(view, zeros_e, zeros_e if with_derivative else None)
        r_a = view.r[act]
        rows_a = params["pair_row"][si[act], sj[act]]
        first, basis, slope = bspline_basis(
            r_a, params["pair_knots"], rows_a, with_derivative=with_derivative
        )
        base = rows_a * pair_coeff.shape[1] + first
        c0, c1, c2, c3 = (
            flat[base],
            flat[base + 1],
            flat[base + 2],
            flat[base + 3],
        )
        val_a = (
            c0 * basis[..., 0]
            + c1 * basis[..., 1]
            + c2 * basis[..., 2]
            + c3 * basis[..., 3]
        )
        value = segment_sum(val_a, act, n_edges)
        coefficient = None
        if with_derivative:
            deriv_a = (
                c0 * slope[..., 0]
                + c1 * slope[..., 1]
                + c2 * slope[..., 2]
                + c3 * slope[..., 3]
            )
            coefficient = segment_sum(2.0 * deriv_a / r_a, act, n_edges)
        return TwoBody(view, value, coefficient)

    rows = params["pair_row"][si, sj]
    r = do("where", inside, view.r, 1.0)
    first, basis, slope = bspline_basis(
        r, params["pair_knots"], rows, with_derivative=with_derivative
    )
    base = rows * pair_coeff.shape[1] + first
    c0, c1, c2, c3 = flat[base], flat[base + 1], flat[base + 2], flat[base + 3]
    value = do(
        "where",
        inside,
        c0 * basis[..., 0]
        + c1 * basis[..., 1]
        + c2 * basis[..., 2]
        + c3 * basis[..., 3],
        0.0,
    )
    coefficient = None
    if with_derivative:
        derivative = (
            c0 * slope[..., 0]
            + c1 * slope[..., 1]
            + c2 * slope[..., 2]
            + c3 * slope[..., 3]
        )
        # Both directions of a pair carry V(r): the pair force uses 2 V'.
        coefficient = do("where", inside, 2.0 * derivative / r, 0.0)
    return TwoBody(view, value, coefficient)


def _is_numpy_large(arr: Any, threshold: int = 16384) -> bool:
    return type(arr) is np.ndarray and int(arr.shape[0]) > threshold


def _contract_3b_numpy(
    triple_cells: np.ndarray,
    cell_idx: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
    s1: np.ndarray | None,
    s2: np.ndarray | None,
    s3: np.ndarray | None,
    chunk: int = 16384,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Cache-blocked 3B B-spline contraction on eager NumPy.

    Streams ``(chunk, 16, 4)`` (~8 MB) blocks inside L2/L3 cache instead of
    materialising a single ``(T, 16, 4)`` (~180 MB) temporary for large ``T``.
    """
    n = int(cell_idx.shape[0])
    dtype = b1.dtype
    value = np.empty(n, dtype=dtype)
    with_deriv = s1 is not None and s2 is not None and s3 is not None
    g1 = np.empty(n, dtype=dtype) if with_deriv else None
    g2 = np.empty(n, dtype=dtype) if with_deriv else None
    g3 = np.empty(n, dtype=dtype) if with_deriv else None

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        c = triple_cells[cell_idx[start:stop]]
        b1c = b1[start:stop]
        b2c = b2[start:stop]
        b3c = b3[start:stop]
        if not with_deriv:
            m_b3 = (c @ b3c[:, :, None]).reshape(-1, 4, 4)
            v_a = (m_b3 @ b2c[:, :, None]).reshape(-1, 4)
            value[start:stop] = np.einsum("ij,ij->i", v_a, b1c)
        else:
            assert s1 is not None and s2 is not None and s3 is not None
            assert g1 is not None and g2 is not None and g3 is not None
            bs3 = np.stack((b3c, s3[start:stop]), axis=-1)
            m_bs3 = (c @ bs3).reshape(-1, 4, 4, 2)
            m_b3 = m_bs3[..., 0]
            m_s3 = m_bs3[..., 1]
            bs2 = np.stack((b2c, s2[start:stop]), axis=-1)
            v_bs2 = m_b3 @ bs2
            v_a = v_bs2[..., 0]
            v_a_s2 = v_bs2[..., 1]
            value[start:stop] = np.einsum("ij,ij->i", v_a, b1c)
            g1[start:stop] = np.einsum("ij,ij->i", v_a, s1[start:stop])
            g2[start:stop] = np.einsum("ij,ij->i", v_a_s2, b1c)
            v_a_s3 = (m_s3 @ b2c[:, :, None]).reshape(-1, 4)
            g3[start:stop] = np.einsum("ij,ij->i", v_a_s3, b1c)

    return value, g1, g2, g3


def three_body(
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    view: PairView,
    *,
    with_derivative: bool,
) -> ThreeBody:
    triplets = nbrs.triplets
    vectors = do("reshape", view.vectors, (-1, 3))
    edge_r = do("reshape", view.r, (-1,))
    edge_first = triplets.edge_first
    edge_second = triplets.edge_second
    center = triplets.center
    first_atom = triplets.first
    second_atom = triplets.second
    mask = triplets.mask

    r_ij = edge_r[edge_first]
    r_ik = edge_r[edge_second]

    # On non-padded eager paths, drop skin-margin triplets whose r_ij or r_ik
    # is already outside cutoff3 (they contribute identically zero).
    tri_active = None
    if mask is None and params.get("filter_active", True):
        cutoff3 = params["cutoff3"]
        tri_active = active_indices(
            do("logical_and", r_ij < cutoff3, r_ik < cutoff3)
        )
        if tri_active is not None:
            edge_first = edge_first[tri_active]
            edge_second = edge_second[tri_active]
            center = center[tri_active]
            first_atom = first_atom[tri_active]
            second_atom = second_atom[tri_active]
            r_ij = r_ij[tri_active]
            r_ik = r_ik[tri_active]

    d_ij = vectors[edge_first]
    d_ik = vectors[edge_second]
    d_jk = d_ik - d_ij

    sq_jk = do("sum", d_jk * d_jk, axis=-1)
    cutoff3_jk = params.get("cutoff3_jk")
    if (
        mask is None
        and cutoff3_jk is not None
        and params.get("filter_active", True)
    ):
        jk_act = active_indices(
            do("logical_and", sq_jk < cutoff3_jk * cutoff3_jk, sq_jk > 0.0),
            keep_empty=True,
        )
        if jk_act is not None:
            if int(jk_act.shape[0]) == 0:
                empty_v = do("zeros", (0,), like=edge_r)
                empty_g = (
                    do("zeros", (0, 3), like=edge_r)
                    if with_derivative
                    else None
                )
                return ThreeBody(
                    empty_v,
                    empty_g,
                    empty_g,
                    d_ij[jk_act],
                    d_ik[jk_act],
                    center[jk_act],
                    first_atom[jk_act],
                    second_atom[jk_act],
                )
            edge_first = edge_first[jk_act]
            edge_second = edge_second[jk_act]
            center = center[jk_act]
            first_atom = first_atom[jk_act]
            second_atom = second_atom[jk_act]
            r_ij = r_ij[jk_act]
            r_ik = r_ik[jk_act]
            d_ij = d_ij[jk_act]
            d_ik = d_ik[jk_act]
            d_jk = d_jk[jk_act]
            sq_jk = sq_jk[jk_act]
    if mask is not None:
        valid_jk = do("logical_and", mask, sq_jk > 0.0)
        valid_ij = do("logical_and", mask, r_ij > 0.0)
        valid_ik = do("logical_and", mask, r_ik > 0.0)
    else:
        valid_jk = sq_jk > 0.0
        valid_ij = r_ij > 0.0
        valid_ik = r_ik > 0.0
    sq_jk = do("where", valid_jk, sq_jk, 1.0)
    r_ij = do("where", valid_ij, r_ij, 1.0)
    r_ik = do("where", valid_ik, r_ik, 1.0)
    r_jk = do("sqrt", sq_jk)

    species = system.species
    si = species[center]
    sj = species[first_atom]
    sk = species[second_atom]
    rows = params["triple_row"][si, sj, sk]
    any_swap = params.get("any_swap", True)
    swap = params["triple_swap"][si, sj, sk] if any_swap else None

    # When every active 3B row shares the same radial knot vector on ij/ik,
    # evaluate the B-spline basis once per edge instead of ~14x per edge.
    if params.get("shared_radial_knots", False):
        if tri_active is not None:
            edge_active = edge_r < params["cutoff3"]
            eval_r = edge_r[edge_active]
            edge_rows = do(
                "zeros_like", do("reshape", view.neighbour, (-1,))[edge_active]
            )
            remap = do("cumsum", do("astype", edge_active, "int64"), 0) - 1
            ef_idx = remap[edge_first]
            es_idx = remap[edge_second]
        else:
            eval_r = edge_r
            edge_rows = do("reshape", do("zeros_like", view.neighbour), (-1,))
            ef_idx = edge_first
            es_idx = edge_second
        ef, eb, es = bspline_basis(
            eval_r,
            params["knots_ij"],
            edge_rows,
            with_derivative=with_derivative,
        )
        f_ij, b_ij = ef[ef_idx], eb[ef_idx]
        f_ik, b_ik = ef[es_idx], eb[es_idx]
        if any_swap:
            assert swap is not None
            f1 = do("where", swap, f_ik, f_ij)
            f2 = do("where", swap, f_ij, f_ik)
            b1 = do("where", swap[:, None], b_ik, b_ij)
            b2 = do("where", swap[:, None], b_ij, b_ik)
            if with_derivative:
                s_ij, s_ik = es[ef_idx], es[es_idx]
                s1 = do("where", swap[:, None], s_ik, s_ij)
                s2 = do("where", swap[:, None], s_ij, s_ik)
            else:
                s1 = s2 = None
        else:
            f1, f2 = f_ij, f_ik
            b1, b2 = b_ij, b_ik
            if with_derivative:
                s1, s2 = es[ef_idx], es[es_idx]
            else:
                s1 = s2 = None
    else:
        if any_swap:
            x1 = do("where", swap, r_ik, r_ij)
            x2 = do("where", swap, r_ij, r_ik)
        else:
            x1, x2 = r_ij, r_ik
        f1, b1, s1 = bspline_basis(
            x1, params["knots_ij"], rows, with_derivative=with_derivative
        )
        f2, b2, s2 = bspline_basis(
            x2, params["knots_ik"], rows, with_derivative=with_derivative
        )

    f3, b3, s3 = bspline_basis(
        r_jk, params["knots_jk"], rows, with_derivative=with_derivative
    )

    # Single 1D gather from the pre-packed (R*s1*s2*s3, 16, 4) cell table.
    s1_n, s2_n, s3_n = params["triple_strides"]
    cell_idx = ((rows * s1_n + f1) * s2_n + f2) * s3_n + f3

    if _is_numpy_large(b1):
        value, g1, g2, g3 = _contract_3b_numpy(
            params["triple_cells"], cell_idx, b1, b2, b3, s1, s2, s3
        )
        if mask is not None:
            value = do("where", mask, value, 0.0)
        if not with_derivative:
            return ThreeBody(
                value, None, None, d_ij, d_ik, center, first_atom, second_atom
            )
        assert g1 is not None and g2 is not None and g3 is not None
    else:
        coeff_16x4 = params["triple_cells"][cell_idx]

        # Factored 3D contraction: fuse b3/s3 and b2/s2 when derivatives are
        # needed so the (T, 16, 4) coefficient table is streamed only once.
        if not with_derivative:
            m_b3 = do(
                "reshape", do("matmul", coeff_16x4, b3[:, :, None]), (-1, 4, 4)
            )
            v_a = do("reshape", do("matmul", m_b3, b2[:, :, None]), (-1, 4))
            value = do("sum", v_a * b1, axis=-1)
            if mask is not None:
                value = do("where", mask, value, 0.0)
            return ThreeBody(
                value, None, None, d_ij, d_ik, center, first_atom, second_atom
            )

        bs3 = do("stack", [b3, s3], axis=-1)
        m_bs3 = do("reshape", do("matmul", coeff_16x4, bs3), (-1, 4, 4, 2))
        m_b3, m_s3 = m_bs3[..., 0], m_bs3[..., 1]
        bs2 = do("stack", [b2, s2], axis=-1)
        v_bs2 = do("matmul", m_b3, bs2)
        v_a, v_a_s2 = v_bs2[..., 0], v_bs2[..., 1]
        value = do("sum", v_a * b1, axis=-1)
        if mask is not None:
            value = do("where", mask, value, 0.0)

        g1 = do("sum", v_a * s1, axis=-1)
        g2 = do("sum", v_a_s2 * b1, axis=-1)
        v_a_s3 = do("reshape", do("matmul", m_s3, b2[:, :, None]), (-1, 4))
        g3 = do("sum", v_a_s3 * b1, axis=-1)

    if any_swap:
        g_ij = do("where", swap, g2, g1)
        g_ik = do("where", swap, g1, g2)
    else:
        g_ij, g_ik = g1, g2
    unit_jk = do(
        "where", valid_jk[:, None], g3[:, None] * d_jk / r_jk[:, None], 0.0
    )
    grad_ij = (
        do(
            "where",
            valid_ij[:, None],
            g_ij[:, None] * d_ij / r_ij[:, None],
            0.0,
        )
        - unit_jk
    )
    grad_ik = (
        do(
            "where",
            valid_ik[:, None],
            g_ik[:, None] * d_ik / r_ik[:, None],
            0.0,
        )
        + unit_jk
    )
    if mask is not None:
        grad_ij = do("where", mask[:, None], grad_ij, 0.0)
        grad_ik = do("where", mask[:, None], grad_ik, 0.0)
    return ThreeBody(
        value, grad_ij, grad_ik, d_ij, d_ik, center, first_atom, second_atom
    )


def three_body_forces(terms: ThreeBody, nbrs: Neighbors, n_atoms: int) -> Any:
    del nbrs
    total = terms.grad_ij + terms.grad_ik
    return (
        segment_sum(total, terms.center, n_atoms)
        - segment_sum(terms.grad_ij, terms.first, n_atoms)
        - segment_sum(terms.grad_ik, terms.second, n_atoms)
    )


def three_body_virial(terms: ThreeBody, nbrs: Neighbors, system: System) -> Any:
    """``(B, 3, 3)`` virial ``sum d (x) dE/dd`` of the triplets."""
    del nbrs
    if system.n_graphs == 1:
        total = do("einsum", "ei,ej->ij", terms.d_ij, terms.grad_ij) + do(
            "einsum", "ei,ej->ij", terms.d_ik, terms.grad_ik
        )
        return do("reshape", total, (1, 3, 3))
    outer = terms.d_ij[:, :, None] * terms.grad_ij[:, None, :] + (
        terms.d_ik[:, :, None] * terms.grad_ik[:, None, :]
    )
    per_atom = segment_sum(outer, terms.center, system.n_atoms)
    return graph_sum(per_atom, system)
