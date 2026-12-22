"""MEAM radial cutoff, elliptical screening, and build-time triplet pruning."""

from __future__ import annotations

import dataclasses as dc
import math
from typing import Any

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum, to_backend
from arrayff.neighbors._manybody import TripletList

_CMIN = 2.0
_CMAX = 2.8


@dc.dataclass(frozen=True)
class _MEAMSymmetry:
    """Canonical undirected edge mapping for symmetric MEAM screening."""

    is_canon: Any
    canon_of: Any
    rev_edge: Any
    canon_idx: Any

    def to_backend(self, backend: str, device: Any = None) -> _MEAMSymmetry:
        return _MEAMSymmetry(
            is_canon=to_backend(self.is_canon, backend, device=device),
            canon_of=to_backend(self.canon_of, backend, device=device),
            rev_edge=to_backend(self.rev_edge, backend, device=device),
            canon_idx=to_backend(self.canon_idx, backend, device=device),
        )


def _build_edge_symmetry(pairs: Any) -> _MEAMSymmetry | None:
    """Map every edge ``(i->j, +S)`` to its reverse ``(j->i, -S)`` (numpy)."""
    src = np.asarray(pairs.source)
    tgt = np.asarray(pairs.target)
    n_edges = int(src.shape[0])
    if n_edges == 0 or n_edges % 2 != 0:
        return None
    sx = np.asarray(pairs.shift_x)
    sy = np.asarray(pairs.shift_y)
    sz = np.asarray(pairs.shift_z)
    fwd_order = np.lexsort((sz, sy, sx, tgt, src))
    rev_order = np.lexsort((-sz, -sy, -sx, src, tgt))
    if not (
        np.array_equal(src[fwd_order], tgt[rev_order])
        and np.array_equal(tgt[fwd_order], src[rev_order])
        and np.array_equal(sx[fwd_order], -sx[rev_order])
        and np.array_equal(sy[fwd_order], -sy[rev_order])
        and np.array_equal(sz[fwd_order], -sz[rev_order])
    ):
        return None
    rev_edge = np.empty(n_edges, dtype=np.int64)
    rev_edge[fwd_order] = rev_order
    if np.any(rev_edge == np.arange(n_edges, dtype=np.int64)):
        return None
    pos_shift = (
        (sx > 0)
        | ((sx == 0) & (sy > 0))
        | ((sx == 0) & (sy == 0) & (sz > 0))
    )
    is_canon = (src < tgt) | ((src == tgt) & pos_shift)
    canon_idx = np.flatnonzero(is_canon).astype(np.int64)
    if int(canon_idx.shape[0]) * 2 != n_edges:
        return None
    canon_of = np.where(is_canon, np.arange(n_edges, dtype=np.int64), rev_edge)
    return _MEAMSymmetry(
        is_canon=is_canon,
        canon_of=canon_of,
        rev_edge=rev_edge,
        canon_idx=canon_idx,
    )


def _merge_canon_grad(
    g_screen: Any, sym: _MEAMSymmetry, count: int
) -> Any:
    """Fold ``g_screen[rev[e]]`` onto canonical edge ``e``."""
    if type(g_screen) is np.ndarray and type(sym.canon_idx) is np.ndarray:
        out = np.zeros(count, dtype=g_screen.dtype)
        ci = sym.canon_idx
        out[ci] = g_screen[ci] + g_screen[sym.rev_edge[ci]]
        return out
    return segment_sum(g_screen, sym.canon_of, count)


def _ebound(cmax: float) -> float:
    if cmax <= 2.0:
        return 1.0
    return cmax * cmax / (4.0 * (cmax - 1.0))


def _take_triplets(triplets: TripletList, index: np.ndarray) -> TripletList:
    """The triplets at positions ``index`` (numpy)."""
    values = {}
    for field in dc.fields(triplets):
        value = getattr(triplets, field.name)
        if value is not None:
            values[field.name] = np.take(np.asarray(value), index)
    return TripletList(**values)


def _prune_triplets(
    triplets: TripletList,
    vectors: np.ndarray,
    rc: float,
    bound: float,
    margin: float,
    is_canon: np.ndarray | None = None,
) -> TripletList:
    """Drop the triplets whose ``s_ijk`` cannot matter (numpy, build time)."""
    if len(triplets) == 0:
        return triplets
    first = np.asarray(triplets.edge_first)
    second = np.asarray(triplets.edge_second)
    slack = 1e-4
    length = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    near = length - margin < rc * (1.0 + slack)
    near_first = (
        near[first] if is_canon is None else (is_canon[first] & near[first])
    )
    near_second = (
        near[second] if is_canon is None else (is_canon[second] & near[second])
    )
    if math.isinf(bound):
        index = np.flatnonzero(near_first | near_second)
        if len(index) == len(first):
            return triplets
        return _take_triplets(triplets, index)
    reach = margin + math.sqrt(bound * (1.0 + slack)) * (length + margin)
    reach2 = reach * reach
    one = near_first & (length[second] <= reach[first])
    two = near_second & (length[first] <= reach[second])
    index = np.flatnonzero(one | two)
    a, b = first[index], second[index]
    gap = vectors[b] - vectors[a]
    across = np.einsum("ij,ij->i", gap, gap)
    alive = (one[index] & (across <= reach2[a])) | (
        two[index] & (across <= reach2[b])
    )
    index = index[alive]
    if len(index) == len(first):
        return triplets
    return _take_triplets(triplets, index)


def _numpy_triplet_r12(
    vectors: Any, first: Any, second: Any
) -> np.ndarray | None:
    """Compute ``||v[second] - v[first]||^2`` without ``(T, 3)`` temporaries."""
    if type(vectors) is not np.ndarray:
        return None
    vx = np.ascontiguousarray(vectors[:, 0])
    vy = np.ascontiguousarray(vectors[:, 1])
    vz = np.ascontiguousarray(vectors[:, 2])
    dx = vx[second] - vx[first]
    r12 = dx * dx
    dy = vy[second] - vy[first]
    r12 += dy * dy
    dz = vz[second] - vz[first]
    r12 += dz * dz
    return r12


# -- backend-agnostic kernels (``do`` only) ----------------------------------


def _cutoff_terms(r, rc, delr, slopes=True) -> tuple[Any, Any]:
    """``fc`` and ``d fc / dr``."""
    x = (rc - r) / delr
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    if not slopes:
        return inner * inner, None
    slope = -8.0 * inner * tail / delr
    return inner * inner, do("where", live, slope, slope * 0.0)


def _switch_terms(
    xik, xjk, cmin, cmax, slopes=True, bound=None
) -> tuple[Any, Any, Any]:
    """``s_ijk`` and its derivatives in ``xik`` and ``xjk``."""
    difference = xik - xjk
    square = difference * difference
    denominator = 1.0 - square
    if bound is None:
        safe_cm = do("where", cmax > 2.0, cmax, cmax * 0.0 + 2.0)
        bound = do(
            "where",
            cmax > 2.0,
            safe_cm * safe_cm / (4.0 * (safe_cm - 1.0)),
            cmax * 0.0 + 1.0,
        )
    outside = (denominator <= 1e-8) | (xik > bound) | (xjk > bound)
    safe = do("where", outside, denominator * 0.0 + 1.0, denominator)
    numerator = 2.0 * (xik + xjk) - square - 1.0
    width = cmax - cmin
    x = (numerator / safe - cmin) / width
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    zero = x * 0.0
    value = do("where", outside, zero + 1.0, inner * inner)
    if not slopes:
        return value, None, None
    dsdc = do("where", live, 8.0 * inner * tail / width, zero)
    dsdc = do("where", outside, zero, dsdc)
    cross = 2.0 * difference * numerator / (safe * safe)
    dik = dsdc * ((2.0 - 2.0 * difference) / safe + cross)
    djk = dsdc * ((2.0 + 2.0 * difference) / safe - cross)
    return value, dik, djk


def _switch_terms_compact(
    xik, xjk, cmin_tab, cmax_tab, bound, c_idx, s1_idx, s2_idx, slopes=True
) -> tuple[Any, Any, Any, Any] | None:
    """Sparse eager version of :func:`_switch_terms`.

    Compacts to triplets inside the screening ellipse before gathering
    ``cmin``/``cmax`` and computing the polynomial and its derivatives.
    Returns ``None`` on traced backends.
    """
    difference = xik - xjk
    square = difference * difference
    denominator = 1.0 - square
    in_ellipse = (denominator > 1e-8) & (xik <= bound) & (xjk <= bound)
    idx = active_indices(in_ellipse, keep_empty=True)
    if idx is None:
        return None
    xik_a = xik[idx]
    xjk_a = xjk[idx]
    diff_a = difference[idx]
    sq_a = square[idx]
    denom_a = denominator[idx]
    if cmin_tab.shape[0] == 1:
        cmin_a = cmin_tab[0, 0, 0]
        cmax_a = cmax_tab[0, 0, 0]
    else:
        ca = c_idx[idx]
        s1a = s1_idx[idx]
        s2a = s2_idx[idx]
        cmin_a = cmin_tab[ca, s1a, s2a]
        cmax_a = cmax_tab[ca, s1a, s2a]
    numerator = 2.0 * (xik_a + xjk_a) - sq_a - 1.0
    width = cmax_a - cmin_a
    x = (numerator / denom_a - cmin_a) / width
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    value = inner * inner
    if not slopes:
        return idx, value, None, None
    dsdc = do("where", live, 8.0 * inner * tail / width, x * 0.0)
    cross = 2.0 * diff_a * numerator / (denom_a * denom_a)
    dik = dsdc * ((2.0 - 2.0 * diff_a) / denom_a + cross)
    djk = dsdc * ((2.0 + 2.0 * diff_a) / denom_a - cross)
    return idx, value, dik, djk


def _screening_terms(
    view, nbrs, species, params, slopes=True, live=None
) -> tuple[Any, Any]:
    """``S_ij`` of every edge plus triplet derivative cache."""
    triplets = nbrs.triplets
    count = int(view.r.shape[0])
    if triplets is None or int(triplets.center.shape[0]) == 0:
        return view.r * 0.0 + 1.0, None
    sym = nbrs.extras if isinstance(nbrs.extras, _MEAMSymmetry) else None
    first = triplets.edge_first
    second = triplets.edge_second
    r2_edges = view.r * view.r
    cmin, cmax = params["cmin"], params["cmax"]
    ebound = params.get("ebound")
    single_elem = int(cmin.shape[0]) == 1

    # Eager sparse path: prune by canonical half-edge, live rc cutoff, and
    # multiplication-only ellipse bounds before computing r12 or divisions.
    if ebound is not None:
        e1_ok = sym.is_canon[first] if sym is not None else None
        e2_ok = sym.is_canon[second] if sym is not None else None
        if live is not None:
            e1_ok = (
                live[first]
                if e1_ok is None
                else do("logical_and", e1_ok, live[first])
            )
            e2_ok = (
                live[second]
                if e2_ok is None
                else do("logical_and", e2_ok, live[second])
            )

        t_center = triplets.center
        t_first = triplets.first
        t_second = triplets.second
        f_cur, s_cur = first, second
        e1_cur, e2_cur = e1_ok, e2_ok

        probe_ok = True
        if e1_cur is not None and e2_cur is not None:
            live_t = active_indices(
                do("logical_or", e1_cur, e2_cur), keep_empty=True
            )
            if live_t is None:
                probe_ok = False
            else:
                if int(live_t.shape[0]) == 0:
                    return view.r * 0.0 + 1.0, None
                f_cur = f_cur[live_t]
                s_cur = s_cur[live_t]
                e1_cur = e1_cur[live_t]
                e2_cur = e2_cur[live_t]
                if not single_elem:
                    t_center = t_center[live_t]
                    t_first = t_first[live_t]
                    t_second = t_second[live_t]

        if probe_ok:
            r1_c = r2_edges[f_cur]
            r2_c = r2_edges[s_cur]
            if single_elem:
                c_sp = f_sp = s_sp = None
                b1_c = ebound[0, 0, 0]
                b2_c = b1_c
            else:
                c_sp = species[t_center]
                f_sp = species[t_first]
                s_sp = species[t_second]
                b1_c = ebound[c_sp, f_sp, s_sp]
                b2_c = ebound[c_sp, s_sp, f_sp]
            cand1 = r2_c <= b1_c * r1_c
            cand2 = r1_c <= b2_c * r2_c
            if e1_cur is not None and e2_cur is not None:
                cand1 = do("logical_and", e1_cur, cand1)
                cand2 = do("logical_and", e2_cur, cand2)
            need = active_indices(
                do("logical_or", cand1, cand2), keep_empty=True
            )
        else:
            need = None

        if need is not None:
            if int(need.shape[0]) == 0:
                return view.r * 0.0 + 1.0, None
            f_n = f_cur[need]
            s_n = s_cur[need]
            r1_n = r1_c[need]
            r2_n = r2_c[need]
            cand1_n = cand1[need]
            cand2_n = cand2[need]
            if single_elem:
                c_n = f_sp_n = s_sp_n = None
                b1_n = b1_c
                b2_n = b2_c
            else:
                assert (
                    c_sp is not None
                    and f_sp is not None
                    and s_sp is not None
                )
                c_n = c_sp[need]
                f_sp_n = f_sp[need]
                s_sp_n = s_sp[need]
                b1_n = b1_c[need]
                b2_n = b2_c[need]

            r12_np = _numpy_triplet_r12(view.vectors, f_n, s_n)
            if r12_np is not None:
                r12_n: Any = r12_np
            else:
                gap_n = view.vectors[s_n] - view.vectors[f_n]
                r12_n = do("sum", gap_n * gap_n, axis=-1)

            i1_pre = active_indices(
                do("logical_and", cand1_n, r12_n <= b1_n * r1_n),
                keep_empty=True,
            )
            i2_pre = active_indices(
                do("logical_and", cand2_n, r12_n <= b2_n * r2_n),
                keep_empty=True,
            )
            assert i1_pre is not None and i2_pre is not None
            comp1 = _switch_terms_compact(
                r2_n[i1_pre] / r1_n[i1_pre],
                r12_n[i1_pre] / r1_n[i1_pre],
                cmin,
                cmax,
                b1_n if single_elem else b1_n[i1_pre],
                None if c_n is None else c_n[i1_pre],
                None if f_sp_n is None else f_sp_n[i1_pre],
                None if s_sp_n is None else s_sp_n[i1_pre],
                slopes,
            )
            comp2 = _switch_terms_compact(
                r1_n[i2_pre] / r2_n[i2_pre],
                r12_n[i2_pre] / r2_n[i2_pre],
                cmin,
                cmax,
                b2_n if single_elem else b2_n[i2_pre],
                None if c_n is None else c_n[i2_pre],
                None if s_sp_n is None else s_sp_n[i2_pre],
                None if f_sp_n is None else f_sp_n[i2_pre],
                slopes,
            )
            assert comp1 is not None and comp2 is not None
            sub1, val1, dik1, djk1 = comp1
            sub2, val2, dik2, djk2 = comp2
            idx1 = i1_pre[sub1]
            idx2 = i2_pre[sub2]
            a1_act = active_indices(val1 < 1.0, keep_empty=True)
            a2_act = active_indices(val2 < 1.0, keep_empty=True)
            assert a1_act is not None and a2_act is not None
            factors = do("concatenate", [val1[a1_act], val2[a2_act]], axis=0)
            edges = do(
                "concatenate",
                [f_n[idx1[a1_act]], s_n[idx2[a2_act]]],
                axis=0,
            )
            blocked = factors <= 0.0
            safe = do("where", blocked, factors * 0.0 + 1.0, factors)
            total = segment_sum(do("log", safe), edges, count)
            hits = segment_sum(
                do("where", blocked, factors * 0.0 + 1.0, factors * 0.0),
                edges,
                count,
            )
            screen = do("where", hits > 0.0, total * 0.0, do("exp", total))
            if sym is not None:
                screen = screen[sym.canon_of]
            if not slopes:
                return screen, None
            l1 = active_indices((val1 > 0.0) & (val1 < 1.0), keep_empty=True)
            l2 = active_indices((val2 > 0.0) & (val2 < 1.0), keep_empty=True)
            assert l1 is not None and l2 is not None
            i1 = idx1[l1]
            i2 = idx2[l2]
            e_a = do("concatenate", [f_n[i1], s_n[i2]], axis=0)
            e_b = do("concatenate", [s_n[i1], f_n[i2]], axis=0)
            d_a = view.vectors[e_a]
            d_b = view.vectors[e_b]
            r_a = r2_edges[e_a]
            r_b = r2_edges[e_b]
            r_ab = do("concatenate", [r12_n[i1], r12_n[i2]], axis=0)
            val_l = do("concatenate", [val1[l1], val2[l2]], axis=0)
            a_l = do("concatenate", [dik1[l1], dik2[l2]], axis=0)
            b_l = do("concatenate", [djk1[l1], djk2[l2]], axis=0)
            return screen, (
                "compact",
                (e_a, e_b, d_a, d_b, r_a, r_b, r_ab, val_l, a_l, b_l, sym),
            )

    r1 = r2_edges[first]
    r2 = r2_edges[second]
    d_first = view.vectors[first]
    d_second = view.vectors[second]
    gap = d_second - d_first
    r12 = do("sum", gap * gap, axis=-1)
    centre = species[triplets.center]
    s_first = species[triplets.first]
    s_second = species[triplets.second]
    b1_tab = ebound[centre, s_first, s_second] if ebound is not None else None
    b2_tab = ebound[centre, s_second, s_first] if ebound is not None else None
    cmin1 = cmin[centre, s_first, s_second]
    cmax1 = cmax[centre, s_first, s_second]
    cmin2 = cmin[centre, s_second, s_first]
    cmax2 = cmax[centre, s_second, s_first]
    one, a1, b1 = _switch_terms(r2 / r1, r12 / r1, cmin1, cmax1, slopes, b1_tab)
    two, a2, b2 = _switch_terms(r1 / r2, r12 / r2, cmin2, cmax2, slopes, b2_tab)
    if sym is not None:
        m1 = sym.is_canon[first]
        m2 = sym.is_canon[second]
        one = do("where", m1, one, one * 0.0 + 1.0)
        two = do("where", m2, two, two * 0.0 + 1.0)
        if slopes:
            a1 = do("where", m1, a1, a1 * 0.0)
            b1 = do("where", m1, b1, b1 * 0.0)
            a2 = do("where", m2, a2, a2 * 0.0)
            b2 = do("where", m2, b2, b2 * 0.0)
    factors = do("concatenate", [one, two], axis=0)
    edges = do("concatenate", [first, second], axis=0)
    blocked = factors <= 0.0
    safe = do("where", blocked, factors * 0.0 + 1.0, factors)
    total = segment_sum(do("log", safe), edges, count)
    hits = segment_sum(
        do("where", blocked, factors * 0.0 + 1.0, factors * 0.0),
        edges,
        count,
    )
    screen = do("where", hits > 0.0, total * 0.0, do("exp", total))
    if sym is not None:
        screen = screen[sym.canon_of]
    if not slopes:
        return screen, None
    parts = (first, second, d_first, d_second, gap, r1, r2, r12, sym)
    return screen, (parts, (a1, b1, a2, b2, blocked, safe))


def _screening(view, nbrs, species, params):
    """``S_ij`` alone (the value of :func:`_screening_terms`)."""
    return _screening_terms(view, nbrs, species, params, slopes=False)[0]


def _screening_gradient(g_screen, screen, terms, count):
    """``(E, 3)`` gradient on the edge vectors through ``S_ij``."""
    if terms[0] == "compact":
        e_a, e_b, d_a, d_b, r_a, r_b, r_ab, val_l, a_l, b_l, sym = terms[1]
        if int(e_a.shape[0]) == 0:
            return do("zeros", (count, 3), like=g_screen)
        if sym is not None:
            g_screen = _merge_canon_grad(g_screen, sym, count)
        weight = g_screen * screen
        q = weight[e_a] / val_l
        g_ra = -q * (a_l * r_b + b_l * r_ab) / (r_a * r_a)
        g_rb = q * a_l / r_a
        g_rab = q * b_l / r_a
        across = 2.0 * g_rab[:, None] * (d_b - d_a)
        g_a = 2.0 * g_ra[:, None] * d_a - across
        g_b = 2.0 * g_rb[:, None] * d_b + across
        return segment_sum(g_a, e_a, count) + segment_sum(g_b, e_b, count)
    (first, second, d_first, d_second, gap, r1, r2, r12, sym), slopes = terms
    if sym is not None:
        g_screen = _merge_canon_grad(g_screen, sym, count)
    weight = g_screen * screen
    a1, b1, a2, b2, blocked, safe = slopes
    half = int(first.shape[0])
    ratio = do("where", blocked, safe * 0.0, 1.0 / safe)
    q1 = weight[first] * ratio[:half]
    q2 = weight[second] * ratio[half:]
    g_r1 = -q1 * (a1 * r2 + b1 * r12) / (r1 * r1) + q2 * a2 / r2
    g_r2 = -q2 * (a2 * r1 + b2 * r12) / (r2 * r2) + q1 * a1 / r1
    g_r12 = q1 * b1 / r1 + q2 * b2 / r2
    across = 2.0 * g_r12[:, None] * gap
    g_first = 2.0 * g_r1[:, None] * d_first - across
    g_second = 2.0 * g_r2[:, None] * d_second + across
    return segment_sum(g_first, first, count) + segment_sum(
        g_second, second, count
    )
