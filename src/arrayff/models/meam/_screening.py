"""MEAM radial cutoff, elliptical screening, and build-time triplet pruning."""

from __future__ import annotations

import dataclasses as dc
import math
from typing import Any

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.neighbors._manybody import TripletList

_CMIN = 2.0
_CMAX = 2.8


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
) -> TripletList:
    """Drop the triplets whose ``s_ijk`` cannot matter (numpy, build time)."""
    if len(triplets) == 0:
        return triplets
    first = np.asarray(triplets.edge_first)
    second = np.asarray(triplets.edge_second)
    slack = 1e-4
    length = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    near = length - margin < rc * (1.0 + slack)
    if math.isinf(bound):
        index = np.flatnonzero(near[first] | near[second])
        if len(index) == len(first):
            return triplets
        return _take_triplets(triplets, index)
    reach = margin + math.sqrt(bound * (1.0 + slack)) * (length + margin)
    reach2 = reach * reach
    one = near[first] & (length[second] <= reach[first])
    two = near[second] & (length[first] <= reach[second])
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
    view, nbrs, species, params, slopes=True
) -> tuple[Any, Any]:
    """``S_ij`` of every edge plus triplet derivative cache."""
    triplets = nbrs.triplets
    count = int(view.r.shape[0])
    if triplets is None or int(triplets.center.shape[0]) == 0:
        return view.r * 0.0 + 1.0, None
    first = triplets.edge_first
    second = triplets.edge_second
    r2_edges = view.r * view.r
    r1 = r2_edges[first]
    r2 = r2_edges[second]
    cmin, cmax = params["cmin"], params["cmax"]
    ebound = params.get("ebound")
    single_elem = int(cmin.shape[0]) == 1

    r12_np = _numpy_triplet_r12(view.vectors, first, second)
    if r12_np is not None:
        r12: Any = r12_np
        d_first = d_second = gap = None
    else:
        d_first = view.vectors[first]
        d_second = view.vectors[second]
        gap = d_second - d_first
        r12 = do("sum", gap * gap, axis=-1)

    if ebound is not None:
        if single_elem:
            centre = s_first = s_second = None
            b1_tab = ebound[0, 0, 0]
            b2_tab = b1_tab
        else:
            centre = species[triplets.center]
            s_first = species[triplets.first]
            s_second = species[triplets.second]
            b1_tab = ebound[centre, s_first, s_second]
            b2_tab = ebound[centre, s_second, s_first]
        comp1 = _switch_terms_compact(
            r2 / r1,
            r12 / r1,
            cmin,
            cmax,
            b1_tab,
            centre,
            s_first,
            s_second,
            slopes,
        )
    else:
        comp1 = None

    if comp1 is not None:
        comp2 = _switch_terms_compact(
            r1 / r2,
            r12 / r2,
            cmin,
            cmax,
            b2_tab,
            centre,
            s_second,
            s_first,
            slopes,
        )
        assert comp2 is not None
        idx1, val1, dik1, djk1 = comp1
        idx2, val2, dik2, djk2 = comp2
        a1_act = active_indices(val1 < 1.0, keep_empty=True)
        a2_act = active_indices(val2 < 1.0, keep_empty=True)
        assert a1_act is not None and a2_act is not None
        factors = do("concatenate", [val1[a1_act], val2[a2_act]], axis=0)
        edges = do(
            "concatenate",
            [first[idx1[a1_act]], second[idx2[a2_act]]],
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
        if not slopes:
            return screen, None
        l1 = active_indices((val1 > 0.0) & (val1 < 1.0), keep_empty=True)
        l2 = active_indices((val2 > 0.0) & (val2 < 1.0), keep_empty=True)
        assert l1 is not None and l2 is not None
        i1 = idx1[l1]
        i2 = idx2[l2]
        e_a = do("concatenate", [first[i1], second[i2]], axis=0)
        e_b = do("concatenate", [second[i1], first[i2]], axis=0)
        d_a = view.vectors[e_a]
        d_b = view.vectors[e_b]
        r_a = r2_edges[e_a]
        r_b = r2_edges[e_b]
        r_ab = do("concatenate", [r12[i1], r12[i2]], axis=0)
        val_l = do("concatenate", [val1[l1], val2[l2]], axis=0)
        a_l = do("concatenate", [dik1[l1], dik2[l2]], axis=0)
        b_l = do("concatenate", [djk1[l1], djk2[l2]], axis=0)
        return screen, (
            "compact",
            (e_a, e_b, d_a, d_b, r_a, r_b, r_ab, val_l, a_l, b_l),
        )

    if d_first is None or d_second is None or gap is None:
        d_first = view.vectors[first]
        d_second = view.vectors[second]
        gap = d_second - d_first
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
    if not slopes:
        return screen, None
    parts = (first, second, d_first, d_second, gap, r1, r2, r12)
    return screen, (parts, (a1, b1, a2, b2, blocked, safe))


def _screening(view, nbrs, species, params):
    """``S_ij`` alone (the value of :func:`_screening_terms`)."""
    return _screening_terms(view, nbrs, species, params, slopes=False)[0]


def _screening_gradient(g_screen, screen, terms, count):
    """``(E, 3)`` gradient on the edge vectors through ``S_ij``."""
    weight = g_screen * screen
    if terms[0] == "compact":
        e_a, e_b, d_a, d_b, r_a, r_b, r_ab, val_l, a_l, b_l = terms[1]
        q = weight[e_a] / val_l
        g_ra = -q * (a_l * r_b + b_l * r_ab) / (r_a * r_a)
        g_rb = q * a_l / r_a
        g_rab = q * b_l / r_a
        across = 2.0 * g_rab[:, None] * (d_b - d_a)
        g_a = 2.0 * g_ra[:, None] * d_a - across
        g_b = 2.0 * g_rb[:, None] * d_b + across
        return segment_sum(g_a, e_a, count) + segment_sum(g_b, e_b, count)
    (first, second, d_first, d_second, gap, r1, r2, r12), slopes = terms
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
