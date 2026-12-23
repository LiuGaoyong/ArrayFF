"""Cubic B-splines on uniform, clamped knot vectors.

A knot vector ``t`` has ``n + 7`` entries for ``n`` intervals: four copies
of ``start``, ``n - 1`` equally spaced interior knots and four copies of
``stop`` (the UF3 convention).  It carries ``n + 3`` basis functions, of
which four are non-zero on each interval.

Several knot vectors (one per pair or triplet type) are stacked into a
:class:`SplineTable`; every evaluation point selects its row.  The interval
is located with ``floor`` (no ``searchsorted``), and the four non-zero basis
functions follow from de Boor's recursion on the actual knots, so the
kernels run on every backend, also without autoray.
"""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Sequence
from typing import Any

import numpy as np

from arrayff.core.dispatch import do

__all__ = [
    "SplineTable",
    "bspline_basis",
    "clamped_knots",
    "is_uniform",
    "spline_table",
]


def clamped_knots(start: float, stop: float, n_intervals: int) -> np.ndarray:
    """Uniform clamped cubic knot vector with ``n_intervals`` intervals."""
    if n_intervals < 1:
        raise ValueError("n_intervals must be positive")
    if not stop > start:
        raise ValueError("stop must be larger than start")
    interior = np.linspace(start, stop, n_intervals + 1)
    return np.concatenate(([start] * 3, interior, [stop] * 3))


def is_uniform(knots: np.ndarray, rtol: float = 1e-6) -> bool:
    """Whether ``knots`` is a clamped cubic knot vector, uniform inside."""
    knots = np.asarray(knots, dtype=float)
    if knots.ndim != 1 or len(knots) < 8:
        return False
    start, stop = knots[3], knots[-4]
    if not (stop > start):
        return False
    if not (np.all(knots[:4] == start) and np.all(knots[-4:] == stop)):
        return False
    interior = knots[3:-3]
    steps = np.diff(interior)
    spacing = (stop - start) / len(steps)
    return bool(np.allclose(steps, spacing, rtol=rtol, atol=0.0))


#: Monomial coefficients ``M[case, power, basis]`` of the four non-zero cubic
#: B-splines on a uniform clamped knot vector with ``n_intervals >= 4``.
#: ``case`` is 0 (interval 0), 1 (interval 1), 2 (interior), 3 (n-2), 4 (n-1).
_CLAMPED_CUBIC_POLY = np.ascontiguousarray(
    np.array(
        [
            [
                [12.0, -36.0, 36.0, -12.0],
                [0.0, 36.0, -54.0, 21.0],
                [0.0, 0.0, 18.0, -11.0],
                [0.0, 0.0, 0.0, 2.0],
            ],
            [
                [3.0, -9.0, 9.0, -3.0],
                [7.0, 3.0, -15.0, 7.0],
                [2.0, 6.0, 6.0, -6.0],
                [0.0, 0.0, 0.0, 2.0],
            ],
            [
                [2.0, -6.0, 6.0, -2.0],
                [8.0, 0.0, -12.0, 6.0],
                [2.0, 6.0, 6.0, -6.0],
                [0.0, 0.0, 0.0, 2.0],
            ],
            [
                [2.0, -6.0, 6.0, -2.0],
                [8.0, 0.0, -12.0, 6.0],
                [2.0, 6.0, 6.0, -7.0],
                [0.0, 0.0, 0.0, 3.0],
            ],
            [
                [2.0, -6.0, 6.0, -2.0],
                [7.0, -3.0, -15.0, 11.0],
                [3.0, 9.0, 9.0, -21.0],
                [0.0, 0.0, 0.0, 12.0],
            ],
        ],
        dtype=float,
    ).transpose(0, 2, 1)
    / 12.0
)


@dc.dataclass(frozen=True)
class SplineTable:
    """Stacked knot vectors of several splines.

    Attributes
    ----------
    knots:
        ``(R, K)`` knot vectors, padded with their last knot.
    start, spacing, stop:
        ``(R,)`` first knot, interior spacing and last knot.
    n_intervals:
        ``(R,)`` int number of intervals.
    poly:
        ``(5, 4, 4)`` analytic cubic polynomial coefficients when every row
        has ``n_intervals >= 4``, otherwise empty ``(0, 4, 4)``.
    """

    knots: Any
    start: Any
    spacing: Any
    stop: Any
    n_intervals: Any
    poly: Any = dc.field(default_factory=lambda: np.empty((0, 4, 4)))

    @property
    def n_basis(self) -> np.ndarray:
        """``(R,)`` number of basis functions (numpy)."""
        return np.asarray(self.n_intervals) + 3


def spline_table(knot_vectors: Sequence[np.ndarray]) -> SplineTable:
    """Stack uniform clamped knot vectors (numpy :class:`SplineTable`)."""
    if not knot_vectors:
        raise ValueError("need at least one knot vector")
    width = max(len(k) for k in knot_vectors)
    rows, start, spacing, stop, count = [], [], [], [], []
    for knots in knot_vectors:
        knots = np.asarray(knots, dtype=float)
        if not is_uniform(knots):
            raise ValueError(
                "only clamped cubic knot vectors with uniform interior "
                f"spacing are supported, got {knots.tolist()}"
            )
        n = len(knots) - 7
        rows.append(np.pad(knots, (0, width - len(knots)), mode="edge"))
        start.append(knots[3])
        stop.append(knots[-4])
        spacing.append((knots[-4] - knots[3]) / n)
        count.append(n)
    poly = (
        _CLAMPED_CUBIC_POLY.copy()
        if min(count) >= 4
        else np.empty((0, 4, 4), dtype=float)
    )
    return SplineTable(
        knots=np.stack(rows),
        start=np.asarray(start),
        spacing=np.asarray(spacing),
        stop=np.asarray(stop),
        n_intervals=np.asarray(count, dtype=np.int64),
        poly=poly,
    )


def _is_numpy_bspline(x: Any, table: SplineTable) -> bool:
    return (
        type(x) is np.ndarray
        and type(table.poly) is np.ndarray
        and table.poly.shape[0] == 5
    )


def _bspline_basis_numpy(
    x: np.ndarray,
    table: SplineTable,
    rows: np.ndarray,
    with_derivative: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Zero-gather interior cubic B-spline fast path for eager NumPy."""
    single = table.start.shape[0] == 1
    if single:
        start: Any = float(table.start[0])
        spacing: Any = float(table.spacing[0])
        last: Any = int(table.n_intervals[0]) - 1
        stop: Any = float(table.stop[0])
    else:
        start = table.start[rows]
        spacing = table.spacing[rows]
        last = table.n_intervals[rows] - 1
        stop = table.stop[rows]

    inside = x < stop
    u = np.where(inside, (x - start) / spacing, 0.0)
    interval = np.clip(np.floor(u).astype(np.int64), 0, last)
    t = u - interval
    s = 1.0 - t
    t2 = t * t
    s2 = s * s

    values = np.empty(x.shape + (4,), dtype=x.dtype)
    values[..., 0] = (1.0 / 6.0) * s2 * s
    values[..., 1] = (2.0 / 3.0) - t2 + 0.5 * t2 * t
    values[..., 2] = (2.0 / 3.0) - s2 + 0.5 * s2 * s
    values[..., 3] = (1.0 / 6.0) * t2 * t

    derivatives: np.ndarray | None = None
    if with_derivative:
        inv_sp = 1.0 / spacing
        derivatives = np.empty(x.shape + (4,), dtype=x.dtype)
        derivatives[..., 0] = (-0.5 * s2) * inv_sp
        derivatives[..., 1] = (t * (1.5 * t - 2.0)) * inv_sp
        derivatives[..., 2] = (s * (2.0 - 1.5 * s)) * inv_sp
        derivatives[..., 3] = (0.5 * t2) * inv_sp

    # Overwrite only the boundary intervals (interval < 2 or > last - 2).
    bnd_mask = (interval < 2) | (interval > last - 2)
    if np.any(bnd_mask):
        bi = interval[bnd_mask]
        bl = last if single else last[bnd_mask]
        left_c = np.minimum(bi, 2)
        rem = bl - bi
        right_c = np.where(rem < 2, 2 - rem, 0)
        m = table.poly[left_c + right_c]
        tb = t[bnd_mask, None]
        c0, c1, c2, c3 = m[:, 0, :], m[:, 1, :], m[:, 2, :], m[:, 3, :]
        values[bnd_mask] = c0 + tb * (c1 + tb * (c2 + tb * c3))
        if derivatives is not None:
            sp_b = spacing if single else spacing[bnd_mask, None]
            derivatives[bnd_mask] = (
                c1 + tb * (2.0 * c2 + (3.0 * tb) * c3)
            ) / sp_b

    if not np.all(inside):
        out_mask = ~inside
        values[out_mask] = 0.0
        if derivatives is not None:
            derivatives[out_mask] = 0.0

    return interval, values, derivatives


def bspline_basis(
    x: Any,
    table: SplineTable,
    rows: Any,
    *,
    with_derivative: bool = False,
) -> tuple[Any, Any, Any]:
    """Non-zero cubic basis functions of spline ``rows`` at ``x``.

    Returns ``(first, values, derivatives)``: ``first`` is the index of the
    first of the four non-zero basis functions, ``values`` and
    ``derivatives`` have shape ``x.shape + (4,)`` (``derivatives`` is
    ``None`` unless requested).  Points at or beyond the last knot get zero
    basis functions; points before the first knot extrapolate the first
    polynomial piece.
    """
    if _is_numpy_bspline(x, table):
        return _bspline_basis_numpy(x, table, rows, with_derivative)
    start = table.start[rows]
    spacing = table.spacing[rows]
    last = table.n_intervals[rows] - 1
    stop = table.stop[rows]
    inside = x < stop
    # Evaluate outside points at the start so no knot gather goes out of
    # bounds; their basis is zeroed below.
    x_safe = do("where", inside, x, start)
    u = (x_safe - start) / spacing
    interval = do("astype", do("floor", u), "int64")
    interval = do("where", interval < 0, 0 * interval, interval)
    interval = do("where", interval > last, last, interval)

    if table.poly.shape[0] == 5:
        t = u - interval
        zero_i = 0 * interval
        left_c = do("where", interval < 2, interval, zero_i + 2)
        rem = last - interval
        right_c = do("where", rem < 2, 2 - rem, zero_i)
        m = table.poly[left_c + right_c]
        c0 = m[..., 0, :]
        c1 = m[..., 1, :]
        c2 = m[..., 2, :]
        c3 = m[..., 3, :]
        t_col = t[..., None]
        raw_val = c0 + t_col * (c1 + t_col * (c2 + t_col * c3))
        mask_col = inside[..., None]
        values = do("where", mask_col, raw_val, 0.0)
        derivatives = None
        if with_derivative:
            raw_der = (
                c1 + t_col * (2.0 * c2 + (3.0 * t_col) * c3)
            ) / spacing[..., None]
            derivatives = do("where", mask_col, raw_der, 0.0)
        return interval, values, derivatives

    k = interval + 3

    def knot(offset: int) -> Any:
        return table.knots[rows, k + offset]

    left = [None, x_safe - knot(0), x_safe - knot(-1), x_safe - knot(-2)]
    right = [None, knot(1) - x_safe, knot(2) - x_safe, knot(3) - x_safe]
    basis = [x_safe * 0.0 + 1.0]
    quadratic = None
    for degree in (1, 2, 3):
        saved = x_safe * 0.0
        new = []
        for r in range(degree):
            temp = basis[r] / (right[r + 1] + left[degree - r])
            new.append(saved + right[r + 1] * temp)
            saved = left[degree - r] * temp
        new.append(saved)
        if degree == 2:
            quadratic = new
        basis = new

    zero = x_safe * 0.0
    values = do("stack", [do("where", inside, b, zero) for b in basis], axis=-1)
    derivatives = None
    if with_derivative:
        assert quadratic is not None
        a = quadratic[0] / (knot(1) - knot(-2))
        b = quadratic[1] / (knot(2) - knot(-1))
        c = quadratic[2] / (knot(3) - knot(0))
        slopes = [-3.0 * a, 3.0 * (a - b), 3.0 * (b - c), 3.0 * c]
        derivatives = do(
            "stack", [do("where", inside, s, zero) for s in slopes], axis=-1
        )
    return interval, values, derivatives
