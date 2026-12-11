"""Differentiable table lookup.

EAM evaluates three tabulated functions (embedding, density, pair) on a
uniform radial grid.  Two interpolants are provided:

* :func:`interp_rows` / :func:`interp_rows_with_slope`: piecewise linear.
  Cheap, but the slope jumps at every grid point.
* :func:`spline_coefficients` + :func:`spline_rows`: not-a-knot cubic
  spline (the interpolant used by ``ase.calculators.eam``), with a slope that
  is continuous across grid points.

Both work on every backend through plain advanced indexing: ``floor`` and
``astype`` contribute zero derivative, so automatic differentiation sees the
local polynomial and reproduces the analytic slope.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from arrayff.core.backend import infer_backend
from arrayff.core.dispatch import device_of, do, dtype_of, to_backend

__all__ = [
    "interp_rows",
    "interp_rows_with_slope",
    "spline_coefficients",
    "spline_rows",
]


def _prepare(table: Any, like: Any, backend: str) -> Any:
    if backend == "numpy":
        return table
    return to_backend(
        table, backend, dtype=dtype_of(like), device=device_of(like)
    )


def _segment(x: Any, n_segments: int, x0: float, dx: float):
    """Return the segment index ``k`` and the local offset ``u - k``."""
    u = (x - x0) / dx
    k = do("clip", do("astype", do("floor", u), "int32"), 0, n_segments - 1)
    return k, u - k


def interp_rows(
    table: np.ndarray,
    rows: Any,
    x: Any,
    x0: float,
    dx: float,
) -> Any:
    """Linearly interpolate ``table[rows]`` at ``x``.

    ``table`` has shape ``(R, T)`` on a uniform grid ``r = x0 + i * dx``.
    ``rows`` selects one row per element of ``x`` (same shape as ``x``).
    """
    if table.ndim != 2 or table.shape[1] < 2:
        raise ValueError("interp_rows expects a (R, T>=2) table")
    table = _prepare(table, x, infer_backend(x))
    k, f = _segment(x, table.shape[1] - 1, x0, dx)
    low = table[rows, k]
    high = table[rows, k + 1]
    return low * (1.0 - f) + high * f


def interp_rows_with_slope(
    table: np.ndarray,
    rows: Any,
    x: Any,
    x0: float,
    dx: float,
) -> tuple[Any, Any]:
    """Return ``(value, d value / d x)`` for the linear interpolant."""
    if table.ndim != 2 or table.shape[1] < 2:
        raise ValueError("interp_rows_with_slope expects a (R, T>=2) table")
    table = _prepare(table, x, infer_backend(x))
    k, f = _segment(x, table.shape[1] - 1, x0, dx)
    low = table[rows, k]
    high = table[rows, k + 1]
    return low * (1.0 - f) + high * f, (high - low) / dx


def spline_coefficients(table: np.ndarray, dx: float) -> np.ndarray:
    """Cubic spline coefficients of every row of a uniformly sampled table.

    Returns ``(R, T - 1, 4)`` coefficients ``c`` such that on segment ``k``
    the value is ``c0 s^3 + c1 s^2 + c2 s + c3`` with ``s = x - x_k``.
    """
    table = np.asarray(table, dtype=float)
    if table.ndim != 2 or table.shape[1] < 4:
        raise ValueError("spline_coefficients expects a (R, T>=4) table")
    grid = np.arange(table.shape[1]) * float(dx)
    spline = CubicSpline(grid, table, axis=1)
    # scipy stores (4, T - 1, R); reorder to (R, T - 1, 4).
    return np.ascontiguousarray(np.transpose(spline.c, (2, 1, 0)))


def spline_segment(
    n_segments: int, x: Any, x0: float, dx: float
) -> tuple[Any, Any]:
    """Return ``(segment_index, local_offset)`` for uniform-grid splines."""
    k, f = _segment(x, n_segments, x0, dx)
    return k, f * dx


def spline_rows_at(
    coefficients: Any,
    rows: Any,
    k: Any,
    s: Any,
    *,
    with_slope: bool = False,
    slope_only: bool = False,
) -> Any:
    """Evaluate cubic splines using precomputed ``(k, s)``."""
    if type(coefficients) is not type(s):
        coefficients = _prepare(coefficients, s, infer_backend(s))
    flat = do("reshape", coefficients, (-1,))
    base = (rows * coefficients.shape[1] + k) * 4
    c0 = flat[base]
    c1 = flat[base + 1]
    c2 = flat[base + 2]
    if slope_only:
        return (3.0 * c0 * s + 2.0 * c1) * s + c2
    c3 = flat[base + 3]
    value = ((c0 * s + c1) * s + c2) * s + c3
    if not with_slope:
        return value
    return value, (3.0 * c0 * s + 2.0 * c1) * s + c2


def spline_rows(
    coefficients: Any,
    rows: Any,
    x: Any,
    x0: float,
    dx: float,
    *,
    with_slope: bool = False,
) -> Any:
    """Evaluate the cubic spline of ``coefficients[rows]`` at ``x``.

    ``coefficients`` comes from :func:`spline_coefficients`.  Outside the
    grid the first/last polynomial piece is extrapolated, like ASE.  Returns
    the value, or ``(value, d value / d x)`` when ``with_slope`` is set.
    """
    if type(coefficients) is not type(x):
        coefficients = _prepare(coefficients, x, infer_backend(x))
    k, s = spline_segment(coefficients.shape[1], x, x0, dx)
    return spline_rows_at(coefficients, rows, k, s, with_slope=with_slope)
