"""Smooth cutoff functions shared by the models.

Each function returns ``(value, d value / d r)`` and is written with
:func:`arrayff.core.dispatch.do`, so it runs (and differentiates) on every
backend.
"""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do

__all__ = ["quintic_switch", "reaxff_taper"]


def quintic_switch(r: Any, inner: Any, outer: Any) -> tuple[Any, Any]:
    """C2 switch from 1 (``r <= inner``) to 0 (``r >= outer``).

    ``S(x) = 1 - x^3 (10 - 15 x + 6 x^2)`` with ``x = (r - inner) /
    (outer - inner)`` clamped to ``[0, 1]``.
    """
    width = outer - inner
    x = (r - inner) / width
    x = do("where", r <= inner, 0.0, x)
    x = do("where", r >= outer, 1.0, x)
    value = 1.0 - x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
    derivative = -30.0 * x * x * (1.0 - x) * (1.0 - x) / width
    return value, derivative


def reaxff_taper(
    r: Any, cutoff: float, inner: float = 0.0
) -> tuple[Any, Any]:
    """Seventh order ReaxFF taper ``Tap(r)`` between ``inner`` and ``cutoff``.

    With ``inner = 0``: ``Tap = 20 x^7 - 70 x^6 + 84 x^5 - 35 x^4 + 1``,
    ``x = r / cutoff``.  Value, first, second and third derivatives are 1, 0,
    0, 0 at ``inner`` and vanish at ``cutoff``; beyond the cutoff it is 0.
    As in LAMMPS the polynomial is not clamped below ``inner``.
    """
    if inner == 0.0:
        x = r / cutoff
        x = do("where", r >= cutoff, 1.0, x)
        x3 = x * x * x
        value = 1.0 + x3 * x * (-35.0 + x * (84.0 + x * (-70.0 + 20.0 * x)))
        derivative = (
            x3 * (-140.0 + x * (420.0 + x * (-420.0 + 140.0 * x))) / cutoff
        )
        return value, derivative
    a, b = float(inner), float(cutoff)
    d7 = (b - a) ** 7
    coefficients = [
        (-35 * a**3 * b**4 + 21 * a**2 * b**5 - 7 * a * b**6 + b**7) / d7,
        140 * a**3 * b**3 / d7,
        -210 * (a**3 * b**2 + a**2 * b**3) / d7,
        140 * (a**3 * b + 3 * a**2 * b**2 + a * b**3) / d7,
        -35 * (a**3 + 9 * a**2 * b + 9 * a * b**2 + b**3) / d7,
        84 * (a**2 + 3 * a * b + b**2) / d7,
        -70 * (a + b) / d7,
        20 / d7,
    ]
    x = do("where", r >= b, b, r)
    value = coefficients[7] * x + coefficients[6]
    derivative = 7 * coefficients[7] * x + 6 * coefficients[6]
    for power in (5, 4, 3, 2, 1):
        value = value * x + coefficients[power]
        derivative = derivative * x + power * coefficients[power]
    value = value * x + coefficients[0]
    return value, derivative
