"""Van der Waals, Coulomb and polarization energies.

Follows LAMMPS ``reaxff_nonbonded.cpp``.  The Coulomb constant
``C_ele = 332.06371`` kcal/mol A/e^2 and the eV to kcal/mol factor 23.02 of
the polarization energy are the values LAMMPS uses.

The taper radii ``swa``/``swb`` are plain floats for :class:`ReaxFF` (the
taper of :func:`~arrayff.core.switching.reaxff_taper`) and backend scalars
when they are trained; :func:`taper` then evaluates the same polynomial with
array-valued radii so the energy is differentiable by them.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.switching import reaxff_taper
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import Adjoint
from arrayff.models.reaxff.params import GP
from arrayff.neighbors.pairs import PairView

__all__ = [
    "C_ELE",
    "EV_TO_KCAL",
    "Shielded",
    "coulomb",
    "polarization",
    "shielded",
    "shielded_slope",
    "taper",
    "van_der_waals",
]

C_ELE = 332.06371
EV_TO_KCAL = 23.02


class Shielded(NamedTuple):
    """Per pair taper and shielded Coulomb kernel ``phi = Tap / D``.

    ``D = (r^3 + gamma_ij^-3)^(1/3)``; ``r`` is replaced by ``swb`` outside
    the taper, where ``Tap`` and ``phi`` are zero.
    """

    taper: Any
    dtaper: Any
    r: Any
    denominator: Any
    phi: Any


def _taper_polynomial(r: Any, swa: Any, swb: Any) -> tuple[Any, Any]:
    """``(Tap, dTap/dr)``; ``swa``/``swb`` may be backend scalars."""
    if isinstance(swa, float) and isinstance(swb, float):
        return reaxff_taper(r, swb, swa)
    a, b = swa, swb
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
    value = coefficients[7] * r + coefficients[6]
    derivative = 7 * coefficients[7] * r + 6 * coefficients[6]
    for power in (5, 4, 3, 2, 1):
        value = value * r + coefficients[power]
        derivative = derivative * r + power * coefficients[power]
    value = value * r + coefficients[0]
    return value, derivative


def _cbrt(x: Any) -> Any:
    """Fast cube root on NumPy, power fallback on other backends."""
    if type(x) is np.ndarray:
        return np.cbrt(x)
    return x ** (1.0 / 3.0)


def taper(view: PairView, swa: Any, swb: Any) -> tuple[Any, Any, Any]:
    """``(r, Tap, dTap/dr)`` with both zero outside ``(0, swb)``."""
    inside = do("logical_and", view.r < swb, view.r > 0.0)
    rows = active_indices(inside, keep_empty=True)
    if (
        rows is not None
        and type(view.r) is np.ndarray
        and isinstance(swa, float)
        and isinstance(swb, float)
    ):
        n = int(view.r.shape[0])
        r_out = np.full(n, swb, dtype=view.r.dtype)
        v_out = np.zeros(n, dtype=view.r.dtype)
        s_out = np.zeros(n, dtype=view.r.dtype)
        if int(rows.shape[0]) > 0:
            r_act = view.r[rows]
            val_act, slp_act = reaxff_taper(r_act, swb, swa)
            r_out[rows] = r_act
            v_out[rows] = val_act
            s_out[rows] = slp_act
        return r_out, v_out, s_out
    r = do("where", inside, view.r, swb)
    value, slope = _taper_polynomial(r, swa, swb)
    return (
        r,
        do("where", inside, value, 0.0),
        do("where", inside, slope, 0.0),
    )


def shielded(
    system: System,
    view: PairView,
    params: dict[str, Any],
    tapered: tuple[Any, Any, Any],
) -> Shielded:
    """The shielded kernel of every pair (Coulomb energy and charge solve).

    Same expressions as
    :class:`~arrayff.models.electrostatics.kernels.ReaxFFShieldedKernel`.
    """
    gamma = params["atom"]["gamma"]
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    r, value, slope = tapered
    screening_grid = (gamma[:, None] * gamma[None, :]) ** -1.5
    if type(r) is np.ndarray and type(value) is np.ndarray:
        n = int(r.shape[0])
        rows = np.flatnonzero(value > 0.0)
        denom = np.ones(n, dtype=r.dtype)
        phi = np.zeros(n, dtype=r.dtype)
        if rows.size > 0:
            ra = r[rows]
            da = np.cbrt(ra * ra * ra + screening_grid[si[rows], sj[rows]])
            denom[rows] = da
            phi[rows] = value[rows] / da
        return Shielded(
            taper=value, dtaper=slope, r=r, denominator=denom, phi=phi
        )
    screening = screening_grid[si, sj]
    denominator = _cbrt(r * r * r + screening)
    return Shielded(
        taper=value,
        dtaper=slope,
        r=r,
        denominator=denominator,
        phi=value / denominator,
    )


def shielded_slope(kernel: Shielded) -> Any:
    """``d phi / dr`` of every pair."""
    if type(kernel.taper) is np.ndarray:
        out = np.zeros_like(kernel.taper)
        rows = np.flatnonzero(kernel.taper > 0.0)
        if rows.size > 0:
            inv = 1.0 / kernel.denominator[rows]
            inv2 = inv * inv
            ra = kernel.r[rows]
            out[rows] = (
                kernel.dtaper[rows] * inv
                - kernel.taper[rows] * (ra * ra) * (inv2 * inv2)
            )
        return out
    inverse = 1.0 / kernel.denominator
    inv2 = inverse * inverse
    return kernel.dtaper * inverse - kernel.taper * kernel.r * kernel.r * (
        inv2 * inv2
    )


def _scatter_unique(length: int, rows: Any, values: Any) -> Any:
    """Place ``values`` at unique indices ``rows`` in a zero-filled vector."""
    if type(values) is np.ndarray:
        out = np.zeros(length, dtype=values.dtype)
        out[rows] = values
        return out
    if hasattr(values, "new_zeros"):
        return values.new_zeros(length).index_put((rows,), values)
    return segment_sum(values, rows, length)


def van_der_waals(
    system: System,
    view: PairView,
    params: dict[str, Any],
    *,
    swa: Any,
    swb: Any,
    vdw_type: int,
    adjoint: Adjoint | None = None,
    tapered: tuple[Any, Any, Any] | None = None,
) -> Any:
    """Morse-type van der Waals (optionally shielded) plus inner wall.

    ``tapered`` is :func:`taper` of ``view`` when the caller shares it.
    """
    pair, gp = params["pair"], params["gp"]
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    if tapered is None:
        tapered = taper(view, swa, swb)
    r, value, dvalue = tapered
    full_len = int(r.shape[0])
    rows = active_indices(value > 0.0)
    if rows is not None:
        if len(rows) == 0:
            return do("sum", r * 0.0)
        r = r[rows]
        value = value[rows]
        dvalue = dvalue[rows]
        si = si[rows]
        sj = sj[rows]
    alpha = pair["alpha"][si, sj]
    r_vdw = pair["r_vdW"][si, sj]
    if vdw_type in (1, 3):
        p_vdw1 = gp[GP.p_vdw1]
        gamma_w_grid = pair["gamma_w"]
        safe_gamma_grid = do("where", gamma_w_grid > 0.0, gamma_w_grid, 1.0)
        inv_gamma_p = ((1.0 / safe_gamma_grid) ** p_vdw1)[si, sj]
        fn13 = (r**p_vdw1 + inv_gamma_p) ** (1.0 / p_vdw1)
        dfn13 = (
            (r / fn13) ** (p_vdw1 - 1.0) if adjoint is not None else 1.0
        )
    else:
        fn13 = r
        dfn13 = 1.0
    exp2 = do("exp", 0.5 * alpha * (1.0 - fn13 / r_vdw))
    exp1 = exp2 * exp2
    depth = pair["D"][si, sj]
    energy = depth * (exp1 - 2.0 * exp2)
    want = adjoint is not None
    slope = (
        -depth * alpha / r_vdw * (exp1 - exp2) * dfn13 if want else None
    )
    if vdw_type in (2, 3):
        rcore = pair["rcore"][si, sj]
        safe_rcore = do("where", rcore > 0.0, rcore, 1.0)
        acore = pair["acore"][si, sj]
        core = pair["ecore"][si, sj] * do(
            "exp", acore * (1.0 - r / safe_rcore)
        )
        energy = energy + core
        if want:
            assert slope is not None
            slope = slope - acore / safe_rcore * core
    if want:
        assert adjoint is not None and slope is not None
        grad_r = 0.5 * (dvalue * energy + value * slope)
        if rows is not None:
            grad_r = _scatter_unique(full_len, rows, grad_r)
        adjoint.add("edge_r", grad_r)
    return 0.5 * do("sum", value * energy)


def coulomb(
    system: System,
    view: PairView,
    charges: Any,
    kernel: Shielded,
    *,
    adjoint: Adjoint | None = None,
) -> Any:
    """Shielded, tapered Coulomb energy of the equilibrated charges.

    The derivative added to ``adjoint`` is taken at fixed charges
    (Hellmann-Feynman); the charge response is added by the model.
    """
    qq = view.gather_i(charges) * view.gather_j(charges)
    if adjoint is not None:
        adjoint.add("edge_r", 0.5 * C_ELE * qq * shielded_slope(kernel))
    return 0.5 * C_ELE * do("sum", qq * kernel.phi)


def polarization(system: System, params: dict[str, Any], charges: Any) -> Any:
    """``23.02 (chi q + eta q^2)`` (``eta`` from the force field file)."""
    atom = params["atom"]
    species = system.species
    return EV_TO_KCAL * do(
        "sum",
        atom["chi"][species] * charges
        + atom["eta"][species] * charges * charges,
    )
