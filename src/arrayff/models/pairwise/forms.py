"""Pairwise functional forms.

A :class:`PairForm` only knows how to turn a distance (and already mixed
per-element parameters) into an energy. Cutoffs, shifts, smoothing, table
handling and forces are handled once by
:class:`arrayff.models.pairwise.base.PairwisePotential`.
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from typing import Any, ClassVar

from arrayff.core.dispatch import do

__all__ = [
    "MIXERS",
    "Buckingham",
    "GeneralizedLJ",
    "Morse",
    "PairForm",
    "PowerRepulsionForm",
    "ZBL",
]


def _arithmetic(a: Any, b: Any) -> Any:
    return 0.5 * (a + b)


def _geometric(a: Any, b: Any) -> Any:
    return do("sqrt", a * b)


#: Mixing rules usable for any parameter name.
MIXERS: dict[str, Callable[[Any, Any], Any]] = {
    "arithmetic": _arithmetic,
    "geometric": _geometric,
    "none": lambda a, b: a,
}


class PairForm(abc.ABC):
    """Functional form of a pair interaction."""

    name: str = "pair"
    param_names: tuple[str, ...] = ()
    default_mixing: ClassVar[dict[str, str]] = {}
    diverges_at_zero: ClassVar[bool] = False

    def mix(
        self,
        first: dict[str, Any],
        second: dict[str, Any],
        rules: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Combine per-species parameters into per-pair parameters."""
        rules = rules or {}
        mixed: dict[str, Any] = {}
        for name in first:
            rule = rules.get(name, self.default_mixing.get(name, "arithmetic"))
            try:
                mixer = MIXERS[rule]
            except KeyError:
                raise KeyError(
                    f"Unknown mixing rule {rule!r} for parameter {name!r}"
                ) from None
            mixed[name] = mixer(first[name], second[name])
        return mixed

    @abc.abstractmethod
    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        """Return the uncut pair energy for distances ``r``."""

    @abc.abstractmethod
    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        """Return the analytic derivative ``d energy / d r``."""

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        """Return ``(energy, d energy / d r)`` together."""
        return self.energy(r, params), self.d_energy_dr(r, params)

    def cutoff_energy(self, rc: Any, params: dict[str, Any]) -> Any:
        """Energy at the cutoff, used for the shifted convention."""
        return self.energy(rc, params)


class GeneralizedLJ(PairForm):
    r"""Generalized Lennard-Jones ``(m, n)`` form.

    .. math::

        V(r) = \varepsilon \left[
            \frac{n}{m-n}\left(\frac{r_0}{r}\right)^m
            - \frac{m}{m-n}\left(\frac{r_0}{r}\right)^n
        \right]

    with the minimum at ``r0`` and well depth ``depth``. ``(m, n) = (12, 6)``
    is the usual Lennard-Jones potential and ``(9, 3)`` the surface potential.
    """

    param_names = ("r0", "depth")
    diverges_at_zero: ClassVar[bool] = True
    default_mixing: ClassVar[dict[str, str]] = {
        "r0": "arithmetic",
        "depth": "geometric",
    }

    def __init__(self, m: float = 12, n: float = 6) -> None:
        m_f = float(m)
        n_f = float(n)
        if not 0.0 < n_f < m_f:
            raise ValueError("GeneralizedLJ requires 0 < n < m")
        self.m: int | float = int(m_f) if m_f.is_integer() else m_f
        self.n: int | float = int(n_f) if n_f.is_integer() else n_f
        self.name = f"lj{self.m}-{self.n}"

    def _powers(self, x: Any) -> tuple[Any, Any]:
        if self.m == 12 and self.n == 6:
            x2 = x * x
            x6 = x2 * x2 * x2
            return x6 * x6, x6
        if self.m == 9 and self.n == 3:
            x3 = x * x * x
            return x3 * x3 * x3, x3
        return x**self.m, x**self.n

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        xm, xn = self._powers(params["r0"] / r)
        prefactor = params["depth"]
        return prefactor * (
            (self.n / (self.m - self.n)) * xm
            - (self.m / (self.m - self.n)) * xn
        )

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        xm, xn = self._powers(params["r0"] / r)
        factor = self.m * self.n / (self.m - self.n)
        return -params["depth"] * factor * (xm - xn) / r

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        xm, xn = self._powers(params["r0"] / r)
        depth = params["depth"]
        inv_diff = 1.0 / (self.m - self.n)
        val = depth * ((self.n * inv_diff) * xm - (self.m * inv_diff) * xn)
        deriv = -depth * (self.m * self.n * inv_diff) * (xm - xn) / r
        return val, deriv


class Morse(PairForm):
    """Morse potential ``depth * (e^{-2a(r-r0)} - 2 e^{-a(r-r0)})``."""

    name = "morse"
    param_names = ("r0", "depth", "a")
    default_mixing: ClassVar[dict[str, str]] = {
        "r0": "arithmetic",
        "depth": "geometric",
        "a": "arithmetic",
    }

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        exponent = do("exp", -params["a"] * (r - params["r0"]))
        return params["depth"] * (exponent * exponent - 2.0 * exponent)

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        exponent = do("exp", -params["a"] * (r - params["r0"]))
        return (
            2.0
            * params["a"]
            * params["depth"]
            * (exponent - exponent * exponent)
        )

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        exponent = do("exp", -params["a"] * (r - params["r0"]))
        exp2 = exponent * exponent
        depth = params["depth"]
        val = depth * (exp2 - 2.0 * exponent)
        deriv = 2.0 * params["a"] * depth * (exponent - exp2)
        return val, deriv


class Buckingham(PairForm):
    r"""Buckingham potential ``A * exp(-r / rho) - C / r^6``."""

    name = "buck"
    param_names = ("A", "rho", "C")
    diverges_at_zero: ClassVar[bool] = True
    default_mixing: ClassVar[dict[str, str]] = {
        "A": "geometric",
        "rho": "arithmetic",
        "C": "geometric",
    }

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        rep = params["A"] * do("exp", -r / params["rho"])
        r2 = r * r
        inv_r6 = 1.0 / (r2 * r2 * r2)
        return rep - params["C"] * inv_r6

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        rep = params["A"] * do("exp", -r / params["rho"])
        r2 = r * r
        inv_r7 = 1.0 / (r2 * r2 * r2 * r)
        return -rep / params["rho"] + 6.0 * params["C"] * inv_r7

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        rep = params["A"] * do("exp", -r / params["rho"])
        r2 = r * r
        inv_r6 = 1.0 / (r2 * r2 * r2)
        c_inv_r6 = params["C"] * inv_r6
        val = rep - c_inv_r6
        deriv = -rep / params["rho"] + 6.0 * c_inv_r6 / r
        return val, deriv


#: LAMMPS ``metal`` units Coulomb constant (eV * Angstrom / e^2).
ZBL_KE = 14.399645
#: ZBL universal screening length prefactor (Angstrom).
ZBL_A0 = 0.46850
#: ZBL universal screening exponent on atomic number.
ZBL_EXP = 0.23
_ZBL_C = (0.18175, 0.50986, 0.28022, 0.02817)
_ZBL_D = (3.19980, 0.94229, 0.40290, 0.20162)


class ZBL(PairForm):
    r"""Ziegler-Biersack-Littmark universal screened nuclear repulsion.

    Matches LAMMPS ``pair_style zbl inner outer``: an additive polynomial
    switch over ``[inner, outer]`` drives the energy, first derivative and
    second derivative smoothly to zero at ``outer``.
    """

    name = "zbl"
    param_names = ("pref", "inv_a")
    diverges_at_zero: ClassVar[bool] = True
    default_mixing: ClassVar[dict[str, str]] = {}

    def __init__(self, inner: float, outer: float) -> None:
        if not 0.0 < inner < outer:
            raise ValueError(
                f"ZBL requires 0 < inner < outer, got {inner}, {outer}"
            )
        self.inner = float(inner)
        self.outer = float(outer)

    @staticmethod
    def _raw_terms(
        r: Any, pref: Any, inv_a: Any, *, with_second: bool = True
    ) -> tuple[Any, Any, Any]:
        inv_r = 1.0 / r
        inv_r2 = inv_r * inv_r
        phi: Any = 0.0
        dphi: Any = 0.0
        d2phi: Any = 0.0
        for ci, di in zip(_ZBL_C, _ZBL_D, strict=True):
            k = di * inv_a
            term = ci * do("exp", -k * r)
            phi = phi + term
            dphi = dphi - k * term
            if with_second:
                d2phi = d2phi + (k * k) * term
        e = pref * phi * inv_r
        de = pref * (dphi * inv_r - phi * inv_r2)
        if not with_second:
            return e, de, None
        d2e = pref * (
            d2phi * inv_r - 2.0 * dphi * inv_r2 + 2.0 * phi * inv_r2 * inv_r
        )
        return e, de, d2e

    def _switch_coeffs(
        self, pref: Any, inv_a: Any
    ) -> tuple[Any, Any, Any]:
        delta = self.outer - self.inner
        ec, dec, d2ec = self._raw_terms(self.outer, pref, inv_a)
        a_coef = (-3.0 * dec + delta * d2ec) / (delta * delta)
        b_coef = (2.0 * dec - delta * d2ec) / (delta * delta * delta)
        c_coef = (
            -ec + 0.5 * delta * dec - (delta * delta / 12.0) * d2ec
        )
        return a_coef, b_coef, c_coef

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        pref = params["pref"]
        inv_a = params["inv_a"]
        e, de, _ = self._raw_terms(r, pref, inv_a, with_second=False)
        if "a_coef" in params:
            a_coef = params["a_coef"]
            b_coef = params["b_coef"]
            c_coef = params["c_coef"]
        else:
            a_coef, b_coef, c_coef = self._switch_coeffs(pref, inv_a)
        t = do("where", r > self.inner, r - self.inner, 0.0)
        t2 = t * t
        t3 = t2 * t
        val = e + (a_coef / 3.0) * t3 + (b_coef / 4.0) * (t3 * t) + c_coef
        deriv = de + a_coef * t2 + b_coef * t3
        return val, deriv

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        pref = params["pref"]
        inv_a = params["inv_a"]
        phi: Any = 0.0
        for ci, di in zip(_ZBL_C, _ZBL_D, strict=True):
            phi = phi + ci * do("exp", -(di * inv_a) * r)
        e = pref * phi / r
        if "a_coef" in params:
            a_coef = params["a_coef"]
            b_coef = params["b_coef"]
            c_coef = params["c_coef"]
        else:
            a_coef, b_coef, c_coef = self._switch_coeffs(pref, inv_a)
        t = do("where", r > self.inner, r - self.inner, 0.0)
        t3 = t * t * t
        return e + (a_coef / 3.0) * t3 + (b_coef / 4.0) * (t3 * t) + c_coef

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        _, deriv = self.energy_and_derivative(r, params)
        return deriv


class PowerRepulsionForm(PairForm):
    r"""Pure repulsive inverse-power pair form ``strength * (r0 / r) ** n``.

    Suited to steric and adsorbate lateral repulsion / gas-phase strain
    models (e.g., ``n = 3`` through ``12``).
    """

    param_names = ("r0", "strength")
    diverges_at_zero: ClassVar[bool] = True
    default_mixing: ClassVar[dict[str, str]] = {
        "r0": "arithmetic",
        "strength": "geometric",
    }

    def __init__(self, n: float = 3.0) -> None:
        n_f = float(n)
        if not n_f > 0.0:
            raise ValueError(f"PowerRepulsionForm requires n > 0, got {n}")
        self.n: int | float = int(n_f) if n_f.is_integer() else n_f
        self.name = f"power_repulsion_{self.n}"

    def _power(self, x: Any) -> Any:
        if self.n == 3:
            return x * x * x
        if self.n == 6:
            x2 = x * x
            return x2 * x2 * x2
        if self.n == 12:
            x2 = x * x
            x6 = x2 * x2 * x2
            return x6 * x6
        return x**self.n

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        return params["strength"] * self._power(params["r0"] / r)

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        val = self.energy(r, params)
        return (-self.n) * val / r

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        val = self.energy(r, params)
        return val, (-self.n) * val / r
