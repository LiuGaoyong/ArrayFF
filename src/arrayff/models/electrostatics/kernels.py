"""Pair kernels of the charge-charge interaction.

A kernel ``K(r)`` is the interaction energy of two unit charge distributions
in units of the Coulomb constant: ``E_ij = ke * q_i * q_j * K(r_ij)``.

* :meth:`CoulombKernel.full` is the whole kernel, summed directly by
  :class:`~arrayff.models.electrostatics.solvers.DirectSolver`.
* :meth:`CoulombKernel.remainder` is ``K(r) - 1/r``, the part an
  :class:`~arrayff.models.electrostatics.solvers.EwaldSolver` adds in real
  space on top of the ``1/r`` lattice sum.

Kernels receive the species index of both pair ends, so per element kernel
parameters (the ReaxFF ``gamma``) live in the parameter dictionary.
"""

from __future__ import annotations

import abc
from math import log, pi, sqrt
from typing import Any, ClassVar

import numpy as np

from arrayff.core.dispatch import do
from arrayff.core.exceptions import ScopeError
from arrayff.core.switching import quintic_switch, reaxff_taper
from arrayff.models.electrostatics.charges.base import per_element

__all__ = [
    "KE",
    "CoulombKernel",
    "GaussianKernel",
    "PairGaussianKernel",
    "PointKernel",
    "ReaxFFShieldedKernel",
    "ShieldedKernel",
    "make_kernel",
]

#: Coulomb constant in eV * Angstrom / e^2.
KE = 14.399645

_SQRT_PI = sqrt(pi)

#: The shielding remainder is switched off over ``[0.5, 1] * cutoff``; a wide
#: window keeps the truncated ``r^-3`` lattice sum smooth and well converged.
_TAPER_START = 0.5


class CoulombKernel(abc.ABC):
    """Interaction ``K(r)`` of two unit charge distributions."""

    name: ClassVar[str] = "kernel"
    #: Whether ``K(r) - 1/r`` decays fast enough for an exact Ewald sum.
    exact_ewald: ClassVar[bool] = True
    #: Range of :meth:`full` (tapered kernels); ``None`` for a ``1/r`` tail.
    range: float | None = None

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        """Per element kernel parameters (numpy arrays)."""
        return {}

    @abc.abstractmethod
    def full(
        self,
        r: Any,
        si: Any,
        sj: Any,
        params: dict[str, Any],
        *,
        with_derivative: bool = True,
    ) -> tuple[Any, Any]:
        """Return ``K(r)`` and ``dK/dr`` (or ``None`` if omitted)."""

    def remainder(
        self,
        r: Any,
        si: Any,
        sj: Any,
        params: dict[str, Any],
        *,
        with_derivative: bool = True,
    ) -> tuple[Any, Any]:
        """Return ``K(r) - 1/r`` and its derivative (or ``None``)."""
        raise ScopeError(
            f"{type(self).__name__} cannot be combined with an Ewald sum"
        )

    def remainder_cutoff(self, accuracy: float) -> float:
        """Real-space radius the remainder needs to reach ``accuracy``."""
        return 0.0


class PointKernel(CoulombKernel):
    """Point charges, ``K(r) = 1 / r``."""

    name = "point"

    def full(self, r, si, sj, params, *, with_derivative: bool = True):
        inverse = 1.0 / r
        if not with_derivative:
            return inverse, None
        return inverse, -inverse * inverse

    def remainder(self, r, si, sj, params, *, with_derivative: bool = True):
        zero = r * 0.0
        if not with_derivative:
            return zero, None
        return zero, zero


class GaussianKernel(CoulombKernel):
    """Gaussian charge clouds, ``K(r) = erf(r / width) / r``."""

    name = "gaussian"

    def __init__(self, width: float = 1.0) -> None:
        if width <= 0.0:
            raise ValueError("width must be positive")
        self.width = float(width)

    def full(self, r, si, sj, params, *, with_derivative: bool = True):
        lam = self.width
        erf = do("scipy.special.erf", r / lam)
        if not with_derivative:
            return erf / r, None
        gauss = 2.0 / (lam * _SQRT_PI) * do("exp", -((r / lam) ** 2))
        return erf / r, gauss / r - erf / (r * r)

    def remainder(self, r, si, sj, params, *, with_derivative: bool = True):
        lam = self.width
        erfc = do("scipy.special.erfc", r / lam)
        if not with_derivative:
            return -erfc / r, None
        gauss = 2.0 / (lam * _SQRT_PI) * do("exp", -((r / lam) ** 2))
        return -erfc / r, gauss / r + erfc / (r * r)

    def remainder_cutoff(self, accuracy: float) -> float:
        return self.width * sqrt(-log(accuracy))


class PairGaussianKernel(CoulombKernel):
    """Gaussian clouds with a per-element exponent.

    ``alpha = lam / (2 R^2)`` and the pair exponent is the reduced value
    ``alpha_i alpha_j / (alpha_i + alpha_j)``, so
    ``K(r) = erf(r sqrt(alpha_ij)) / r``.  Identical exponents reduce to
    :class:`GaussianKernel` with ``width = 1 / sqrt(alpha / 2)``.
    """

    name = "pair-gaussian"

    def __init__(
        self, radius: float | dict[int, float], lam: float = 0.5
    ) -> None:
        if lam <= 0.0:
            raise ValueError("lam must be positive")
        self.radius = radius
        self.lam = float(lam)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        radii = per_element(self.radius, elements, "PQEq radius")
        if np.any(radii <= 0.0):
            raise ValueError("PQEq radii must be positive")
        return {"alpha": self.lam / (2.0 * radii * radii)}

    def _beta(self, si: Any, sj: Any, params: dict[str, Any]) -> Any:
        alpha = params["alpha"]
        left = alpha[si]
        right = alpha[sj]
        return do("sqrt", left * right / (left + right))

    def full(self, r, si, sj, params, *, with_derivative: bool = True):
        beta = self._beta(si, sj, params)
        erf = do("scipy.special.erf", beta * r)
        if not with_derivative:
            return erf / r, None
        gauss = (
            2.0
            * beta
            / _SQRT_PI
            * do("exp", -((beta * r) ** 2))
        )
        return erf / r, gauss / r - erf / (r * r)

    def remainder(self, r, si, sj, params, *, with_derivative: bool = True):
        beta = self._beta(si, sj, params)
        erfc = do("scipy.special.erfc", beta * r)
        if not with_derivative:
            return -erfc / r, None
        gauss = (
            2.0
            * beta
            / _SQRT_PI
            * do("exp", -((beta * r) ** 2))
        )
        return -erfc / r, gauss / r + erfc / (r * r)

    def remainder_cutoff(self, accuracy: float) -> float:
        radii = self.radius
        if isinstance(radii, dict):
            if not radii:
                return 0.0
            largest = max(float(value) for value in radii.values())
        else:
            largest = float(radii)
        beta = sqrt(self.lam / (4.0 * largest * largest))
        return sqrt(-log(accuracy)) / beta


class ShieldedKernel(CoulombKernel):
    """Shielded Coulomb, ``K(r) = 1 / sqrt(r^2 + width^2)``.

    The remainder ``K - 1/r`` only decays like ``r^-3``.  An Ewald sum
    truncates it at ``taper_cutoff`` with a smooth switch over its outer
    half, an approximation whose error decreases with that cutoff.
    """

    name = "shielded"
    exact_ewald = False

    def __init__(self, width: float = 1.0, taper_cutoff: float = 20.0) -> None:
        if width <= 0.0:
            raise ValueError("width must be positive")
        self.width = float(width)
        self.taper_cutoff = float(taper_cutoff)

    def full(self, r, si, sj, params, *, with_derivative: bool = True):
        inverse = 1.0 / do("sqrt", r * r + self.width * self.width)
        if not with_derivative:
            return inverse, None
        return inverse, -r * inverse**3

    def remainder(self, r, si, sj, params, *, with_derivative: bool = True):
        inverse = 1.0 / do("sqrt", r * r + self.width * self.width)
        value = inverse - 1.0 / r
        switch, d_switch = quintic_switch(
            r, _TAPER_START * self.taper_cutoff, self.taper_cutoff
        )
        if not with_derivative:
            return value * switch, None
        derivative = -r * inverse**3 + 1.0 / (r * r)
        return value * switch, derivative * switch + value * d_switch

    def remainder_cutoff(self, accuracy: float) -> float:
        return self.taper_cutoff


class ReaxFFShieldedKernel(CoulombKernel):
    """ReaxFF shielded Coulomb with the seventh order taper.

    ``K(r) = Tap(r) / (r^3 + gamma_ij^-3)^(1/3)`` with
    ``gamma_ij = sqrt(gamma_i * gamma_j)``; ``Tap`` reaches zero at
    ``cutoff``, so the kernel is summed directly, also in periodic cells.
    """

    name = "reaxff"
    exact_ewald = False
    range: float

    def __init__(
        self,
        gamma: float | dict[int, float],
        cutoff: float = 10.0,
        inner: float = 0.0,
    ) -> None:
        self.gamma = gamma
        self.range = float(cutoff)
        self.inner = float(inner)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        gamma = per_element(self.gamma, elements, "gamma")
        if np.any(gamma <= 0.0):
            raise ValueError("gamma must be positive")
        return {"gamma": gamma}

    def full(self, r, si, sj, params, *, with_derivative: bool = True):
        gamma = params["gamma"]
        screening = (gamma[si] * gamma[sj]) ** -1.5
        cubed = r * r * r + screening
        denominator = cubed ** (1.0 / 3.0)
        taper, d_taper = reaxff_taper(r, self.range, self.inner)
        value = taper / denominator
        if not with_derivative:
            return value, None
        derivative = d_taper / denominator - value * r * r / cubed
        return value, derivative


def make_kernel(
    kernel: str | CoulombKernel,
    *,
    width: float = 1.0,
    taper_cutoff: float = 20.0,
) -> CoulombKernel:
    """Build a kernel from its name (or return a kernel instance)."""
    if isinstance(kernel, CoulombKernel):
        return kernel
    if kernel == "point":
        return PointKernel()
    if kernel == "gaussian":
        return GaussianKernel(width)
    if kernel == "shielded":
        return ShieldedKernel(width, taper_cutoff)
    raise ValueError(
        "kernel must be one of ('shielded', 'gaussian', 'point') or a "
        f"CoulombKernel instance, got {kernel!r}"
    )
