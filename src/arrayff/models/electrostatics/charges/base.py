"""Interface of the charge equilibration models.

Every model here has the on-site energy

    E_i(q) = chi_i q + 1/2 h_i q^2

and differs only in how ``chi`` and the hardness ``h = d^2 E_i / d q^2`` are
parameterised.  The charges minimise ``sum_i E_i + 1/2 q^T J q`` under a
total charge constraint, where ``J`` comes from a
:class:`~arrayff.models.electrostatics.solvers.CoulombSolver`.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar

import numpy as np

__all__ = ["ChargeModel", "per_element"]

_RESPONSES = ("frozen", "relaxed")


def per_element(
    value: float | dict[int, float], elements: np.ndarray, what: str
) -> np.ndarray:
    """``(S,)`` values of a scalar or ``{atomic_number: value}`` mapping."""
    if isinstance(value, dict):
        missing = [int(z) for z in elements if int(z) not in value]
        if missing:
            raise KeyError(
                f"Missing {what} parameter for Z={missing}; "
                f"available keys: {sorted(value)}"
            )
        return np.array([float(value[int(z)]) for z in elements])
    return np.full(len(elements), float(value))


class ChargeModel(abc.ABC):
    """On-site energy of a charge equilibration model.

    Parameters
    ----------
    q_total:
        Total charge constraint.
    response:
        ``"frozen"`` (Hellmann-Feynman, charges detached in automatic
        differentiation) or ``"relaxed"`` (differentiate through the solve).
        Both give the same forces at the equilibrium charges.
    """

    name: ClassVar[str] = "charges"

    def __init__(self, *, q_total: float = 0.0, response: str = "frozen"):
        if response not in _RESPONSES:
            raise ValueError(
                "charge_response must be 'frozen' or 'relaxed', got "
                f"{response!r}"
            )
        self.q_total = float(q_total)
        self.response = response

    @abc.abstractmethod
    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        """Return ``{"chi": (S,), "hardness": (S,)}`` numpy arrays."""
