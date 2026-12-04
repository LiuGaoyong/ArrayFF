"""Rappe-Goddard charge equilibration: ``E_i = chi q + 1/2 J q^2``."""

from __future__ import annotations

from typing import Any

import numpy as np

from arrayff.models.electrostatics.charges.base import ChargeModel, per_element

__all__ = ["QEqCharges"]


class QEqCharges(ChargeModel):
    """Electronegativity ``chi`` (eV) and idempotential ``J`` (eV/e^2)."""

    name = "qeq"

    def __init__(
        self,
        chi: float | dict[int, float],
        J: float | dict[int, float],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.chi = chi
        self.J = J

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        return {
            "chi": per_element(self.chi, elements, "QEq chi"),
            "hardness": per_element(self.J, elements, "QEq J"),
        }
