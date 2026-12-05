"""Electronegativity equalisation (Mortier): ``E_i = chi q + eta q^2``.

This is also the convention of the ReaxFF force field file, whose ``eta``
column enters the charge solve as the hardness ``2 eta``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from arrayff.models.electrostatics.charges.base import ChargeModel, per_element

__all__ = ["EEMCharges"]


class EEMCharges(ChargeModel):
    """Electronegativity ``chi`` (eV) and hardness ``eta`` (eV/e^2)."""

    name = "eem"

    def __init__(
        self,
        chi: float | dict[int, float],
        eta: float | dict[int, float],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.chi = chi
        self.eta = eta

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        return {
            "chi": per_element(self.chi, elements, "EEM chi"),
            "hardness": 2.0 * per_element(self.eta, elements, "EEM eta"),
        }
