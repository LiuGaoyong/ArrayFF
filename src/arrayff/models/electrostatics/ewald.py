"""Deprecated location of the Ewald set-up helpers.

They live in :mod:`arrayff.models.electrostatics.solvers.ewald`.
"""

from __future__ import annotations

from arrayff.models.electrostatics.solvers.ewald import (
    EwaldSetup,
    ewald_setup,
    reciprocal_indices,
)

__all__ = ["EwaldSetup", "ewald_setup", "reciprocal_indices"]
