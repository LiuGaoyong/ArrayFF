"""Electrostatics: charge models, Coulomb kernels and long-range solvers.

A charge equilibration model is assembled from three independent parts::

    Electrostatics(charges=QEqCharges(...), kernel=GaussianKernel(1.0),
                   solver="auto")

:class:`QEq` and :class:`EEM` are ready-made combinations.  The torch
modules ``QEqTorch`` / ``EEMTorch`` (trainable ``chi`` and hardness) are
imported lazily.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.models.electrostatics._torch import (
        CoulombTorch,
        EEMTorch,
        PQEqTorch,
        QEqTorch,
    )

from arrayff.models.electrostatics.charges import (
    ChargeModel,
    EEMCharges,
    QEqCharges,
)
from arrayff.models.electrostatics.eem import EEM
from arrayff.models.electrostatics.fixed import Coulomb
from arrayff.models.electrostatics.kernels import (
    KE,
    CoulombKernel,
    GaussianKernel,
    PairGaussianKernel,
    PointKernel,
    ReaxFFShieldedKernel,
    ShieldedKernel,
)
from arrayff.models.electrostatics.model import Electrostatics
from arrayff.models.electrostatics.pqeq import PQEq
from arrayff.models.electrostatics.qeq import QEq
from arrayff.models.electrostatics.solvers import (
    CoulombSolver,
    DirectSolver,
    EwaldSolver,
    PMESolver,
)

__all__ = [
    "KE",
    "EEM",
    "ChargeModel",
    "Coulomb",
    "CoulombKernel",
    "CoulombSolver",
    "CoulombTorch",
    "DirectSolver",
    "EEMCharges",
    "EEMTorch",
    "Electrostatics",
    "EwaldSolver",
    "GaussianKernel",
    "PMESolver",
    "PQEq",
    "PQEqTorch",
    "PairGaussianKernel",
    "PointKernel",
    "QEq",
    "QEqCharges",
    "QEqTorch",
    "ReaxFFShieldedKernel",
    "ShieldedKernel",
]

_LAZY = {
    "CoulombTorch": "arrayff.models.electrostatics._torch",
    "QEqTorch": "arrayff.models.electrostatics._torch",
    "EEMTorch": "arrayff.models.electrostatics._torch",
    "PQEqTorch": "arrayff.models.electrostatics._torch",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value
