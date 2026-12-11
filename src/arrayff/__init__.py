"""ArrayFF: force fields on multiple array backends.

The package is organised as a thin dispatch layer (:mod:`arrayff.core`),
neighbour tables (:mod:`arrayff.neighbors`), array level models
(:mod:`arrayff.models`), file formats (:mod:`arrayff.io`) and adapters to
other libraries (:mod:`arrayff.interfaces`).  Numerical kernels never import a
concrete array library.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from arrayff import core, data
from arrayff.models import (
    CompositePotential,
    LennardJones,
    available_potentials,
    build_potential,
    get_potential,
)
from arrayff.models.electrostatics import QEq

if TYPE_CHECKING:
    from arrayff.interfaces.ase import ArrayFFCalculator
    from arrayff.interfaces.torch import TorchModel

try:
    __version__ = version("arrayff")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0+unknown"

__all__ = [
    "ArrayFFCalculator",
    "CompositePotential",
    "LennardJones",
    "QEq",
    "TorchModel",
    "__version__",
    "available_potentials",
    "build_potential",
    "core",
    "data",
    "get_potential",
]


def __getattr__(name: str) -> Any:
    if name == "ArrayFFCalculator":
        from arrayff.interfaces.ase import ArrayFFCalculator

        return ArrayFFCalculator
    if name == "TorchModel":
        from arrayff.interfaces.torch import TorchModel

        return TorchModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
