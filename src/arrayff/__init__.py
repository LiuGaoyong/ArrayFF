"""ArrayFF: force fields on multiple array backends.

The package is organised as a thin dispatch layer (:mod:`arrayff.core`),
neighbour tables (:mod:`arrayff.neighbors`), array level models
(:mod:`arrayff.models`), file formats (:mod:`arrayff.io`) and adapters to
other libraries (:mod:`arrayff.interfaces`).  Numerical kernels never import a
concrete array library.
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from arrayff import _compat

_compat.install()

from arrayff import core, data  # noqa: E402
from arrayff.models import (  # noqa: E402
    CompositePotential,
    LennardJones,
    available_potentials,
    build_potential,
    get_potential,
)
from arrayff.models.electrostatics import QEq  # noqa: E402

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

_LEGACY_PACKAGES = ("utils", "potentials", "electrostatics")


def __getattr__(name: str) -> Any:
    if name == "ArrayFFCalculator":
        from arrayff.interfaces.ase import ArrayFFCalculator

        return ArrayFFCalculator
    if name == "TorchModel":
        from arrayff.interfaces.torch import TorchModel

        return TorchModel
    if name in _LEGACY_PACKAGES:
        return importlib.import_module(f"arrayff.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
