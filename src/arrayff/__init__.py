"""ArrayFF: force fields on multiple array backends.

The package is organised as a thin dispatch layer (:mod:`arrayff.core`),
neighbour tables (:mod:`arrayff.neighbors`), array level models
(:mod:`arrayff.models`), file formats (:mod:`arrayff.io`), adapters to other
libraries (:mod:`arrayff.interfaces`), and unified multi-backend parallelism
(:mod:`arrayff.parallel`). Numerical kernels never import a concrete array
library, and top-level exports are resolved lazily (PEP 562) for fast cold
start.
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff import core, data
    from arrayff.interfaces.ase import ArrayFFCalculator
    from arrayff.interfaces.torch import TorchModel
    from arrayff.models import (
        CompositePotential,
        LennardJones,
        TabulatedPair,
        available_potentials,
        build_potential,
        get_potential,
        load_lammps_hybrid,
    )
    from arrayff.models.electrostatics import QEq

try:
    __version__ = version("arrayff")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0+unknown"

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "ArrayFFCalculator": ("arrayff.interfaces.ase", "ArrayFFCalculator"),
    "CompositePotential": ("arrayff.models", "CompositePotential"),
    "LennardJones": ("arrayff.models", "LennardJones"),
    "QEq": ("arrayff.models.electrostatics", "QEq"),
    "TabulatedPair": ("arrayff.models", "TabulatedPair"),
    "TorchModel": ("arrayff.interfaces.torch", "TorchModel"),
    "available_potentials": ("arrayff.models", "available_potentials"),
    "build_potential": ("arrayff.models", "build_potential"),
    "core": ("arrayff.core", None),
    "data": ("arrayff.data", None),
    "get_potential": ("arrayff.models", "get_potential"),
    "load_lammps_hybrid": ("arrayff.models", "load_lammps_hybrid"),
}

__all__ = [
    "ArrayFFCalculator",
    "CompositePotential",
    "LennardJones",
    "QEq",
    "TabulatedPair",
    "TorchModel",
    "__version__",
    "available_potentials",
    "build_potential",
    "core",
    "data",
    "get_potential",
    "load_lammps_hybrid",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
