"""Ultra-fast force fields (UF2 / UF3)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.models.uf._torch import UF2Torch, UF3Torch
    from arrayff.models.uf.fit import design_matrix, ridge_fit

from arrayff.models.uf.uf3 import UF2, UF3

__all__ = ["UF2", "UF2Torch", "UF3", "UF3Torch", "design_matrix", "ridge_fit"]

_LAZY = {
    "UF3Torch": "arrayff.models.uf._torch",
    "UF2Torch": "arrayff.models.uf._torch",
    "design_matrix": "arrayff.models.uf.fit",
    "ridge_fit": "arrayff.models.uf.fit",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value
