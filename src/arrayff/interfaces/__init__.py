"""Adapters to external libraries (ASE and PyTorch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from arrayff.interfaces.ase import ArrayFFCalculator

if TYPE_CHECKING:
    from arrayff.interfaces.torch import TorchModel

__all__ = ["ArrayFFCalculator", "TorchModel"]


def __getattr__(name: str) -> Any:
    if name == "TorchModel":
        from arrayff.interfaces.torch import TorchModel

        return TorchModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
