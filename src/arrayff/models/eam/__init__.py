"""Embedded Atom Method (EAM) potential."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from arrayff.models.eam.eam import EAM

if TYPE_CHECKING:
    from arrayff.models.eam._torch import EAMTorch

__all__ = ["EAM", "EAMTorch"]


def __getattr__(name: str) -> Any:
    if name == "EAMTorch":
        from arrayff.models.eam._torch import EAMTorch

        return EAMTorch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
