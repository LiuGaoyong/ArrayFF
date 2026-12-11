"""Effective Medium Theory (EMT) potential."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from arrayff.models.emt.emt import EMT

if TYPE_CHECKING:
    from arrayff.models.emt._torch import EMTTorch

__all__ = ["EMT", "EMTTorch"]


def __getattr__(name: str) -> Any:
    if name == "EMTTorch":
        from arrayff.models.emt._torch import EMTTorch

        return EMTTorch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
