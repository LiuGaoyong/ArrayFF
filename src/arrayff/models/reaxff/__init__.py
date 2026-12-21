"""Reactive force field (ReaxFF)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arrayff.models.reaxff._torch import ReaxFFTorch

from arrayff.models.reaxff.model import KCAL, TERMS, ReaxFF

__all__ = ["KCAL", "TERMS", "ReaxFF", "ReaxFFTorch"]


def __getattr__(name: str) -> Any:
    if name == "ReaxFFTorch":
        value = importlib.import_module(
            "arrayff.models.reaxff._torch"
        ).ReaxFFTorch
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
