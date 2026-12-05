"""Torch wrapper for MEAM.

The kernel runs on the torch backend, so energies stay attached to torch
graphs and the module follows ``.to(device)``.  Parameters are read from
the library file and are not trainable.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.meam.meam import MEAM

__all__ = ["MEAMTorch"]


class MEAMTorch(MEAM, TorchPotential):
    """MEAM as an ``nn.Module`` (library parameters, analytic-free forces)."""

    def __init__(
        self,
        library: str,
        meam: str | None = None,
        elements: tuple[str, ...] | list[str] = ("Cu",),
        *,
        device: Any = None,
    ) -> None:
        import torch

        nn.Module.__init__(self)
        MEAM.__init__(
            self,
            library,
            meam,
            elements,
            backend="torch",
            dtype=torch.float64,
        )
        self._init_placement(torch.float64, device)
