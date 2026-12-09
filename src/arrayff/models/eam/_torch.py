"""Optional torch wrapper for tabulated EAM potentials."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.eam.eam import EAM

__all__ = ["EAMTorch"]


class EAMTorch(EAM, TorchPotential):
    """Torch module version of :class:`arrayff.models.EAM`."""

    def __init__(
        self,
        potential: str,
        cutoff: float | None = None,
        *,
        max_neighbors: int | None = None,
        builder: str = "scipy",
        skin: float = 0.5,
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        EAM.__init__(
            self,
            potential,
            cutoff,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            layout=layout,
            element_map=element_map,
        )
        self._init_placement(dtype, device)
