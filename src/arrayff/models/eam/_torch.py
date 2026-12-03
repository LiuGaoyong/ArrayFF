"""Optional torch wrapper for tabulated EAM potentials."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from arrayff.potentials._torch import TorchPotential
from arrayff.potentials.eam.eam import EAM

__all__ = ["EAMTorch"]


class EAMTorch(EAM, TorchPotential):
    """Torch module version of :class:`arrayff.potentials.EAM`."""

    def __init__(
        self,
        potential: str,
        *,
        max_neighbors: int | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        EAM.__init__(
            self,
            potential,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
        )
        self._init_placement(dtype, device)
