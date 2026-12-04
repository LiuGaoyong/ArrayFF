"""Optional torch wrapper for the effective medium theory potential."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.emt.emt import EMT

__all__ = ["EMTTorch"]


class EMTTorch(EMT, TorchPotential):
    """Torch module version of :class:`arrayff.models.EMT`.

    The EMT parameters are tabulated per element and kept frozen; the module
    exists so EMT energies and forces can participate in torch graphs (e.g.
    as a reference model in a training loss).
    """

    def __init__(
        self,
        cutoff: float | None = None,
        *,
        asap_cutoff: bool = False,
        max_neighbors: int | None = None,
        builder: str = "scipy",
        skin: float = 0.5,
        layout: str | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        EMT.__init__(
            self,
            cutoff,
            asap_cutoff=asap_cutoff,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            layout=layout,
        )
        self._init_placement(dtype, device)
