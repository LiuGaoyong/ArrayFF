"""Trainable torch modules for UF2 / UF3.

The spline coefficient tables are ``nn.Parameter``; a fixed mask keeps the
trailing (smooth cutoff) coefficients, the padding and the all-zero row at
zero, so a gradient step never breaks the cutoff.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.uf3 import UF3Parameters
from arrayff.models._torch import TorchPotential
from arrayff.models.uf.uf3 import UF2, UF3

__all__ = ["UF2Torch", "UF3Torch"]


class UF3Torch(UF3, TorchPotential):
    """UF3 with trainable spline coefficients."""

    def __init__(
        self,
        potential: str | pathlib.Path | UF3Parameters,
        *,
        max_neighbors: int | None = None,
        max_triplets: int | None = None,
        builder: str = "scipy",
        skin: float = 0.5,
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        UF3.__init__(
            self,
            potential,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            max_triplets=max_triplets,
            builder=builder,
            skin=skin,
            layout=layout,
            element_map=element_map,
        )
        trim = self.parameters.trailing_trim
        pair_mask = np.zeros_like(self.pair_coeff)
        for row, key in enumerate(self.pair_keys):
            pair_mask[row, : len(self.parameters.twobody[key][1]) - trim] = 1
        self.pair_param = nn.Parameter(
            torch.as_tensor(self.pair_coeff, dtype=dtype)
        )
        self.register_buffer(
            "pair_mask", torch.as_tensor(pair_mask, dtype=dtype)
        )
        if self.triple_coeff is not None:
            triple_mask = np.zeros_like(self.triple_coeff)
            for row, key in enumerate(self.triple_keys):
                shape = self.parameters.threebody[key][1].shape
                triple_mask[
                    (row,) + tuple(slice(0, n - trim) for n in shape)
                ] = 1
            self.triple_param = nn.Parameter(
                torch.as_tensor(self.triple_coeff, dtype=dtype)
            )
            self.register_buffer(
                "triple_mask", torch.as_tensor(triple_mask, dtype=dtype)
            )
        self._init_placement(dtype, device)

    def _coefficients(self) -> tuple[Any, Any]:
        pair = self.pair_param * self.pair_mask
        triple = None
        if self.triple_coeff is not None:
            triple = self._symmetrize(self.triple_param * self.triple_mask)
        return pair, triple

    def as_parameters(self) -> UF3Parameters:
        """The current coefficients as :class:`UF3Parameters`."""
        parameters = self.parameters.copy()
        pair, triple = (
            None if t is None else t.detach().cpu().numpy()
            for t in self._coefficients()
        )
        for row, key in enumerate(self.pair_keys):
            knots, coeff = parameters.twobody[key]
            parameters.twobody[key] = (knots, pair[row, : len(coeff)].copy())
        for row, key in enumerate(self.triple_keys):
            knots, coeff = parameters.threebody[key]
            index = (row,) + tuple(slice(0, n) for n in coeff.shape)
            parameters.threebody[key] = (knots, triple[index].copy())
        return parameters


class UF2Torch(UF3Torch):
    """Two-body UF3 with trainable coefficients."""

    name = "uf2"
    bodies = UF2.bodies
