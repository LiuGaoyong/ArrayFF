"""Trainable torch module for ReaxFF.

Every floating point parameter of the trained elements (atom, pair, angle,
torsion and hydrogen-bond tables and the general parameters) is an
``nn.Parameter``; boolean masks (which interactions exist) are buffers.

The bonded topology (which pairs can be bonds, which angles, torsions and
hydrogen bonds have parameters) is built from the force field the module
was created with; increase ``skin`` if training moves the bond order
parameters far.
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.reaxff_ffield import ReaxFFParameters
from arrayff.models._torch import TorchPotential
from arrayff.models.reaxff.model import ReaxFF

__all__ = ["ReaxFFTorch"]

#: Number of species axes of every table group.
_RANK = {"atom": 1, "pair": 2, "angle": 3, "torsion": 4, "hbond": 3}


class ReaxFFTorch(ReaxFF, TorchPotential):
    """ReaxFF with trainable parameters for the elements ``species``."""

    def __init__(
        self,
        ffield: str | pathlib.Path | ReaxFFParameters,
        species: list[int] | tuple[int, ...],
        *,
        charges: str = "qeq",
        bond_cut: float = 5.0,
        hbond_cut: float = 7.5,
        builder: str = "scipy",
        skin: float = 0.5,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        ReaxFF.__init__(
            self,
            ffield,
            charges=charges,
            bond_cut=bond_cut,
            hbond_cut=hbond_cut,
            backend="torch",
            dtype=dtype,
            builder=builder,
            skin=skin,
        )
        self.elements = sorted(int(z) for z in species)
        tables, _ = self._numpy_tables(np.asarray(self.elements))
        self.tables = nn.ModuleDict()
        self._masks: dict[str, dict[str, str]] = {}
        for group, data in tables.items():
            parameters = nn.ParameterDict()
            self._masks[group] = {}
            for name, value in data.items():
                value = np.asarray(value)
                if value.dtype == bool:
                    buffer = f"mask_{group}_{name}"
                    self.register_buffer(buffer, torch.as_tensor(value))
                    self._masks[group][name] = buffer
                else:
                    parameters[name] = nn.Parameter(
                        torch.as_tensor(value, dtype=dtype)
                    )
            self.tables[group] = parameters
        self.general = nn.Parameter(
            torch.as_tensor(self.forcefield.general, dtype=dtype)
        )
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        found = [int(z) for z in elements]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"ReaxFFTorch was built for elements {self.elements}, got "
                f"{found}"
            )
        index = torch.as_tensor(
            [self.elements.index(z) for z in found],
            device=self.general.device,
        )

        def select(value: torch.Tensor, rank: int) -> torch.Tensor:
            for axis in range(rank):
                value = value.index_select(axis, index)
            return value

        params: dict[str, Any] = {}
        for group, rank in _RANK.items():
            data = {
                name: select(value, rank)
                for name, value in self.tables[group].items()
            }
            for name, buffer in self._masks[group].items():
                data[name] = select(getattr(self, buffer), rank)
            params[group] = data
        params["gp"] = self.general
        return params
