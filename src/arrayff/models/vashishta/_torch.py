"""Trainable PyTorch module for Vashishta potentials."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from ase.data import chemical_symbols
from torch import nn

from arrayff.io.vashishta import VashishtaEntry, VashishtaParameters
from arrayff.models._torch import TorchPotential
from arrayff.models.pairwise.forms import ZBL_KE
from arrayff.models.vashishta.vashishta import Vashishta

__all__ = ["VashishtaTorch"]


class VashishtaTorch(Vashishta, TorchPotential):
    """Trainable Vashishta potential.

    Trains pair prefactors ``H``, ``D``, ``W`` and three-body ``B``, ``C``,
    ``cos0``, keeping cutoffs (``rc``, ``r0``) and screening lengths fixed.
    """

    def __init__(
        self,
        potential: str | pathlib.Path | VashishtaParameters = "SiC.vashishta",
        *,
        ke: float = ZBL_KE,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        Vashishta.__init__(
            self,
            potential,
            ke=ke,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        syms = list(self.parameters.elements)
        self._param_symbols = syms
        base = Vashishta.element_parameters(
            self,
            np.array(
                [chemical_symbols.index(s) for s in syms], dtype=np.int64
            ),
        )
        self.H_param = nn.Parameter(base["H"].detach().clone())
        self.D_param = nn.Parameter(base["D"].detach().clone())
        self.W_param = nn.Parameter(base["W"].detach().clone())
        self.B3_param = nn.Parameter(base["B3"].detach().clone())
        self.C3_param = nn.Parameter(base["C3"].detach().clone())
        self.cos0_param = nn.Parameter(base["cos0_3"].detach().clone())

        self._static_keys: list[str] = []
        for key, val in base.items():
            if key not in ("H", "D", "W", "B3", "C3", "cos0_3"):
                self.register_buffer(f"_buf_{key}", val.detach().clone())
                self._static_keys.append(key)
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        mapped = self._map_elements(elements)
        syms = [chemical_symbols[int(z)] for z in mapped]
        idx = torch.as_tensor(
            [self._param_symbols.index(s) for s in syms],
            dtype=torch.long,
            device=self._placement.device,
        )

        def sel(t: torch.Tensor) -> torch.Tensor:
            if t.ndim == 2:
                return t.index_select(0, idx).index_select(1, idx)
            return (
                t.index_select(0, idx)
                .index_select(1, idx)
                .index_select(2, idx)
            )

        out: dict[str, Any] = {
            "H": sel(0.5 * (self.H_param + self.H_param.T)),
            "D": sel(0.5 * (self.D_param + self.D_param.T)),
            "W": sel(0.5 * (self.W_param + self.W_param.T)),
            "B3": sel(0.5 * (self.B3_param + self.B3_param.transpose(1, 2))),
            "C3": sel(0.5 * (self.C3_param + self.C3_param.transpose(1, 2))),
            "cos0_3": sel(
                0.5 * (self.cos0_param + self.cos0_param.transpose(1, 2))
            ),
        }
        for key in self._static_keys:
            out[key] = sel(getattr(self, f"_buf_{key}"))
        return out

    def as_parameters(self) -> VashishtaParameters:
        H = (0.5 * (self.H_param + self.H_param.T)).detach().cpu().numpy()
        D = (0.5 * (self.D_param + self.D_param.T)).detach().cpu().numpy()
        W = (0.5 * (self.W_param + self.W_param.T)).detach().cpu().numpy()
        B3 = (
            (0.5 * (self.B3_param + self.B3_param.transpose(1, 2)))
            .detach()
            .cpu()
            .numpy()
        )
        C3 = (
            (0.5 * (self.C3_param + self.C3_param.transpose(1, 2)))
            .detach()
            .cpu()
            .numpy()
        )
        cos0 = (
            (0.5 * (self.cos0_param + self.cos0_param.transpose(1, 2)))
            .detach()
            .cpu()
            .numpy()
        )

        syms = self._param_symbols
        entries: dict[tuple[str, str, str], VashishtaEntry] = {}
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    orig = self.parameters.entry(ei, ej, ek)
                    updates: dict[str, Any] = {
                        "B": float(B3[i, j, k]),
                        "C": float(C3[i, j, k]),
                        "cos0": float(cos0[i, j, k]),
                    }
                    if j == k:
                        updates.update(
                            {
                                "H": float(H[i, j]),
                                "D": float(D[i, j]),
                                "W": float(W[i, j]),
                            }
                        )
                    entries[(ei, ej, ek)] = VashishtaEntry(
                        **{**orig.__dict__, **updates}
                    )
        return VashishtaParameters(entries=entries, elements=tuple(syms))

    def forward(self, atoms: Any) -> torch.Tensor:
        return self.energy_tensor(atoms)
