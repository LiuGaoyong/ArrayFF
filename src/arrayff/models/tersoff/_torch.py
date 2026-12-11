"""Trainable PyTorch module for Tersoff potentials."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from ase.data import chemical_symbols
from torch import nn

from arrayff.io.tersoff import TersoffEntry, TersoffParameters
from arrayff.models._torch import TorchPotential
from arrayff.models.tersoff.tersoff import Tersoff

__all__ = ["TersoffTorch"]


class TersoffTorch(Tersoff, TorchPotential):
    """Trainable Tersoff potential.

    Trains the pair prefactors/exponents (``A``, ``B``, ``lambda1``,
    ``lambda2``) and bond-order parameters (``beta``, ``n``, ``h``), keeping
    cutoffs (``R``, ``D``) fixed so the neighbour table stays valid.
    """

    def __init__(
        self,
        potential: str | pathlib.Path | TersoffParameters = "Si.tersoff",
        *,
        variant: str | None = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        Tersoff.__init__(
            self,
            potential,
            variant=variant,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        syms = list(self.parameters.elements)
        self._param_symbols = syms
        base = Tersoff.element_parameters(
            self,
            np.array(
                [chemical_symbols.index(s) for s in syms], dtype=np.int64
            ),
        )
        self.A_param = nn.Parameter(base["A"].detach().clone())
        self.B_param = nn.Parameter(base["B"].detach().clone())
        self.lam1_param = nn.Parameter(base["lam1"].detach().clone())
        self.lam2_param = nn.Parameter(base["lam2"].detach().clone())
        self.h3_param = nn.Parameter(base["h3"].detach().clone())

        self._static_keys: list[str] = []
        for key, val in base.items():
            if key not in ("A", "B", "lam1", "lam2", "h3"):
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
            "A": sel(0.5 * (self.A_param + self.A_param.T)),
            "B": sel(0.5 * (self.B_param + self.B_param.T)),
            "lam1": sel(0.5 * (self.lam1_param + self.lam1_param.T)),
            "lam2": sel(0.5 * (self.lam2_param + self.lam2_param.T)),
            "h3": sel(self.h3_param),
        }
        for key in self._static_keys:
            out[key] = sel(getattr(self, f"_buf_{key}"))
        return out

    def as_parameters(self) -> TersoffParameters:
        A = (0.5 * (self.A_param + self.A_param.T)).detach().cpu().numpy()
        B = (0.5 * (self.B_param + self.B_param.T)).detach().cpu().numpy()
        lam1 = (
            (0.5 * (self.lam1_param + self.lam1_param.T)).detach().cpu().numpy()
        )
        lam2 = (
            (0.5 * (self.lam2_param + self.lam2_param.T)).detach().cpu().numpy()
        )
        h3 = self.h3_param.detach().cpu().numpy()

        syms = self._param_symbols
        entries: dict[tuple[str, str, str], TersoffEntry] = {}
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    orig = self.parameters.entry(ei, ej, ek)
                    if j == k:
                        entries[(ei, ej, ek)] = TersoffEntry(
                            **{
                                **orig.__dict__,
                                "A": float(A[i, j]),
                                "B": float(B[i, j]),
                                "lambda1": float(lam1[i, j]),
                                "lambda2": float(lam2[i, j]),
                                "costheta0": float(h3[i, j, k]),
                            }
                        )
                    else:
                        entries[(ei, ej, ek)] = TersoffEntry(
                            **{
                                **orig.__dict__,
                                "costheta0": float(h3[i, j, k]),
                            }
                        )
        return TersoffParameters(
            entries=entries, elements=tuple(syms), variant=self.variant
        )

    def forward(self, atoms: Any) -> torch.Tensor:
        return self.energy_tensor(atoms)
