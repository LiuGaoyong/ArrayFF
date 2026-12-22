"""Trainable PyTorch module for Vashishta potentials."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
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

    parameters = nn.Module.parameters  # type: ignore[assignment]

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
        syms = list(self._potential_params.elements)
        self._param_symbols = syms
        base = self._tables_for_symbols(syms)
        self.H_param = nn.Parameter(base["H"].detach().clone())
        self.D_param = nn.Parameter(base["D"].detach().clone())
        self.W_param = nn.Parameter(base["W"].detach().clone())
        self.B3_param = nn.Parameter(base["B3"].detach().clone())
        self.C3_param = nn.Parameter(base["C3"].detach().clone())
        self.cos0_param = nn.Parameter(base["cos0_3"].detach().clone())

        self._static_keys: list[str] = []
        skip_keys = (
            "H",
            "D",
            "W",
            "B3",
            "C3",
            "cos0_3",
            "u_rc",
            "du_rc",
            "factor3",
            "r0_c",
            "gamma_c",
        )
        for key, val in base.items():
            if key not in skip_keys and isinstance(val, torch.Tensor):
                self.register_buffer(f"_buf_{key}", val.detach().clone())
                self._static_keys.append(key)
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        syms = self._map_symbols(elements)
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
                    orig = self._potential_params.entry(ei, ej, ek)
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

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> Vashishta:
        """Plain :class:`Vashishta` holding the current trained parameters."""
        return Vashishta(
            self.as_parameters(),
            ke=self.ke,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            builder=self.builder,
            skin=self.skin,
            element_map=self._element_map,
            **kwargs,
        )
