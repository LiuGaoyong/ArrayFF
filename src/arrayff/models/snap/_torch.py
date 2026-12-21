"""Trainable PyTorch module for SNAP and Quadratic SNAP potentials."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.snap import SNAPElement, SNAPParameters
from arrayff.models._torch import TorchPotential
from arrayff.models.snap.snap import SNAP

__all__ = ["SNAPTorch"]


class SNAPTorch(SNAP, TorchPotential):
    """Trainable linear or quadratic SNAP potential.

    Registers ``beta0``, ``beta`` (and ``alpha`` when ``quadraticflag=1``) as
    ``nn.Parameter``s while keeping the cutoff geometry and bispectrum basis
    fixed.
    """

    parameters = nn.Module.parameters  # type: ignore[assignment]

    def __init__(
        self,
        coeff: str | pathlib.Path | SNAPParameters = "Cu_Zuo_JPCA2020",
        param: str | pathlib.Path | None = None,
        *,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        SNAP.__init__(
            self,
            coeff,
            param,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        p = self._potential_params
        self.beta0_param = nn.Parameter(
            torch.as_tensor(
                np.array([e.beta0 for e in p.elements], dtype=float),
                dtype=dtype,
            )
        )
        self.beta_param = nn.Parameter(
            torch.as_tensor(
                np.stack([np.array(e.beta, dtype=float) for e in p.elements]),
                dtype=dtype,
            )
        )
        if p.quadraticflag:
            self.alpha_param: nn.Parameter | None = nn.Parameter(
                torch.as_tensor(
                    np.stack(
                        [
                            np.array(e.alpha, dtype=float)
                            for e in p.elements
                        ]
                    ),
                    dtype=dtype,
                )
            )
        else:
            self.alpha_param = None
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        base = dict(SNAP.element_parameters(self, elements))
        slots = [self._slot_of(int(z)) for z in elements]
        idx = torch.as_tensor(
            slots, dtype=torch.long, device=self._placement.device
        )
        base["beta0"] = self.beta0_param.index_select(0, idx)
        base["beta"] = self.beta_param.index_select(0, idx)
        if self.alpha_param is not None:
            sym = 0.5 * (
                self.alpha_param + self.alpha_param.transpose(-1, -2)
            )
            base["alpha"] = sym.index_select(0, idx)
        return base

    def as_parameters(self) -> SNAPParameters:
        p = self._potential_params
        b0 = self.beta0_param.detach().cpu().numpy()
        b = self.beta_param.detach().cpu().numpy()
        a_arr = (
            (0.5 * (self.alpha_param + self.alpha_param.transpose(-1, -2)))
            .detach()
            .cpu()
            .numpy()
            if self.alpha_param is not None
            else None
        )
        elems = []
        for i, orig in enumerate(p.elements):
            elems.append(
                SNAPElement(
                    symbol=orig.symbol,
                    radelem=orig.radelem,
                    weight=orig.weight,
                    beta0=float(b0[i]),
                    beta=b[i].copy(),
                    alpha=None if a_arr is None else a_arr[i].copy(),
                )
            )
        return SNAPParameters(
            rcutfac=p.rcutfac,
            twojmax=p.twojmax,
            elements=tuple(elems),
            rfac0=p.rfac0,
            rmin0=p.rmin0,
            switchflag=p.switchflag,
            bzeroflag=p.bzeroflag,
            quadraticflag=p.quadraticflag,
            chemflag=p.chemflag,
            bnormflag=p.bnormflag,
            wselfallflag=p.wselfallflag,
            wself=p.wself,
            diagonalstyle=p.diagonalstyle,
        )

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> SNAP:
        """Plain :class:`SNAP` holding the current trained coefficients."""
        return SNAP(
            self.as_parameters(),
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            builder=self.builder,
            skin=self.skin,
            element_map=self._element_map,
            **kwargs,
        )
