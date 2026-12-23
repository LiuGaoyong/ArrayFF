"""Trainable PyTorch module for Angular Dependent Potential (ADP)."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.adp import ADPTable
from arrayff.models._torch import TorchPotential
from arrayff.models.adp.adp import ADP
from arrayff.models.eam._torch import _torch_spline_coefficients

__all__ = ["ADPTorch"]


class ADPTorch(ADP, TorchPotential):
    """Trainable PyTorch module for tabulated ADP potentials."""

    _cutoff_mask: torch.Tensor
    _density_end: torch.Tensor
    _rphi_end: torch.Tensor
    _u_end: torch.Tensor
    _w_end: torch.Tensor

    def __init__(
        self,
        potential: str | pathlib.Path | ADPTable = "AlCu.adp",
        cutoff: float | None = None,
        *,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        ADP.__init__(
            self,
            potential,
            cutoff,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        self.elements = [int(z) for z in self.table.z]
        self.embedded_param = nn.Parameter(
            torch.as_tensor(
                np.array(self.table.embedded, dtype=float), dtype=dtype
            )
        )
        self.density_param = nn.Parameter(
            torch.as_tensor(
                np.array(self.table.density, dtype=float), dtype=dtype
            )
        )
        self.rphi_param = nn.Parameter(
            torch.as_tensor(np.array(self.table.rphi, dtype=float), dtype=dtype)
        )
        self.u_param = nn.Parameter(
            torch.as_tensor(np.array(self.table.u, dtype=float), dtype=dtype)
        )
        self.w_param = nn.Parameter(
            torch.as_tensor(np.array(self.table.w, dtype=float), dtype=dtype)
        )
        end_mask = np.ones(self.table.nr, dtype=float)
        end_mask[-1] = 0.0
        self.register_buffer(
            "_cutoff_mask", torch.as_tensor(end_mask, dtype=dtype)
        )
        den_end = np.array(self.table.density[..., -1:], dtype=float)
        self.register_buffer(
            "_density_end", torch.as_tensor(den_end, dtype=dtype)
        )
        for buf_name, raw_arr in (
            ("_rphi_end", self.table.rphi),
            ("_u_end", self.table.u),
            ("_w_end", self.table.w),
        ):
            arr = np.array(raw_arr, dtype=float)
            sym_arr = 0.5 * (arr + np.swapaxes(arr, 0, 1))
            self.register_buffer(
                buf_name,
                torch.as_tensor(
                    np.array(sym_arr[..., -1:], dtype=float), dtype=dtype
                ),
            )
        self._init_placement(dtype, device)

    def _effective_tables(
        self,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        emb = self.embedded_param
        mask_d = self._cutoff_mask[None, :]
        den = self.density_param * mask_d + self._density_end * (1.0 - mask_d)
        mask_p = self._cutoff_mask[None, None, :]
        rphi = (
            0.5 * (self.rphi_param + self.rphi_param.transpose(0, 1)) * mask_p
            + self._rphi_end * (1.0 - mask_p)
        )
        u = (
            0.5 * (self.u_param + self.u_param.transpose(0, 1)) * mask_p
            + self._u_end * (1.0 - mask_p)
        )
        w = (
            0.5 * (self.w_param + self.w_param.transpose(0, 1)) * mask_p
            + self._w_end * (1.0 - mask_p)
        )
        return emb, den, rphi, u, w

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        mapped = self._map_elements(elements)
        index = [self.table.index_of(int(z)) for z in mapped]
        size = len(elements)
        idx = torch.as_tensor(
            index, dtype=torch.long, device=self._placement.device
        )
        emb, den, rphi, u, w = self._effective_tables()
        dr, drho = self.table.dr, self.table.drho

        def sel_pair(t: torch.Tensor) -> torch.Tensor:
            return (
                t.index_select(0, idx)
                .index_select(1, idx)
                .reshape(size * size, -1)
            )

        return {
            "size": size,
            "embedded": _torch_spline_coefficients(
                emb.index_select(0, idx), drho
            ),
            "density": _torch_spline_coefficients(den.index_select(0, idx), dr),
            "rphi": _torch_spline_coefficients(sel_pair(rphi), dr),
            "u": _torch_spline_coefficients(sel_pair(u), dr),
            "w": _torch_spline_coefficients(sel_pair(w), dr),
            "dr": dr,
            "drho": drho,
        }

    def as_parameters(self) -> ADPTable:
        emb, den, rphi, u, w = self._effective_tables()
        return ADPTable(
            elements=self.table.elements,
            z=np.array(self.table.z, dtype=int),
            nrho=self.table.nrho,
            drho=self.table.drho,
            nr=self.table.nr,
            dr=self.table.dr,
            cutoff=self.cutoff,
            embedded=emb.detach().cpu().numpy().copy(),
            density=den.detach().cpu().numpy().copy(),
            rphi=rphi.detach().cpu().numpy().copy(),
            u=u.detach().cpu().numpy().copy(),
            w=w.detach().cpu().numpy().copy(),
        )

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> ADP:
        """Plain :class:`ADP` holding the current trained tables."""
        options: dict[str, Any] = {
            "backend": backend,
            "dtype": dtype,
            "device": device,
            "max_neighbors": self.max_neighbors,
            "builder": self.builder,
            "skin": self.skin,
            "element_map": self._element_map,
        }
        options.update(kwargs)
        return ADP(self.as_parameters(), cutoff=self.cutoff, **options)
