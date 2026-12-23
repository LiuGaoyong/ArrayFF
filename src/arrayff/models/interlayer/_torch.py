"""Trainable PyTorch modules for Kolmogorov-Crespi (KC) and ILP potentials."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.interlayer import (
    MEV_TO_EV,
    ILPEntry,
    ILPParameters,
    KCEntry,
    KCParameters,
)
from arrayff.models._torch import TorchPotential
from arrayff.models.interlayer.ilp import ILP
from arrayff.models.interlayer.kc import KolmogorovCrespi

__all__ = ["ILPTorch", "KCTorch"]


class KCTorch(KolmogorovCrespi, TorchPotential):
    """Trainable Kolmogorov-Crespi potential (trains ``C0, C2, C4, C, A``)."""

    parameters = nn.Module.parameters  # type: ignore[assignment]

    def __init__(
        self,
        potential: str | pathlib.Path | KCParameters = "CC.KC-full",
        cutoff: float = 14.0,
        *,
        mode: str = "full",
        taper: bool | None = None,
        layers: Sequence[int] | np.ndarray | None = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        KolmogorovCrespi.__init__(
            self,
            potential,
            cutoff=cutoff,
            mode=mode,
            taper=taper,
            layers=layers,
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
        self.C0_param = nn.Parameter(base["C0"].detach().clone())
        self.C2_param = nn.Parameter(base["C2"].detach().clone())
        self.C4_param = nn.Parameter(base["C4"].detach().clone())
        self.C_param = nn.Parameter(base["C"].detach().clone())
        self.A_param = nn.Parameter(base["A"].detach().clone())
        self._static_keys: list[str] = []
        for k, v in base.items():
            if k not in ("C0", "C2", "C4", "C", "A") and isinstance(
                v, torch.Tensor
            ):
                self.register_buffer(f"_buf_{k}", v.detach().clone())
                self._static_keys.append(k)
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        syms = self._map_symbols(elements)
        idxs = [self._param_symbols.index(s) for s in syms]
        idx = torch.as_tensor(
            idxs, dtype=torch.long, device=self._placement.device
        )

        def sel(t: torch.Tensor) -> torch.Tensor:
            sym = 0.5 * (t + t.T)
            return sym.index_select(0, idx).index_select(1, idx)

        out: dict[str, Any] = {
            "C0": sel(self.C0_param),
            "C2": sel(self.C2_param),
            "C4": sel(self.C4_param),
            "C": sel(self.C_param),
            "A": sel(self.A_param),
        }
        for k in self._static_keys:
            out[k] = sel(getattr(self, f"_buf_{k}"))
        return out

    def as_parameters(self) -> KCParameters:
        inv = 1.0 / MEV_TO_EV
        C0 = (
            0.5 * (self.C0_param + self.C0_param.T)
        ).detach().cpu().numpy() * inv
        C2 = (
            0.5 * (self.C2_param + self.C2_param.T)
        ).detach().cpu().numpy() * inv
        C4 = (
            0.5 * (self.C4_param + self.C4_param.T)
        ).detach().cpu().numpy() * inv
        C = (0.5 * (self.C_param + self.C_param.T)).detach().cpu().numpy() * inv
        A = (0.5 * (self.A_param + self.A_param.T)).detach().cpu().numpy() * inv
        syms = self._param_symbols
        entries: dict[tuple[str, str], KCEntry] = {}
        for (e1, e2), orig in self._potential_params.entries.items():
            i, j = syms.index(e1), syms.index(e2)
            entries[(e1, e2)] = KCEntry(
                el1=e1,
                el2=e2,
                z0=orig.z0,
                C0=float(C0[i, j]),
                C2=float(C2[i, j]),
                C4=float(C4[i, j]),
                C=float(C[i, j]),
                delta=orig.delta,
                lam=orig.lam,
                A=float(A[i, j]),
                S=orig.S,
                rcut=orig.rcut,
            )
        return KCParameters(
            entries=entries,
            elements=tuple(syms),
            has_rcut=self._potential_params.has_rcut,
        )

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> KolmogorovCrespi:
        """Plain :class:`KolmogorovCrespi` holding the trained parameters."""
        return KolmogorovCrespi(
            self.as_parameters(),
            cutoff=self.cutoff,
            mode=self.mode,
            taper=self.taper,
            layers=self.explicit_layers,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            builder=self.builder,
            skin=self.skin,
            element_map=self._element_map,
            **kwargs,
        )


class ILPTorch(ILP, TorchPotential):
    """Trainable ILP potential (trains ``eps``, ``C``, ``C6``)."""

    parameters = nn.Module.parameters  # type: ignore[assignment]

    def __init__(
        self,
        potential: str | pathlib.Path | ILPParameters = "BNCH.ILP",
        cutoff: float = 16.0,
        *,
        taper: bool = True,
        layers: Sequence[int] | np.ndarray | None = None,
        style: str = "auto",
        sublayers: Sequence[int] | np.ndarray | None = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        ILP.__init__(
            self,
            potential,
            cutoff=cutoff,
            taper=taper,
            layers=layers,
            style=style,
            sublayers=sublayers,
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
        self.eps_param = nn.Parameter(base["eps"].detach().clone())
        self.C_param = nn.Parameter(base["C"].detach().clone())
        self.C6_param = nn.Parameter(base["C6"].detach().clone())
        self._static_keys: list[str] = []
        for k, v in base.items():
            if k not in ("eps", "C", "C6") and isinstance(v, torch.Tensor):
                self.register_buffer(f"_buf_{k}", v.detach().clone())
                self._static_keys.append(k)
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        syms = self._map_symbols(elements)
        idxs = [self._param_symbols.index(s) for s in syms]
        idx = torch.as_tensor(
            idxs, dtype=torch.long, device=self._placement.device
        )

        def sel(t: torch.Tensor) -> torch.Tensor:
            sym = 0.5 * (t + t.T)
            return sym.index_select(0, idx).index_select(1, idx)

        out: dict[str, Any] = {
            "eps": sel(self.eps_param),
            "C": sel(self.C_param),
            "C6": sel(self.C6_param),
        }
        for k in self._static_keys:
            out[k] = sel(getattr(self, f"_buf_{k}"))
        return out

    def as_parameters(self) -> ILPParameters:
        inv = 1.0 / MEV_TO_EV
        eps = (
            0.5 * (self.eps_param + self.eps_param.T)
        ).detach().cpu().numpy() * inv
        C = (0.5 * (self.C_param + self.C_param.T)).detach().cpu().numpy() * inv
        C6 = (
            0.5 * (self.C6_param + self.C6_param.T)
        ).detach().cpu().numpy() * inv
        syms = self._param_symbols
        entries: dict[tuple[str, str], ILPEntry] = {}
        for (e1, e2), orig in self._potential_params.entries.items():
            i, j = syms.index(e1), syms.index(e2)
            entries[(e1, e2)] = ILPEntry(
                el1=e1,
                el2=e2,
                beta=orig.beta,
                alpha=orig.alpha,
                delta=orig.delta,
                epsilon=float(eps[i, j]),
                C=float(C[i, j]),
                d=orig.d,
                sR=orig.sR,
                reff=orig.reff,
                C6=float(C6[i, j]),
                S=orig.S,
                rcut=orig.rcut,
            )
        return ILPParameters(entries=entries, elements=tuple(syms))

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> ILP:
        """Plain :class:`ILP` holding the current trained parameters."""
        return ILP(
            self.as_parameters(),
            cutoff=self.cutoff,
            taper=self.taper,
            layers=self.explicit_layers,
            style=self.style,
            sublayers=self.explicit_sublayers,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            builder=self.builder,
            skin=self.skin,
            element_map=self._element_map,
            **kwargs,
        )
