"""Trainable PyTorch module for Stillinger-Weber potentials."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.sw import SWEntry, SWParameters
from arrayff.models._torch import TorchPotential
from arrayff.models.sw.sw import StillingerWeber

__all__ = ["SWTorch"]


class SWTorch(StillingerWeber, TorchPotential):
    """Trainable Stillinger-Weber potential.

    Trains ``epsilon``, ``A``, ``B`` (pair terms) and ``lambda``, ``cos0``
    (three-body terms) while keeping geometric cutoffs (``sigma``, ``a``)
    and integer exponents (``p``, ``q``) fixed so the neighbour table
    cutoff stays invariant.
    """

    parameters = nn.Module.parameters  # type: ignore[assignment]
    _sigma: torch.Tensor
    _a: torch.Tensor
    _cut: torch.Tensor
    _gamma_sigma: torch.Tensor
    _gamma: torch.Tensor
    _p: torch.Tensor
    _q: torch.Tensor

    def __init__(
        self,
        potential: str | pathlib.Path | SWParameters = "Si.sw",
        *,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        StillingerWeber.__init__(
            self,
            potential,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        syms = list(self._potential_params.elements)
        self._param_symbols = syms
        s = len(syms)
        eps2 = np.zeros((s, s))
        sigma = np.ones((s, s))
        a_arr = np.zeros((s, s))
        gamma = np.zeros((s, s))
        A = np.zeros((s, s))
        B = np.zeros((s, s))
        p_exp = np.zeros((s, s))
        q_exp = np.zeros((s, s))
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                e = self._potential_params.entry(ei, ej, ej)
                eps2[i, j] = e.epsilon
                sigma[i, j] = e.sigma
                a_arr[i, j] = e.a
                gamma[i, j] = e.gamma
                A[i, j] = e.A
                B[i, j] = e.B
                p_exp[i, j] = e.p
                q_exp[i, j] = e.q

        lam_eps3 = np.zeros((s, s, s))
        cos0 = np.zeros((s, s, s))
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    e = self._potential_params.entry(ei, ej, ek)
                    lam_eps3[i, j, k] = e.lam * e.epsilon
                    cos0[i, j, k] = e.costheta0

        self.eps2_param = nn.Parameter(torch.as_tensor(eps2, dtype=dtype))
        self.A_param = nn.Parameter(torch.as_tensor(A, dtype=dtype))
        self.B_param = nn.Parameter(torch.as_tensor(B, dtype=dtype))
        self.lam_eps3_param = nn.Parameter(
            torch.as_tensor(lam_eps3, dtype=dtype)
        )
        self.cos0_param = nn.Parameter(torch.as_tensor(cos0, dtype=dtype))

        self.register_buffer("_sigma", torch.as_tensor(sigma, dtype=dtype))
        self.register_buffer("_a", torch.as_tensor(a_arr, dtype=dtype))
        self.register_buffer(
            "_cut", torch.as_tensor(a_arr * sigma, dtype=dtype)
        )
        self.register_buffer(
            "_gamma_sigma", torch.as_tensor(gamma * sigma, dtype=dtype)
        )
        self.register_buffer("_gamma", torch.as_tensor(gamma, dtype=dtype))
        self.register_buffer("_p", torch.as_tensor(p_exp, dtype=dtype))
        self.register_buffer("_q", torch.as_tensor(q_exp, dtype=dtype))
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        syms = self._map_symbols(elements)
        idx = torch.as_tensor(
            [self._param_symbols.index(s) for s in syms],
            dtype=torch.long,
            device=self._placement.device,
        )

        def sel2(t: torch.Tensor) -> torch.Tensor:
            return t.index_select(0, idx).index_select(1, idx)

        def sel3(t: torch.Tensor) -> torch.Tensor:
            return (
                t.index_select(0, idx)
                .index_select(1, idx)
                .index_select(2, idx)
            )

        eps2 = 0.5 * (self.eps2_param + self.eps2_param.T)
        A = 0.5 * (self.A_param + self.A_param.T)
        B = 0.5 * (self.B_param + self.B_param.T)
        lam_eps3 = 0.5 * (
            self.lam_eps3_param + self.lam_eps3_param.transpose(1, 2)
        )
        cos0 = 0.5 * (self.cos0_param + self.cos0_param.transpose(1, 2))
        return {
            "eps2": sel2(eps2),
            "sigma": sel2(self._sigma),
            "cut": sel2(self._cut),
            "gamma_sigma": sel2(self._gamma_sigma),
            "A": sel2(A),
            "B": sel2(B),
            "p": sel2(self._p),
            "q": sel2(self._q),
            "lam_eps3": sel3(lam_eps3),
            "cos0": sel3(cos0),
        }

    def as_parameters(self) -> SWParameters:
        eps2 = (
            (0.5 * (self.eps2_param + self.eps2_param.T))
            .detach()
            .cpu()
            .numpy()
        )
        A = (0.5 * (self.A_param + self.A_param.T)).detach().cpu().numpy()
        B = (0.5 * (self.B_param + self.B_param.T)).detach().cpu().numpy()
        lam_eps3 = (
            (0.5 * (self.lam_eps3_param + self.lam_eps3_param.transpose(1, 2)))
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
        sigma = self._sigma.detach().cpu().numpy()
        a_arr = self._a.detach().cpu().numpy()
        gamma = self._gamma.detach().cpu().numpy()
        p_arr = self._p.detach().cpu().numpy()
        q_arr = self._q.detach().cpu().numpy()

        entries: dict[tuple[str, str, str], SWEntry] = {}
        syms = self._param_symbols
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    if j == k:
                        eps_val = float(eps2[i, j])
                        lam_val = (
                            float(lam_eps3[i, j, k]) / eps_val
                            if abs(eps_val) > 1e-15
                            else 0.0
                        )
                        entries[(ei, ej, ek)] = SWEntry(
                            el1=ei,
                            el2=ej,
                            el3=ek,
                            epsilon=eps_val,
                            sigma=float(sigma[i, j]),
                            a=float(a_arr[i, j]),
                            lam=lam_val,
                            gamma=float(gamma[i, j]),
                            costheta0=float(cos0[i, j, k]),
                            A=float(A[i, j]),
                            B=float(B[i, j]),
                            p=float(p_arr[i, j]),
                            q=float(q_arr[i, j]),
                            tol=0.0,
                        )
                    else:
                        orig = self._potential_params.entry(ei, ej, ek)
                        eps_val = (
                            orig.epsilon if abs(orig.epsilon) > 1e-15 else 1.0
                        )
                        entries[(ei, ej, ek)] = SWEntry(
                            el1=ei,
                            el2=ej,
                            el3=ek,
                            epsilon=eps_val,
                            sigma=orig.sigma,
                            a=orig.a,
                            lam=float(lam_eps3[i, j, k]) / eps_val,
                            gamma=orig.gamma,
                            costheta0=float(cos0[i, j, k]),
                            A=orig.A,
                            B=orig.B,
                            p=orig.p,
                            q=orig.q,
                            tol=orig.tol,
                        )
        return SWParameters(entries=entries, elements=tuple(syms))

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> StillingerWeber:
        """Plain :class:`StillingerWeber` with the current trained entries."""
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
        return StillingerWeber(self.as_parameters(), **options)
