"""Trainable torch modules for UF2 / UF3.

The spline coefficient tables are ``nn.Parameter``; a fixed mask keeps the
trailing (smooth cutoff) coefficients, the padding and the all-zero row at
zero, so a gradient step never breaks the cutoff.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from ase.data import chemical_symbols
from torch import nn

from arrayff.core.dispatch import do
from arrayff.io.uf3 import UF3Parameters
from arrayff.models._torch import TorchPotential
from arrayff.models.uf.fit import template as uf3_template
from arrayff.models.uf.uf3 import UF2, UF3

__all__ = ["UF2Torch", "UF3Torch"]


class UF3Torch(UF3, TorchPotential):
    """UF3 with trainable spline coefficients."""

    parameters = nn.Module.parameters  # type: ignore[assignment]
    pair_mask: torch.Tensor
    triple_mask: torch.Tensor
    _triple_sym_buf: torch.Tensor

    def __init__(
        self,
        potential: str | pathlib.Path | UF3Parameters | None = None,
        *,
        species: Sequence[int | str] | None = None,
        r_min: float = 0.5,
        r_cut: float = 5.0,
        n_intervals: int = 10,
        r_cut_3b: float | None = None,
        n_intervals_3b: int | None = None,
        max_neighbors: int | None = None,
        max_triplets: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        if potential is None:
            if not species:
                raise ValueError(
                    f"{type(self).__name__} requires either a potential file "
                    "or species to initialise from scratch"
                )
            symbols = [
                s if isinstance(s, str) else chemical_symbols[int(s)]
                for s in species
            ]
            cut3 = (
                None
                if self.bodies < 3
                else (
                    min(float(r_cut), 4.0)
                    if r_cut_3b is None
                    else float(r_cut_3b)
                )
            )
            n3 = (
                None
                if cut3 is None
                else (6 if n_intervals_3b is None else int(n_intervals_3b))
            )
            potential = uf3_template(
                symbols,
                r_min=float(r_min),
                r_cut=float(r_cut),
                n_intervals=int(n_intervals),
                r_cut_3b=cut3,
                n_intervals_3b=n3,
            )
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
        p = self._potential_params
        trim = p.trailing_trim
        pair_mask = np.zeros_like(self.pair_coeff)
        for row, key in enumerate(self.pair_keys):
            pair_mask[row, : len(p.twobody[key][1]) - trim] = 1
        self.pair_param = nn.Parameter(
            torch.tensor(np.array(self.pair_coeff, copy=True), dtype=dtype)
        )
        self.register_buffer(
            "pair_mask", torch.tensor(pair_mask, dtype=dtype)
        )
        if self.triple_coeff is not None:
            triple_mask = np.zeros_like(self.triple_coeff)
            for row, key in enumerate(self.triple_keys):
                shape = p.threebody[key][1].shape
                triple_mask[
                    (row,) + tuple(slice(0, n - trim) for n in shape)
                ] = 1
            self.triple_param = nn.Parameter(
                torch.tensor(
                    np.array(self.triple_coeff, copy=True), dtype=dtype
                )
            )
            self.register_buffer(
                "triple_mask", torch.tensor(triple_mask, dtype=dtype)
            )
            self.register_buffer(
                "_triple_sym_buf",
                torch.as_tensor(self.triple_symmetric, dtype=torch.bool),
                persistent=False,
            )
        self._init_placement(dtype, device)

    _cache_coefficients: bool = False

    def _symmetrize(self, coeff: Any) -> Any:
        flags = self._triple_sym_buf[:, None, None, None]
        swapped = do("transpose", coeff, (0, 2, 1, 3))
        return do("where", flags, 0.5 * (coeff + swapped), coeff)

    def _coefficients(self) -> tuple[Any, Any]:
        pair = self.pair_param * self.pair_mask
        triple = None
        if self.triple_coeff is not None:
            triple = self._symmetrize(self.triple_param * self.triple_mask)
        return pair, triple

    def as_parameters(self) -> UF3Parameters:
        """The current coefficients as :class:`UF3Parameters`."""
        parameters = self._potential_params.copy()
        pair, triple = (
            None if t is None else t.detach().cpu().numpy()
            for t in self._coefficients()
        )
        assert pair is not None
        for row, key in enumerate(self.pair_keys):
            knots, coeff = parameters.twobody[key]
            parameters.twobody[key] = (knots, pair[row, : len(coeff)].copy())
        if triple is not None:
            for row, key in enumerate(self.triple_keys):
                knots, coeff = parameters.threebody[key]
                index = (row,) + tuple(slice(0, n) for n in coeff.shape)
                parameters.threebody[key] = (knots, triple[index].copy())
        return parameters

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> UF3:
        """Plain :class:`UF3` / :class:`UF2` holding the trained splines."""
        cls = UF2 if self.bodies < 3 else UF3
        return cls(
            self.as_parameters(),
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            max_triplets=self.max_triplets,
            builder=self.builder,
            skin=self.skin,
            layout=self.layout,
            element_map=self._element_map,
            **kwargs,
        )


class UF2Torch(UF3Torch):
    """Two-body UF3 with trainable coefficients."""

    name = "uf2"
    bodies = UF2.bodies
