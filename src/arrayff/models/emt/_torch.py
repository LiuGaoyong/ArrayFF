"""Trainable torch wrapper for the effective medium theory potential."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from ase.data import chemical_symbols
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.emt.emt import EMT, EMT_PARAMETER_NAMES

__all__ = ["EMTTorch"]

#: Parameters stored as ``log(value)``; ``E0`` (negative) as ``log(-E0)``.
_POSITIVE = ("s0", "V0", "eta2", "kappa", "lambda", "n0")


class EMTTorch(EMT, TorchPotential):
    """Torch module of :class:`arrayff.models.EMT` with trainable parameters.

    The seven per element parameters of ``species`` are ``nn.Parameter``s
    in ``raw`` (log space; ``E0`` as ``log(-E0)`` so it stays negative),
    initialised from ``parameters`` (default the ASE table).  The logistic
    cutoff and the neighbour cutoff stay frozen at the initial ``s0``
    values.  Without ``species`` the parameters cover every element of the
    table.
    """

    def __init__(
        self,
        cutoff: float | None = None,
        *,
        species: Sequence[int] | None = None,
        parameters: Mapping[Any, Any] | None = None,
        asap_cutoff: bool = False,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        EMT.__init__(
            self,
            cutoff,
            asap_cutoff=asap_cutoff,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            layout=layout,
            parameters=parameters,
            element_map=element_map,
        )
        if species is None:
            from ase.data import atomic_numbers

            species = [atomic_numbers[s] for s in self.table]
        self.elements = sorted({int(z) for z in species})
        # np.array copies: optimizer steps must not write into the table.
        rows = []
        for z in self.elements:
            symbol = chemical_symbols[z]
            if symbol not in self.table:
                raise NotImplementedError(
                    f"No EMT potential for {symbol} (Z={z})"
                )
            rows.append(self.table[symbol])
        table = np.array(rows, dtype=float)
        initial = dict(zip(EMT_PARAMETER_NAMES, table.T, strict=True))
        values = {"E0": np.log(-initial["E0"])}
        values.update({n: np.log(initial[n]) for n in _POSITIVE})
        self.raw = nn.ParameterDict(
            {
                name: nn.Parameter(
                    torch.as_tensor(np.array(values[name]), dtype=dtype)
                )
                for name in EMT_PARAMETER_NAMES
            }
        )
        self._init_placement(dtype, device)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints written before EMTTorch had parameters hold none of
        # ``raw.*``; they ran the constructor table, so keep it.
        for name, value in self.raw.items():
            key = f"{prefix}raw.{name}"
            if key not in state_dict:
                state_dict[key] = value.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def values(self) -> dict[str, torch.Tensor]:
        """Current parameters per element of :attr:`elements` (table units)."""
        out = {"E0": -torch.exp(self.raw["E0"])}
        out.update({n: torch.exp(self.raw[n]) for n in _POSITIVE})
        return out

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        found = [int(z) for z in self._map_elements(elements)]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"EMTTorch was built for elements {self.elements}, got {found}"
            )
        index = [self.elements.index(z) for z in found]
        raw = {"E0": -torch.exp(self.raw["E0"][index])}
        raw.update({n: torch.exp(self.raw[n][index]) for n in _POSITIVE})
        return self._derived(np.asarray(elements), raw)

    def as_parameters(self) -> dict[str, tuple[float, ...]]:
        """``{symbol: (E0, s0, V0, eta2, kappa, lambda, n0)}`` (table units)."""
        values = {
            name: value.detach().cpu().tolist()
            for name, value in self.values().items()
        }
        return {
            chemical_symbols[z]: tuple(
                float(values[name][i]) for name in EMT_PARAMETER_NAMES
            )
            for i, z in enumerate(self.elements)
        }

    def as_potential(self, **kwargs: Any) -> EMT:
        """The trained model as a plain :class:`EMT` (NumPy by default)."""
        options: dict[str, Any] = {
            "asap_cutoff": self.asap_cutoff,
            "parameters": self.as_parameters(),
            "cutoff_s0": dict(self.cutoff_s0),
            "element_map": self._element_map,
        }
        options.update(kwargs)
        return EMT(self.explicit_cutoff, **options)
