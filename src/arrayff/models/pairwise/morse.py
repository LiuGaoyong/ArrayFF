"""Morse potential built on the generic pairwise layer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from arrayff.models.pairwise.base import PairwisePotential
from arrayff.models.pairwise.forms import Morse as MorseForm
from arrayff.models.pairwise.params import PairParameters

__all__ = ["Morse"]


def _per_element(
    value: float | dict[int, float], elements: np.ndarray
) -> np.ndarray:
    if isinstance(value, dict):
        missing = [int(z) for z in elements if int(z) not in value]
        if missing:
            raise KeyError(f"Missing Morse parameters for Z={missing}")
        return np.array([float(value[int(z)]) for z in elements])
    return np.full(len(elements), float(value))


class Morse(PairwisePotential):
    """Morse potential ``depth * (exp(-2a(r-r0)) - 2 exp(-a(r-r0)))``."""

    name = "morse"
    form = MorseForm()

    def __init__(
        self,
        r0: float | dict[int, float],
        depth: float | dict[int, float],
        a: float | dict[int, float] = 1.5,
        cutoff: float = 10.0,
        *,
        shift: bool = True,
        smooth: bool = False,
        layout: str = "edges",
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        super().__init__(
            cutoff,
            shift=shift,
            smooth=smooth,
            layout=layout,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            element_map=element_map,
        )
        self.r0 = r0
        self.depth = depth
        self.a = a
        self.mixing = {
            "r0": "arithmetic",
            "depth": "geometric",
            "a": "arithmetic",
        }

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        values = {
            "r0": _per_element(self.r0, mapped),
            "depth": _per_element(self.depth, mapped),
            "a": _per_element(self.a, mapped),
        }
        if np.any(values["r0"] <= 0.0):
            raise ValueError("r0 must be positive")
        if np.any(values["depth"] < 0.0):
            raise ValueError("depth must be non-negative")
        if np.any(values["a"] <= 0.0):
            raise ValueError("a must be positive")
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                name: self._to_backend(value)
                for name, value in values.items()
            },
            mixing=self.mixing,
            cutoff=None,
        )
        self._param_cache[key] = params
        return params
