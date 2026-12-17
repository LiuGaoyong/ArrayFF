"""Buckingham pair potential built on the generic pairwise layer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from arrayff.models.pairwise.base import PairwisePotential
from arrayff.models.pairwise.forms import Buckingham as BuckinghamForm
from arrayff.models.pairwise.params import PairParameters

__all__ = ["Buckingham"]


def _per_element(
    value: float | Mapping[int, float], elements: np.ndarray, name: str
) -> np.ndarray:
    if isinstance(value, Mapping):
        missing = [int(z) for z in elements if int(z) not in value]
        if missing:
            raise KeyError(
                f"Missing Buckingham parameter {name!r} for Z={missing}"
            )
        return np.array([float(value[int(z)]) for z in elements])
    return np.full(len(elements), float(value))


def _pair_matrices(
    pairs: Mapping[tuple[int, int], tuple[float, float, float]],
    elements: np.ndarray,
) -> dict[str, np.ndarray]:
    size = len(elements)
    a_mat = np.zeros((size, size), dtype=float)
    rho_mat = np.ones((size, size), dtype=float)
    c_mat = np.zeros((size, size), dtype=float)
    for i, zi in enumerate(elements):
        for j, zj in enumerate(elements):
            entry = pairs.get((int(zi), int(zj))) or pairs.get(
                (int(zj), int(zi))
            )
            if entry is None:
                continue
            a_val, rho_val, c_val = entry
            if a_val < 0.0:
                raise ValueError("Buckingham A must be non-negative")
            if rho_val <= 0.0:
                raise ValueError("Buckingham rho must be positive")
            if c_val < 0.0:
                raise ValueError("Buckingham C must be non-negative")
            a_mat[i, j] = float(a_val)
            rho_mat[i, j] = float(rho_val)
            c_mat[i, j] = float(c_val)
    return {"A": a_mat, "rho": rho_mat, "C": c_mat}


class Buckingham(PairwisePotential):
    r"""Buckingham potential ``A * exp(-r / rho) - C / r^6``.

    Parameters can be supplied either per element (``A``, ``rho``, ``C``,
    combined with geometric/arithmetic mixing) or explicitly per species pair
    via ``pairs={(z_i, z_j): (A, rho, C)}`` (matching LAMMPS
    ``pair_style buck``; unspecified pairs default to ``A=0, rho=1, C=0``).
    """

    name = "buck"
    form = BuckinghamForm()

    def __init__(
        self,
        A: float | Mapping[int, float] | None = None,
        rho: float | Mapping[int, float] | None = None,
        C: float | Mapping[int, float] | None = None,
        cutoff: float = 10.0,
        *,
        pairs: Mapping[tuple[int, int], tuple[float, float, float]]
        | None = None,
        shift: bool = False,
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
        if pairs is None and (A is None or rho is None or C is None):
            raise ValueError(
                "Buckingham requires either pairs={(zi, zj): (A, rho, C)} "
                "or per-element A, rho and C"
            )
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
        self.A = A
        self.rho = rho
        self.C = C
        self.pairs: dict[tuple[int, int], tuple[float, float, float]] | None = (
            {
                (int(zi), int(zj)): (float(a_), float(rho_), float(c_))
                for (zi, zj), (a_, rho_, c_) in pairs.items()
            }
            if pairs is not None
            else None
        )
        self.mixing = {
            "A": "geometric",
            "rho": "arithmetic",
            "C": "geometric",
        }

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        if self.pairs is not None:
            raw = _pair_matrices(self.pairs, mapped)
        else:
            assert (
                self.A is not None
                and self.rho is not None
                and self.C is not None
            )
            raw = {
                "A": _per_element(self.A, mapped, "A"),
                "rho": _per_element(self.rho, mapped, "rho"),
                "C": _per_element(self.C, mapped, "C"),
            }
            if np.any(raw["A"] < 0.0):
                raise ValueError("Buckingham A must be non-negative")
            if np.any(raw["rho"] <= 0.0):
                raise ValueError("Buckingham rho must be positive")
            if np.any(raw["C"] < 0.0):
                raise ValueError("Buckingham C must be non-negative")
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                name: self._to_backend(value) for name, value in raw.items()
            },
            mixing=self.mixing,
            cutoff=None,
        )
        self._param_cache[key] = params
        return params
