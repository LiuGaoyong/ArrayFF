"""Generalized Mie (m, n) pairwise potential."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from arrayff.models.pairwise.base import PairwisePotential
from arrayff.models.pairwise.forms import GeneralizedLJ
from arrayff.models.pairwise.lj import KIM_LJ_PARAMETERS
from arrayff.models.pairwise.params import PairParameters

__all__ = ["Mie"]


def _per_element(
    value: float | Mapping[int, float],
    elements: np.ndarray,
    label: str,
) -> np.ndarray:
    if isinstance(value, Mapping):
        missing = [int(z) for z in elements if int(z) not in value]
        if missing:
            raise KeyError(f"Missing Mie {label} parameters for Z={missing}")
        return np.array([float(value[int(z)]) for z in elements], dtype=float)
    return np.full(len(elements), float(value), dtype=float)


class Mie(PairwisePotential):
    r"""Generalized Mie ``(m, n)`` pair potential.

    Uses :class:`~arrayff.models.pairwise.forms.GeneralizedLJ` with arbitrary
    positive real exponents ``0 < n < m``. Accepts either ``(r0, depth)`` or
    ``(sigma, epsilon)`` (converted via
    ``r0 = (m / n) ** (1 / (m - n)) * sigma``). When no parameters are passed,
    falls back to OpenKIM universal LJ ``(sigma, epsilon, cutoff)`` tables
    with the chosen ``(m, n)`` exponents.
    """

    name = "mie"

    def __init__(
        self,
        r0: float | Mapping[int, float] | None = None,
        depth: float | Mapping[int, float] | None = None,
        cutoff: float | Mapping[int, float] | None = None,
        *,
        m: float = 12.0,
        n: float = 6.0,
        sigma: float | Mapping[int, float] | None = None,
        epsilon: float | Mapping[int, float] | None = None,
        shift: bool | None = None,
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
        self.form = GeneralizedLJ(m=m, n=n)
        self.m = self.form.m
        self.n = self.form.n
        self._sigma_to_r0 = float(
            (self.m / self.n) ** (1.0 / (self.m - self.n))
        )

        has_r0 = r0 is not None or depth is not None
        has_sig = sigma is not None or epsilon is not None
        if has_r0 and has_sig:
            raise ValueError(
                "Pass either (r0, depth) or (sigma, epsilon), not both."
            )
        self.kim = not has_r0 and not has_sig
        self._element_cutoffs: dict[int, float] | None = None

        if self.kim:
            if cutoff is not None:
                raise ValueError(
                    "The default KIM Mie table fixes per-element cutoffs; "
                    "pass explicit parameters to specify cutoff."
                )
            max_cutoff = max(c for c, _, _ in KIM_LJ_PARAMETERS.values())
            shift = True if shift is None else shift
            mixing = {
                "r0": "arithmetic",
                "depth": "geometric",
                "cutoff": "arithmetic",
            }
        else:
            if has_sig:
                if sigma is None or epsilon is None:
                    raise ValueError("Pass both sigma and epsilon.")
                self._use_sigma = True
            else:
                if r0 is None or depth is None:
                    raise ValueError("Pass both r0 and depth.")
                self._use_sigma = False
            if cutoff is None:
                cutoff = 10.0
            shift = False if shift is None else shift
            if isinstance(cutoff, Mapping):
                self._element_cutoffs = {
                    int(k): float(v) for k, v in cutoff.items()
                }
                if not self._element_cutoffs:
                    raise ValueError("Per-element cutoff mapping is empty.")
                max_cutoff = max(self._element_cutoffs.values())
                mixing = {
                    "r0": "arithmetic",
                    "depth": "geometric",
                    "cutoff": "arithmetic",
                }
            else:
                max_cutoff = float(cutoff)
                mixing = {"r0": "arithmetic", "depth": "geometric"}

        super().__init__(
            max_cutoff,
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
        self.sigma = sigma
        self.epsilon = epsilon
        self.mixing = mixing

    def _cutoff_for(self, atoms: Any) -> float:
        if not self.kim and self._element_cutoffs is None:
            return self.cutoff
        numbers = self._map_elements(
            np.unique(np.asarray(atoms.numbers, dtype=np.int64))
        )
        try:
            if self._element_cutoffs is not None:
                return max(self._element_cutoffs[int(z)] for z in numbers)
            return max(KIM_LJ_PARAMETERS[int(z)][0] for z in numbers)
        except (KeyError, ValueError):
            return self.cutoff

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        if self.kim:
            try:
                rows = [KIM_LJ_PARAMETERS[int(z)] for z in mapped]
            except KeyError as exc:
                raise KeyError(
                    f"No KIM parameters for Z={exc.args[0]}"
                ) from None
            cutoff_arr: np.ndarray | None = np.array(
                [row[0] for row in rows], dtype=float
            )
            depth_arr = np.array([row[1] for row in rows], dtype=float)
            r0_arr = self._sigma_to_r0 * np.array(
                [row[2] for row in rows], dtype=float
            )
        elif getattr(self, "_use_sigma", False):
            assert self.sigma is not None and self.epsilon is not None
            r0_arr = self._sigma_to_r0 * _per_element(
                self.sigma, mapped, "sigma"
            )
            depth_arr = _per_element(self.epsilon, mapped, "epsilon")
            cutoff_arr = (
                None
                if self._element_cutoffs is None
                else _per_element(self._element_cutoffs, mapped, "cutoff")
            )
        else:
            assert self.r0 is not None and self.depth is not None
            r0_arr = _per_element(self.r0, mapped, "r0")
            depth_arr = _per_element(self.depth, mapped, "depth")
            cutoff_arr = (
                None
                if self._element_cutoffs is None
                else _per_element(self._element_cutoffs, mapped, "cutoff")
            )

        if np.any(r0_arr <= 0.0):
            raise ValueError("r0 / sigma must be positive")
        if np.any(depth_arr < 0.0):
            raise ValueError("depth / epsilon must be non-negative")

        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                "r0": self._to_backend(r0_arr),
                "depth": self._to_backend(depth_arr),
            },
            mixing=self.mixing,
            cutoff=(
                None if cutoff_arr is None else self._to_backend(cutoff_arr)
            ),
        )
        self._param_cache[key] = params
        return params
