"""Lennard-Jones potential, expressed through the generic pairwise layer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from arrayff.models.pairwise.base import PairwisePotential
from arrayff.models.pairwise.forms import GeneralizedLJ
from arrayff.models.pairwise.lj_kim import KIM_LJ_PARAMETERS
from arrayff.models.pairwise.params import PairParameters

__all__ = ["KIM_LJ_PARAMETERS", "LennardJones"]

#: ``r0 = 2**(1/6) * sigma`` converts the usual ``(sigma, epsilon)``
#: parameterisation into the ``(r0, depth)`` one used by GeneralizedLJ.
SIGMA_TO_R0 = 2.0 ** (1.0 / 6.0)


def _per_element(
    value: float | dict[int, float], elements: np.ndarray
) -> np.ndarray:
    if isinstance(value, dict):
        missing = [int(z) for z in elements if int(z) not in value]
        if missing:
            raise KeyError(f"Missing Lennard-Jones parameters for Z={missing}")
        return np.array([float(value[int(z)]) for z in elements])
    return np.full(len(elements), float(value))


class LennardJones(PairwisePotential):
    """Lennard-Jones 6-12 potential.

    With no ``sigma``/``epsilon`` the OpenKIM universal shifted parameters are
    used (per element cutoff, geometric mixing). Passing explicit ``sigma`` /
    ``epsilon`` switches to the ASE convention: global cutoff, arithmetic
    sigma mixing, geometric epsilon mixing.
    """

    name = "lj"
    form = GeneralizedLJ(12, 6)

    def __init__(
        self,
        sigma: float | dict[int, float] | None = None,
        epsilon: float | dict[int, float] | None = None,
        cutoff: float | Mapping[int, float] | None = None,
        *,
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
        self.kim = sigma is None and epsilon is None
        self._element_cutoffs: dict[int, float] | None = None
        if self.kim:
            if cutoff is not None:
                raise ValueError(
                    "The KIM universal model fixes the cutoff at 4*sigma; "
                    "pass explicit sigma/epsilon to use a global cutoff."
                )
            max_cutoff = max(c for c, _, _ in KIM_LJ_PARAMETERS.values())
            shift = True if shift is None else shift
            # Lorentz-Berthelot: arithmetic r0/cutoff, geometric depth.
            mixing = {
                "r0": "arithmetic",
                "depth": "geometric",
                "cutoff": "arithmetic",
            }
        else:
            if sigma is None or epsilon is None:
                raise ValueError("Pass both sigma and epsilon, or neither.")
            if cutoff is None:
                raise ValueError("An explicit cutoff is required.")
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
        self.sigma = sigma
        self.epsilon = epsilon
        self.mixing = mixing

    def _cutoff_for(self, atoms) -> float:
        """Largest pair cutoff among the elements present in ``atoms``.

        The KIM model mixes per element cutoffs arithmetically, so the
        largest element cutoff bounds every pair cutoff.
        """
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
                    f"No KIM Lennard-Jones parameters for Z={exc.args[0]}"
                ) from None
            cutoff = np.array([row[0] for row in rows])
            epsilon = np.array([row[1] for row in rows])
            sigma = np.array([row[2] for row in rows])
        else:
            sigma = _per_element(self.sigma, mapped)  # type: ignore[arg-type]
            epsilon = _per_element(self.epsilon, mapped)  # type: ignore[arg-type]
            cutoff = (
                None
                if self._element_cutoffs is None
                else _per_element(self._element_cutoffs, mapped)
            )

        if np.any(sigma <= 0.0):
            raise ValueError("sigma must be positive")
        if np.any(epsilon < 0.0):
            raise ValueError("epsilon must be non-negative")

        values = {"r0": SIGMA_TO_R0 * sigma, "depth": epsilon}
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                name: self._to_backend(value)
                for name, value in values.items()
            },
            mixing=self.mixing,
            cutoff=None if cutoff is None else self._to_backend(cutoff),
        )
        self._param_cache[key] = params
        return params
