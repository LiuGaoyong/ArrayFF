"""Generic pairwise potential.

Only the functional form and the per element parameters are specific to a
pairwise potential; everything else (neighbour layout, cutoffs, shifting,
smoothing, forces, virial stress, per-atom energies) lives here.
"""

from __future__ import annotations

import abc
from typing import Any

import numpy as np

from arrayff.core.dispatch import do
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Potential
from arrayff.models.pairwise.forms import MIXERS, PairForm
from arrayff.models.pairwise.params import PairParameters
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import PairView, pair_view

__all__ = ["PairwisePotential"]


def _switch(r: Any, cutoff: Any) -> Any:
    """Smooth C1 switch that goes to zero at ``cutoff``.

    Active over the last 10% of the cutoff; identity elsewhere.
    """
    inner = 0.9 * cutoff
    width = cutoff - inner
    x = (r - inner) / width
    x = do("where", r <= inner, 0.0, x)
    x = do("where", r >= cutoff, 1.0, x)
    return 1.0 - (x * x * x * (10.0 + x * (-15.0 + 6.0 * x)))


def _switch_derivative(r: Any, cutoff: Any) -> Any:
    """Derivative of :func:`_switch` with respect to ``r``."""
    inner = 0.9 * cutoff
    width = cutoff - inner
    x = (r - inner) / width
    x = do("where", r <= inner, 0.0, x)
    x = do("where", r >= cutoff, 1.0, x)
    derivative = -30.0 * x * x * (1.0 - x) * (1.0 - x) / width
    derivative = do("where", r <= inner, 0.0, derivative)
    derivative = do("where", r >= cutoff, 0.0, derivative)
    return derivative


class PairwisePotential(Potential):
    """Base class for pair potentials.

    Parameters
    ----------
    cutoff:
        Global cutoff radius (Angstrom). Ignored per pair when the parameter
        set carries per element cutoffs (OpenKIM universal model).
    shift:
        Shift each pair energy to zero at its cutoff.
    smooth:
        Multiply by a C1 switch over the last 10% of the cutoff.
    layout:
        ``"edges"`` (default) uses :class:`NeighborEdgeList`; ``"padded"``
        uses :class:`NeighborPaddedTable` for static shapes (JAX jit).
    """

    form: PairForm
    default_layout = "edges"

    def __init__(
        self,
        cutoff: float,
        *,
        shift: bool = True,
        smooth: bool = False,
        layout: str = "edges",
        **kwargs: Any,
    ) -> None:
        super().__init__(cutoff, layout=layout, **kwargs)
        self.shift = bool(shift)
        self.smooth = bool(smooth)

    # -- hooks ---------------------------------------------------------------
    @abc.abstractmethod
    def element_parameters(  # type: ignore[override]
        self,
        elements: np.ndarray,
    ) -> PairParameters:
        """Return the per element parameters of this potential."""

    def _pair_cutoff(
        self, first: Any, second: Any, params: PairParameters
    ) -> Any:
        if params.cutoff is None:
            return self.cutoff
        rule = params.mixing.get("cutoff", "geometric")
        return MIXERS[rule](params.cutoff[first], params.cutoff[second])

    # -- shared kernel ---------------------------------------------------------
    def _pairs(
        self,
        system: System,
        nbrs: Neighbors,
        params: PairParameters,
        *,
        with_derivative: bool,
    ) -> tuple[PairView, Any, Any]:
        """Return the view, pair energies and ``dV/dr`` (or ``None``)."""
        form = self.form
        view = pair_view(system, nbrs.pairs)
        first = view.gather_i(system.species)
        second = view.gather_j(system.species)
        mixed = form.mix(
            {name: params.values[name][first] for name in form.param_names},
            {name: params.values[name][second] for name in form.param_names},
            params.mixing,
        )
        cutoff = self._pair_cutoff(first, second, params)
        inside = view.valid(do("logical_and", view.r < cutoff, view.r > 0.0))
        r_safe = do("where", inside, view.r, cutoff)

        value = form.energy(r_safe, mixed)
        if self.shift:
            value = value - form.cutoff_energy(cutoff, mixed)
        derivative = None
        if with_derivative:
            derivative = form.d_energy_dr(r_safe, mixed)
        if self.smooth:
            switch = _switch(r_safe, cutoff)
            if with_derivative:
                # ``value`` already contains the shift subtraction (if any).
                derivative = derivative * switch + value * _switch_derivative(
                    r_safe, cutoff
                )
            value = value * switch
        value = do("where", inside, value, 0.0)
        if with_derivative:
            derivative = do("where", inside, derivative / r_safe, 0.0)
        return view, value, derivative

    def per_atom_energy(  # type: ignore[override]
        self, system: System, nbrs: Neighbors, params: PairParameters
    ) -> Any:
        view, value, _ = self._pairs(
            system, nbrs, params, with_derivative=False
        )
        return 0.5 * view.to_atoms(value)

    def analytic(  # type: ignore[override]
        self,
        system: System,
        nbrs: Neighbors,
        params: PairParameters,
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        with_derivative = "forces" in want or "stress" in want
        view, value, coefficient = self._pairs(
            system, nbrs, params, with_derivative=with_derivative
        )
        energies = 0.5 * view.to_atoms(value)
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            # F_i = -dV/dr * d r / d r_i = +dV/dr * (r_j - r_i) / r
            out["forces"] = view.forces(coefficient)
        if "stress" in want:
            out["stress"] = (
                view.virial(coefficient, system)
                / graph_volume(system)[:, None, None]
            )
        return out
