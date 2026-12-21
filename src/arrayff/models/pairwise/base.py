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
from arrayff.core.switching import quintic_switch
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Potential
from arrayff.models.pairwise.forms import MIXERS, PairForm
from arrayff.models.pairwise.params import PairParameters
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import PairView, pair_view

__all__ = ["PairwisePotential"]

#: The smoothing switch acts over the last 10% of every pair cutoff.
_SWITCH_START = 0.9


class PairwisePotential(Potential[PairParameters]):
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
    pads_pairs = True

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
        self._param_cache: dict[tuple[int, ...], PairParameters] = {}

    # -- hooks ---------------------------------------------------------------
    @abc.abstractmethod
    def element_parameters(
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

    def _pair_tables(
        self, params: PairParameters
    ) -> tuple[dict[str, Any], Any, Any]:
        """Mix parameters and optional shift energy on the ``(S, S)`` grid."""
        form = self.form
        per_elem = [
            name
            for name in form.param_names
            if len(params.values[name].shape) == 1
        ]
        mixed_grid: dict[str, Any] = {
            name: params.values[name]
            for name in form.param_names
            if len(params.values[name].shape) == 2
        }
        if per_elem:
            mixed_grid.update(
                form.mix(
                    {name: params.values[name][:, None] for name in per_elem},
                    {name: params.values[name][None, :] for name in per_elem},
                    params.mixing,
                )
            )
        if params.cutoff is None:
            cutoff_grid: Any = self.cutoff
        else:
            rule = params.mixing.get("cutoff", "geometric")
            cutoff_grid = MIXERS[rule](
                params.cutoff[:, None], params.cutoff[None, :]
            )
        shift_grid = (
            form.cutoff_energy(cutoff_grid, mixed_grid) if self.shift else None
        )
        switch_fn = getattr(form, "_switch_coeffs", None)
        if switch_fn is not None:
            a_c, b_c, c_c = switch_fn(
                mixed_grid["pref"], mixed_grid["inv_a"]
            )
            mixed_grid = dict(mixed_grid)
            mixed_grid["a_coef"] = a_c
            mixed_grid["b_coef"] = b_c
            mixed_grid["c_coef"] = c_c
        return mixed_grid, cutoff_grid, shift_grid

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
        mixed_grid, cutoff_grid, shift_grid = self._pair_tables(params)
        mixed = {
            name: val[first, second] for name, val in mixed_grid.items()
        }
        cutoff = (
            cutoff_grid
            if params.cutoff is None
            else cutoff_grid[first, second]
        )
        inside = view.valid(do("logical_and", view.r < cutoff, view.r > 0.0))
        r_safe = do("where", inside, view.r, cutoff)

        if with_derivative:
            if hasattr(form, "energy_and_derivative"):
                value, derivative = form.energy_and_derivative(r_safe, mixed)
            else:
                value = form.energy(r_safe, mixed)
                derivative = form.d_energy_dr(r_safe, mixed)
        else:
            value = form.energy(r_safe, mixed)
            derivative = None
        if shift_grid is not None:
            value = value - shift_grid[first, second]
        if self.smooth:
            switch, d_switch = quintic_switch(
                r_safe, _SWITCH_START * cutoff, cutoff
            )
            if with_derivative:
                # ``value`` already contains the shift subtraction (if any).
                derivative = derivative * switch + value * d_switch
            value = value * switch
        value = do("where", inside, value, 0.0)
        if with_derivative:
            derivative = do("where", inside, derivative / r_safe, 0.0)
        return view, value, derivative

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: PairParameters
    ) -> Any:
        view, value, _ = self._pairs(
            system, nbrs, params, with_derivative=False
        )
        return 0.5 * view.to_atoms(value)

    def analytic(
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
        out: dict[str, Any] = {}
        if "energy" in want or "energies" in want:
            energies = 0.5 * view.to_atoms(value)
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
