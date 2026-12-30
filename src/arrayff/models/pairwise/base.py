"""Generic pairwise potential.

Only the functional form and the per element parameters are specific to a
pairwise potential; everything else (neighbour layout, cutoffs, shifting,
smoothing, forces, virial stress, per-atom energies) lives here.
"""

from __future__ import annotations

import abc
from typing import Any

import numpy as np

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.switching import quintic_switch
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Potential
from arrayff.models.pairwise.forms import MIXERS, PairForm
from arrayff.models.pairwise.params import PairParameters
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import PairView, half_edge_table, pair_view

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
        in_cut = view.valid(view.r < cutoff)
        inside = do("logical_and", in_cut, view.r > 0.0)
        overlap = do("logical_and", in_cut, view.r <= 0.0)
        diverges = bool(getattr(form, "diverges_at_zero", False))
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
        if diverges:
            value = do("where", overlap, float("inf"), value)
        else:
            ref_grid = next(iter(mixed_grid.values()))
            e_zero_grid = form.energy(do("zeros_like", ref_grid), mixed_grid)
            if shift_grid is not None:
                e_zero_grid = e_zero_grid - shift_grid
            value = do("where", overlap, e_zero_grid[first, second], value)
        if with_derivative:
            # Guard r == 0.0 so coincident pairs never produce 0/0 NaN forces.
            derivative = do("where", inside, derivative / r_safe, 0.0)
        return view, value, derivative

    def _try_half_numpy(
        self,
        system: System,
        nbrs: Neighbors,
        params: PairParameters,
        want: tuple[str, ...],
    ) -> dict[str, Any] | None:
        """Eager NumPy canonical half-edge fast path with cutoff compaction."""
        if system.n_graphs != 1:
            return None
        positions = system.positions
        species = system.species
        if type(positions) is not np.ndarray or type(species) is not np.ndarray:
            return None
        half = half_edge_table(nbrs.pairs)
        if half is None:
            return None
        mixed_grid, cutoff_grid, shift_grid = self._pair_tables(params)
        for val in mixed_grid.values():
            if type(val) is not np.ndarray:
                return None
            if val.shape[0] > 1 and not np.array_equal(val, val.T):
                return None
        if params.cutoff is not None:
            if type(cutoff_grid) is not np.ndarray:
                return None
            if (
                cutoff_grid.shape[0] > 1
                and not np.array_equal(cutoff_grid, cutoff_grid.T)
            ):
                return None

        view = pair_view(system, half)
        n_atoms = view.n_atoms
        dtype = positions.dtype
        first_val = next(iter(mixed_grid.values()))
        single_species = int(first_val.shape[0]) == 1

        if single_species:
            cutoff_val: Any = (
                cutoff_grid if params.cutoff is None else cutoff_grid[0, 0]
            )
            in_cut = view.r < cutoff_val
            inside = in_cut & (view.r > 0.0)
            overlap = in_cut & (view.r <= 0.0)
        else:
            first_all = species[half.source]
            second_all = species[half.target]
            cutoff_all = (
                cutoff_grid
                if params.cutoff is None
                else cutoff_grid[first_all, second_all]
            )
            in_cut = view.r < cutoff_all
            inside = in_cut & (view.r > 0.0)
            overlap = in_cut & (view.r <= 0.0)

        idx = np.flatnonzero(inside)
        ov_idx = np.flatnonzero(overlap)
        with_derivative = "forces" in want or "stress" in want
        if idx.size == 0 and ov_idx.size == 0:
            out_empty: dict[str, Any] = {}
            if "energy" in want:
                out_empty["energy"] = np.zeros((1,), dtype=dtype)
            if "energies" in want:
                out_empty["energies"] = np.zeros(n_atoms, dtype=dtype)
            if "forces" in want:
                out_empty["forces"] = np.zeros((n_atoms, 3), dtype=dtype)
            if "stress" in want:
                out_empty["stress"] = np.zeros((1, 3, 3), dtype=dtype)
            return out_empty

        form = self.form
        out: dict[str, Any] = {}
        energies_acc = (
            np.zeros(n_atoms, dtype=dtype)
            if "energies" in want
            else None
        )
        energy_total = 0.0

        if idx.size > 0:
            r_in = view.r[idx]
            src_in = half.source[idx]
            tgt_in = half.target[idx]
            if single_species:
                mixed = {name: val[0, 0] for name, val in mixed_grid.items()}
                cutoff_in: Any = (
                    cutoff_grid
                    if params.cutoff is None
                    else cutoff_grid[0, 0]
                )
                shift_in = None if shift_grid is None else shift_grid[0, 0]
            else:
                first = first_all[idx]  # type: ignore[possibly-undefined]
                second = second_all[idx]  # type: ignore[possibly-undefined]
                mixed = {
                    name: val[first, second]
                    for name, val in mixed_grid.items()
                }
                cutoff_in = (
                    cutoff_grid
                    if params.cutoff is None
                    else cutoff_all[idx]  # type: ignore[possibly-undefined]
                )
                shift_in = (
                    None if shift_grid is None else shift_grid[first, second]
                )

            if with_derivative:
                if hasattr(form, "energy_and_derivative"):
                    value, derivative = form.energy_and_derivative(r_in, mixed)
                else:
                    value = form.energy(r_in, mixed)
                    derivative = form.d_energy_dr(r_in, mixed)
            else:
                value = form.energy(r_in, mixed)
                derivative = None
            if shift_in is not None:
                value = value - shift_in
            if self.smooth:
                switch, d_switch = quintic_switch(
                    r_in, _SWITCH_START * cutoff_in, cutoff_in
                )
                if with_derivative:
                    derivative = derivative * switch + value * d_switch
                value = value * switch

            if energies_acc is not None:
                half_val = 0.5 * value
                energies_acc = energies_acc + (
                    np.bincount(src_in, weights=half_val, minlength=n_atoms)
                    + np.bincount(tgt_in, weights=half_val, minlength=n_atoms)
                ).astype(dtype, copy=False)
            elif "energy" in want:
                energy_total = float(value.sum())

            if with_derivative:
                coeff = derivative / r_in
                vec_in = view.vectors[idx]
                g = coeff[:, None] * vec_in
                if "forces" in want:
                    out["forces"] = segment_sum(
                        g, src_in, n_atoms
                    ) - segment_sum(g, tgt_in, n_atoms)
                if "stress" in want:
                    virial = (g.T @ vec_in).reshape(1, 3, 3)
                    out["stress"] = (
                        virial / graph_volume(system)[:, None, None]
                    )
        elif with_derivative:
            if "forces" in want:
                out["forces"] = np.zeros((n_atoms, 3), dtype=dtype)
            if "stress" in want:
                out["stress"] = np.zeros((1, 3, 3), dtype=dtype)

        if ov_idx.size > 0:
            ov_src = half.source[ov_idx]
            ov_tgt = half.target[ov_idx]
            if bool(getattr(form, "diverges_at_zero", False)):
                if energies_acc is not None:
                    energies_acc[ov_src] = np.inf
                    energies_acc[ov_tgt] = np.inf
                energy_total = float("inf")
            else:
                if single_species:
                    ov_mixed = {
                        name: val[0, 0] for name, val in mixed_grid.items()
                    }
                    ov_shift = None if shift_grid is None else shift_grid[0, 0]
                else:
                    ov_f = first_all[ov_idx]  # type: ignore[possibly-undefined]
                    ov_s = second_all[ov_idx]  # type: ignore[possibly-undefined]
                    ov_mixed = {
                        name: val[ov_f, ov_s]
                        for name, val in mixed_grid.items()
                    }
                    ov_shift = (
                        None if shift_grid is None else shift_grid[ov_f, ov_s]
                    )
                ov_val = np.asarray(
                    form.energy(
                        np.zeros(ov_idx.size, dtype=dtype), ov_mixed
                    ),
                    dtype=dtype,
                )
                if ov_shift is not None:
                    ov_val = ov_val - ov_shift
                if energies_acc is not None:
                    hv_ov = 0.5 * ov_val
                    energies_acc = energies_acc + (
                        np.bincount(ov_src, weights=hv_ov, minlength=n_atoms)
                        + np.bincount(ov_tgt, weights=hv_ov, minlength=n_atoms)
                    ).astype(dtype, copy=False)
                elif "energy" in want:
                    energy_total += float(ov_val.sum())

        if energies_acc is not None:
            out["energies"] = energies_acc
            if "energy" in want:
                out["energy"] = np.array(
                    [float(energies_acc.sum())], dtype=dtype
                )
        elif "energy" in want:
            out["energy"] = np.array([energy_total], dtype=dtype)
        return out

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: PairParameters
    ) -> Any:
        fast = self._try_half_numpy(system, nbrs, params, ("energies",))
        if fast is not None:
            return fast["energies"]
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
        fast = self._try_half_numpy(system, nbrs, params, want)
        if fast is not None:
            return fast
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
