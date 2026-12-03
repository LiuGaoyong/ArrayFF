"""Effective medium theory potential.

Follows the implementation in :mod:`ase.calculators.emt` (Jacobsen, Stoltze
and Norskov, Surf. Sci. 366, 394 (1996)), rewritten as a vectorised kernel over
the padded neighbour table. The energy matches ASE; forces are obtained by
automatic differentiation instead of hand coded derivatives.
"""

from __future__ import annotations

from math import log, sqrt
from typing import Any

import numpy as np
from ase.data import chemical_symbols
from ase.units import Bohr

from arrayff.core.dispatch import do
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["EMT", "EMT_PARAMETERS", "beta"]

#: (E0 [eV], s0 [bohr], V0 [eV], eta2 [1/bohr], kappa [1/bohr],
#:  lambda [1/bohr], n0 [1/bohr^3])
EMT_PARAMETERS: dict[
    str, tuple[float, float, float, float, float, float, float]
] = {
    "Al": (-3.28, 3.00, 1.493, 1.240, 2.000, 1.169, 0.00700),
    "Cu": (-3.51, 2.67, 2.476, 1.652, 2.740, 1.906, 0.00910),
    "Ag": (-2.96, 3.01, 2.132, 1.652, 2.790, 1.892, 0.00547),
    "Au": (-3.80, 3.00, 2.321, 1.674, 2.873, 2.182, 0.00703),
    "Ni": (-4.44, 2.60, 3.673, 1.669, 2.757, 1.948, 0.01030),
    "Pd": (-3.90, 2.87, 2.773, 1.818, 3.107, 2.155, 0.00688),
    "Pt": (-5.85, 2.90, 4.067, 1.812, 3.145, 2.192, 0.00802),
    "H": (-3.21, 1.31, 0.132, 2.652, 2.790, 3.892, 0.00547),
    "C": (-3.50, 1.81, 0.332, 1.652, 2.790, 1.892, 0.01322),
    "N": (-5.10, 1.88, 0.132, 1.652, 2.790, 1.892, 0.01222),
    "O": (-4.60, 1.95, 0.332, 1.652, 2.790, 1.892, 0.00850),
}

#: ``(16 * pi / 3) ** (1/3) / sqrt(2)`` with the historical rounding.
beta = 1.809

#: Parameters at which the logistic cutoff is ``1e-4``.
_CUTOFF_EPS = 1e-4


def _gamma1_gamma2(
    s0: float, eta2: float, kappa: float, rc: float, acut: float
):
    """Return the two fcc lattice sums used by EMT (ASE convention)."""
    n = np.array([12.0, 6.0, 24.0])
    r = beta * s0 * np.sqrt([1.0, 2.0, 3.0])
    w = 1.0 / (1.0 + np.exp(acut * (r - rc)))
    x = n * w / 12.0
    gamma1 = float(x @ np.exp(-eta2 * (r - beta * s0)))
    gamma2 = float(x @ np.exp(-kappa / beta * (r - beta * s0)))
    return gamma1, gamma2


def _cutoff(
    asap_cutoff: bool, numbers: np.ndarray | None
) -> tuple[float, float, float]:
    """Return ``(rc, rc_list)`` of the logistic cutoff."""
    if asap_cutoff and numbers is not None:
        symbols = {chemical_symbols[int(z)] for z in np.unique(numbers)}
        s0_max = max(EMT_PARAMETERS[s][1] for s in symbols) * Bohr
    else:
        s0_max = max(p[1] for p in EMT_PARAMETERS.values()) * Bohr
    r1nn = beta * s0_max
    rc = r1nn * 0.5 * (sqrt(3.0) + 2.0)
    r4nn = 2.0 * r1nn
    acut = log(1.0 / _CUTOFF_EPS - 1.0) / (r4nn - rc)
    rc_list = rc * 1.045 if asap_cutoff else rc + 0.5
    return rc, rc_list, acut


class EMT(Potential):
    """Effective medium theory for Al, Cu, Ag, Au, Ni, Pd, Pt (plus H/C/N/O)."""

    name = "emt"

    def __init__(
        self,
        cutoff: float | None = None,
        *,
        asap_cutoff: bool = False,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "scipy",
        skin: float = 0.5,
        jit: bool = False,
        method: str = "auto",
        layout: str | None = None,
    ) -> None:
        self.asap_cutoff = bool(asap_cutoff)
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self.rc, rc_list, self.acut = _cutoff(self.asap_cutoff, None)
        super().__init__(
            cutoff or rc_list,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout=layout,
        )

    def _cutoff_for(self, atoms) -> float:
        if not self.asap_cutoff:
            return self.cutoff
        return _cutoff(True, np.asarray(atoms.numbers))[1]

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        rows = []
        for z in elements:
            symbol = chemical_symbols[int(z)]
            if symbol not in EMT_PARAMETERS:
                raise NotImplementedError(
                    f"No EMT potential for {symbol} (Z={int(z)})"
                )
            rows.append(EMT_PARAMETERS[symbol])
        table = np.array(rows, dtype=float)
        rc, rc_list, acut = _cutoff(self.asap_cutoff, elements)
        s0 = table[:, 1] * Bohr
        eta2 = table[:, 3] / Bohr
        kappa = table[:, 4] / Bohr
        gamma1 = np.empty(len(rows))
        gamma2 = np.empty(len(rows))
        for i, (s0_i, eta2_i, kappa_i) in enumerate(zip(s0, eta2, kappa)):
            gamma1[i], gamma2[i] = _gamma1_gamma2(
                float(s0_i), float(eta2_i), float(kappa_i), rc, acut
            )
        data = {
            "E0": table[:, 0],
            "s0": s0,
            "V0": table[:, 2],
            "eta2": eta2,
            "kappa": kappa,
            "lambda": table[:, 5] / Bohr,
            "n0": table[:, 6] / Bohr**3,
            "inv12gamma1": 1.0 / (12.0 * gamma1),
            "neghalfv0overgamma2": -0.5 * table[:, 2] / gamma2,
            "rc": rc,
            "acut": acut,
            "cutoff": rc_list,
        }
        result = {name: self._to_backend(value) for name, value in data.items()}
        self._param_cache[key] = result
        return result

    def _emt_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
    ) -> tuple[Any, Any, Any]:
        """Return ``(energies, view, dE/dr / r)``; the last is ``None``
        unless ``with_derivatives``."""
        species = system.species
        view = pair_view(system, nbrs.pairs)
        e0 = params["E0"][species]
        if view.size == 0:
            return -e0, view, (view.r if with_derivatives else None)

        species_i = view.gather_i(species)
        species_j = view.gather_j(species)
        s0_i = params["s0"][species_i]
        s0_j = params["s0"][species_j]
        eta2_i = params["eta2"][species_i]
        eta2_j = params["eta2"][species_j]
        kappa_i = params["kappa"][species_i]
        kappa_j = params["kappa"][species_j]
        chi = params["n0"][species_j] / params["n0"][species_i]

        r = view.r
        inside = view.valid(r < params["cutoff"])
        weight = 1.0 / (1.0 + do("exp", params["acut"] * (r - params["rc"])))
        weight = do("where", inside, weight, 0.0)

        exp_eta_j = do("exp", -eta2_j * (r - beta * s0_j))
        sigma1 = view.to_atoms(exp_eta_j * chi * weight)
        has_neighbor = (
            view.to_atoms(do("where", inside, r * 0.0 + 1.0, 0.0)) > 0
        )
        sigma1_safe = do("where", has_neighbor, sigma1, 1.0)
        eta2 = params["eta2"][species]
        ds = -do("log", sigma1_safe * params["inv12gamma1"][species]) / (
            beta * eta2
        )

        lam = params["lambda"][species]
        kappa = params["kappa"][species]
        v0 = params["V0"][species]
        exp_lam = do("exp", -lam * ds)
        exp_kappa = do("exp", -kappa * ds)
        e_embedding = e0 * (1.0 + lam * ds) * exp_lam + 6.0 * v0 * exp_kappa

        nhalf = params["neghalfv0overgamma2"][species]
        es = (
            view.gather_i(nhalf)
            * do("exp", -kappa_j * (r / beta - s0_j))
            * chi
            * weight
        )
        eo = (
            view.gather_j(nhalf)
            * do("exp", -kappa_i * (r / beta - s0_i))
            / chi
            * weight
        )
        e_pair = 0.5 * view.to_atoms(es + eo)

        energies = do("where", has_neighbor, e_embedding + e_pair - e0, -e0)
        if not with_derivatives:
            return energies, view, None

        dw_dr_over_w = do("where", inside, params["acut"] * (weight - 1.0), 0.0)
        exp_eta_i = do("exp", -eta2_i * (r - beta * s0_i))
        dsigma1s = exp_eta_j * chi * weight * (dw_dr_over_w - eta2_j)
        dsigma1o = exp_eta_i / chi * weight * (dw_dr_over_w - eta2_i)
        dE_dds = -e0 * lam * lam * ds * exp_lam - 6.0 * v0 * kappa * exp_kappa
        dE_dsigma1 = dE_dds / (-beta * eta2 * sigma1_safe)
        embedding_derivative = (
            view.gather_i(dE_dsigma1) * dsigma1s
            + view.gather_j(dE_dsigma1) * dsigma1o
        )
        pair_derivative = es * (dw_dr_over_w - kappa_j / beta) + eo * (
            dw_dr_over_w - kappa_i / beta
        )
        derivative = do(
            "where", inside, embedding_derivative + pair_derivative, 0.0
        )
        coefficient = do("where", inside, derivative / r, 0.0)
        return energies, view, coefficient

    def per_atom_energy(  # type: ignore[override]
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _ = self._emt_terms(
            system, nbrs, params, with_derivatives=False
        )
        return energies

    def analytic(  # type: ignore[override]
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        with_derivatives = "forces" in want or "stress" in want
        energies, view, coefficient = self._emt_terms(
            system, nbrs, params, with_derivatives=with_derivatives
        )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            out["forces"] = view.forces(coefficient)
        if "stress" in want:
            out["stress"] = (
                view.virial(coefficient, system)
                / graph_volume(system)[:, None, None]
            )
        return out
