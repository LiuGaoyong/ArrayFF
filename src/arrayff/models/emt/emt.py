"""Effective medium theory potential.

Follows the implementation in :mod:`ase.calculators.emt` (Jacobsen, Stoltze
and Norskov, Surf. Sci. 366, 394 (1996)), rewritten as a vectorised kernel over
the padded neighbour table. The energy matches ASE; forces are obtained by
automatic differentiation instead of hand coded derivatives.
"""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Mapping, Sequence
from math import log, sqrt
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from ase.units import Bohr

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import half_edge_table, pair_view

__all__ = ["EMT", "EMT_PARAMETERS", "EMT_PARAMETER_NAMES", "beta"]

#: Order of the seven per element parameters in a table row.
EMT_PARAMETER_NAMES = ("E0", "s0", "V0", "eta2", "kappa", "lambda", "n0")

#: (E0 [eV], s0 [bohr], V0 [eV], eta2 [1/bohr], kappa [1/bohr],
#:  lambda [1/bohr], n0 [1/bohr^3]), the table of :mod:`ase.calculators.emt`.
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


#: Shells of the fcc lattice sums: (neighbour count, distance / (beta s0)).
_FCC_SHELLS = ((12.0, 1.0), (6.0, sqrt(2.0)), (24.0, sqrt(3.0)))


def _gamma1_gamma2(
    s0: Any, eta2: Any, kappa: Any, rc: float, acut: float
) -> tuple[Any, Any]:
    """Return the two fcc lattice sums used by EMT (ASE convention).

    Element-wise in ``s0``, ``eta2`` and ``kappa`` (lengths in Angstrom) and
    written with :func:`do`, so it differentiates with respect to them.
    """
    gamma1 = gamma2 = None
    for count, factor in _FCC_SHELLS:
        r = beta * s0 * factor
        x = count / 12.0 / (1.0 + do("exp", acut * (r - rc)))
        term1 = x * do("exp", -eta2 * (r - beta * s0))
        term2 = x * do("exp", -kappa / beta * (r - beta * s0))
        gamma1 = term1 if gamma1 is None else gamma1 + term1
        gamma2 = term2 if gamma2 is None else gamma2 + term2
    return gamma1, gamma2


def _symbol(key: str | int) -> str:
    if isinstance(key, str) and not key.isdigit():
        if key not in atomic_numbers:
            raise ValueError(f"unknown element {key!r} in EMT parameters")
        return key
    return chemical_symbols[int(key)]


def _parameter_table(
    parameters: Mapping[Any, Any] | None,
) -> dict[str, tuple[float, ...]]:
    """Normalise a parameter table to ``{symbol: (E0, ..., n0)}``.

    Keys are symbols or atomic numbers; a row is a 7-sequence in the order
    of :data:`EMT_PARAMETER_NAMES` or a mapping with those names.
    """
    if parameters is None:
        return dict(EMT_PARAMETERS)
    table: dict[str, tuple[float, ...]] = {}
    for key, row in parameters.items():
        if isinstance(row, Mapping):
            missing = [n for n in EMT_PARAMETER_NAMES if n not in row]
            if missing:
                raise KeyError(f"EMT parameters of {key!r} miss {missing}")
            values = tuple(float(row[n]) for n in EMT_PARAMETER_NAMES)
        else:
            values = tuple(float(v) for v in row)
            if len(values) != len(EMT_PARAMETER_NAMES):
                raise ValueError(
                    f"EMT parameters of {key!r} need 7 values "
                    f"{EMT_PARAMETER_NAMES}, got {len(values)}"
                )
        table[_symbol(key)] = values
    if not table:
        raise ValueError("EMT parameters are empty")
    return table


def _cutoff(
    asap_cutoff: bool,
    numbers: np.ndarray | None,
    s0_table: Mapping[str, float] | None = None,
) -> tuple[float, float, float]:
    """Return ``(rc, rc_list, acut)`` of the logistic cutoff.

    ``s0_table`` maps symbols to ``s0`` [bohr] (default: the ASE table).
    """
    if s0_table is None:
        s0_table = {s: p[1] for s, p in EMT_PARAMETERS.items()}
    if asap_cutoff and numbers is not None and len(numbers) > 0:
        symbols = {chemical_symbols[int(z)] for z in np.unique(numbers)}
        s0_max = max(s0_table[s] for s in symbols) * Bohr
    else:
        s0_max = max(s0_table.values()) * Bohr
    r1nn = beta * s0_max
    rc = r1nn * 0.5 * (sqrt(3.0) + 2.0)
    r4nn = 2.0 * r1nn
    acut = log(1.0 / _CUTOFF_EPS - 1.0) / (r4nn - rc)
    rc_list = rc * 1.045 if asap_cutoff else rc + 0.5
    return rc, rc_list, acut


class EMT(Potential[dict[str, Any]]):
    """Effective medium theory for Al, Cu, Ag, Au, Ni, Pd, Pt (plus H/C/N/O).

    ``parameters`` replaces the ASE table: ``{symbol or Z: row}`` with a row
    of seven values in the order of :data:`EMT_PARAMETER_NAMES` (units as in
    :data:`EMT_PARAMETERS`) or a mapping with those names.  The logistic
    cutoff is computed from ``cutoff_s0`` (``{symbol: s0 [bohr]}``, default
    the ``s0`` column of the table), as ASE does from its module table.
    """

    name = "emt"
    default_layout = "edges"
    pads_pairs = True

    def __init__(
        self,
        cutoff: float | None = None,
        *,
        asap_cutoff: bool = False,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        layout: str | None = None,
        parameters: Mapping[Any, Any] | None = None,
        cutoff_s0: Mapping[Any, float] | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        self.asap_cutoff = bool(asap_cutoff)
        self.table = _parameter_table(parameters)
        if cutoff_s0 is None:
            self.cutoff_s0 = {s: row[1] for s, row in self.table.items()}
        else:
            self.cutoff_s0 = {
                _symbol(k): float(v) for k, v in cutoff_s0.items()
            }
        self.explicit_cutoff = None if cutoff is None else float(cutoff)
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self.rc, rc_list, self.acut = _cutoff(
            self.asap_cutoff, None, self.cutoff_s0
        )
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
            element_map=element_map,
        )
        if self.asap_cutoff:
            self.capabilities = dc.replace(self.capabilities, batched=False)

    def _batch_context(self, atoms_list: Sequence[Atoms]):
        if self.asap_cutoff:
            raise ScopeError(
                "EMT with asap_cutoff=True evaluates one structure at a time"
            )
        return super()._batch_context(atoms_list)

    def _cutoff_for(self, atoms) -> float:
        if self.explicit_cutoff is not None:
            return self.explicit_cutoff
        if not self.asap_cutoff:
            return self.cutoff
        mapped = self._map_elements(np.asarray(atoms.numbers))
        return _cutoff(True, mapped, self.cutoff_s0)[1]

    def _rows(self, elements: Sequence[int] | np.ndarray) -> np.ndarray:
        """The ``(n, 7)`` table rows of ``elements`` (table units)."""
        arr = np.asarray(elements, dtype=np.int64)
        symbols = self._map_symbols(arr)
        rows = []
        for z, symbol in zip(arr, symbols, strict=True):
            if symbol not in self.table:
                raise NotImplementedError(
                    f"No EMT potential for {symbol} (Z={int(z)})"
                )
            rows.append(self.table[symbol])
        if not rows:
            return np.empty((0, len(EMT_PARAMETER_NAMES)), dtype=float)
        return np.array(rows, dtype=float)

    def _derived(
        self, elements: np.ndarray, raw: dict[str, Any]
    ) -> dict[str, Any]:
        """Kernel parameters from ``raw`` (backend arrays, table units).

        The cutoff (``rc``, ``acut``, neighbour cutoff) comes from the
        frozen ``cutoff_s0`` table, not from ``raw``.
        """
        mapped = self._map_elements(np.asarray(elements, dtype=np.int64))
        rc, rc_list, acut = _cutoff(self.asap_cutoff, mapped, self.cutoff_s0)
        if self.explicit_cutoff is not None:
            rc_list = self.explicit_cutoff
        s0 = raw["s0"] * Bohr
        eta2 = raw["eta2"] / Bohr
        kappa = raw["kappa"] / Bohr
        gamma1, gamma2 = _gamma1_gamma2(s0, eta2, kappa, rc, acut)
        return {
            "E0": raw["E0"],
            "s0": s0,
            "V0": raw["V0"],
            "eta2": eta2,
            "kappa": kappa,
            "lambda": raw["lambda"] / Bohr,
            "n0": raw["n0"] / Bohr**3,
            "inv12gamma1": 1.0 / (12.0 * gamma1),
            "neghalfv0overgamma2": -0.5 * raw["V0"] / gamma2,
            "rc": self._to_backend(rc),
            "acut": self._to_backend(acut),
            "cutoff": self._to_backend(rc_list),
        }

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        table = self._rows(elements)
        raw = {
            name: self._to_backend(table[:, i])
            for i, name in enumerate(EMT_PARAMETER_NAMES)
        }
        result = self._derived(np.asarray(elements), raw)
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

        single_species = len(params["s0"]) == 1
        if single_species:
            s0_j = params["s0"][0]
            eta2_j = params["eta2"][0]
            kappa_j = params["kappa"][0]
            s0_i = s0_j
            eta2_i = eta2_j
            kappa_i = kappa_j
            chi: Any = 1.0
        else:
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
        inside = view.valid(do("logical_and", r < params["cutoff"], r > 0.0))
        r_safe = do("where", inside, r, params["rc"])
        weight = 1.0 / (
            1.0 + do("exp", params["acut"] * (r_safe - params["rc"]))
        )
        weight = do("where", inside, weight, 0.0)

        exp_eta_j = do("exp", -eta2_j * (r_safe - beta * s0_j))
        sigma1 = view.to_atoms(
            exp_eta_j * weight if single_species else exp_eta_j * chi * weight
        )
        has_neighbor = sigma1 > 0.0
        sigma1_safe = do("where", has_neighbor, sigma1, 1.0)
        eta2 = params["eta2"][0] if single_species else params["eta2"][species]
        inv12g1 = (
            params["inv12gamma1"][0]
            if single_species
            else params["inv12gamma1"][species]
        )
        ds = -do("log", sigma1_safe * inv12g1) / (beta * eta2)

        lam = (
            params["lambda"][0] if single_species else params["lambda"][species]
        )
        kappa = (
            params["kappa"][0] if single_species else params["kappa"][species]
        )
        v0 = params["V0"][0] if single_species else params["V0"][species]
        exp_lam = do("exp", -lam * ds)
        exp_kappa = do("exp", -kappa * ds)
        e_embedding = e0 * (1.0 + lam * ds) * exp_lam + 6.0 * v0 * exp_kappa

        if single_species:
            nhalf_0 = params["neghalfv0overgamma2"][0]
            es = (
                nhalf_0 * do("exp", -kappa_j * (r_safe / beta - s0_j)) * weight
            )
            eo = es
            e_pair = view.to_atoms(es)
        else:
            nhalf = params["neghalfv0overgamma2"][species]
            es = (
                view.gather_i(nhalf)
                * do("exp", -kappa_j * (r_safe / beta - s0_j))
                * chi
                * weight
            )
            eo = (
                view.gather_j(nhalf)
                * do("exp", -kappa_i * (r_safe / beta - s0_i))
                / chi
                * weight
            )
            e_pair = 0.5 * view.to_atoms(es + eo)

        energies = do("where", has_neighbor, e_embedding + e_pair - e0, -e0)
        if not with_derivatives:
            return energies, view, None

        dw_dr_over_w = do("where", inside, params["acut"] * (weight - 1.0), 0.0)
        dsigma1s = (
            exp_eta_j * weight * (dw_dr_over_w - eta2_j)
            if single_species
            else exp_eta_j * chi * weight * (dw_dr_over_w - eta2_j)
        )
        if single_species:
            dsigma1o = dsigma1s
        else:
            exp_eta_i = do("exp", -eta2_i * (r_safe - beta * s0_i))
            dsigma1o = exp_eta_i / chi * weight * (dw_dr_over_w - eta2_i)
        dE_dds = -e0 * lam * lam * ds * exp_lam - 6.0 * v0 * kappa * exp_kappa
        dE_dsigma1 = dE_dds / (-beta * eta2 * sigma1_safe)
        embedding_derivative = (
            view.gather_i(dE_dsigma1) * dsigma1s
            + view.gather_j(dE_dsigma1) * dsigma1o
        )
        if single_species:
            pair_derivative = 2.0 * es * (dw_dr_over_w - kappa_j / beta)
        else:
            pair_derivative = es * (dw_dr_over_w - kappa_j / beta) + eo * (
                dw_dr_over_w - kappa_i / beta
            )
        derivative = do(
            "where", inside, embedding_derivative + pair_derivative, 0.0
        )
        coefficient = do("where", inside, derivative / r_safe, 0.0)
        return energies, view, coefficient

    def _emt_half_numpy(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any] | None:
        """Eager NumPy canonical half-edge fast path with cutoff compaction."""
        if system.n_graphs != 1:
            return None
        positions = system.positions
        species = system.species
        if (
            type(positions) is not np.ndarray
            or type(species) is not np.ndarray
            or type(params["s0"]) is not np.ndarray
        ):
            return None
        half = half_edge_table(nbrs.pairs)
        if half is None:
            return None

        view = pair_view(system, half)
        n_atoms = view.n_atoms
        dtype = positions.dtype
        e0 = params["E0"][species]
        with_derivatives = "forces" in want or "stress" in want

        cutoff = float(params["cutoff"])
        idx = np.flatnonzero((view.r < cutoff) & (view.r > 0.0))
        if idx.size == 0:
            energies = (-e0).astype(dtype, copy=False)
            out_empty: dict[str, Any] = {}
            if "energy" in want:
                out_empty["energy"] = np.array([energies.sum()], dtype=dtype)
            if "energies" in want:
                out_empty["energies"] = energies
            if "forces" in want:
                out_empty["forces"] = np.zeros((n_atoms, 3), dtype=dtype)
            if "stress" in want:
                out_empty["stress"] = np.zeros((1, 3, 3), dtype=dtype)
            return out_empty

        r_in = view.r[idx]
        src = half.source[idx]
        tgt = half.target[idx]
        rc = float(params["rc"])
        acut = float(params["acut"])
        w = 1.0 / (1.0 + np.exp(acut * (r_in - rc)))
        single_species = len(params["s0"]) == 1

        if single_species:
            s0 = float(params["s0"][0])
            eta2 = float(params["eta2"][0])
            kappa = float(params["kappa"][0])
            inv12g1 = float(params["inv12gamma1"][0])
            lam = float(params["lambda"][0])
            v0 = float(params["V0"][0])
            nhalf_0 = float(params["neghalfv0overgamma2"][0])

            exp_eta_w = np.exp(-eta2 * (r_in - beta * s0)) * w
            sigma1 = (
                np.bincount(src, weights=exp_eta_w, minlength=n_atoms)
                + np.bincount(tgt, weights=exp_eta_w, minlength=n_atoms)
            ).astype(dtype, copy=False)
            has_neighbor = sigma1 > 0.0
            sigma1_safe = np.where(has_neighbor, sigma1, 1.0)
            ds = -np.log(sigma1_safe * inv12g1) / (beta * eta2)
            exp_lam = np.exp(-lam * ds)
            exp_kappa = np.exp(-kappa * ds)
            e_embedding = (
                e0 * (1.0 + lam * ds) * exp_lam + 6.0 * v0 * exp_kappa
            )
            es = nhalf_0 * np.exp(-kappa * (r_in / beta - s0)) * w

            out: dict[str, Any] = {}
            if "energies" in want:
                e_pair = (
                    np.bincount(src, weights=es, minlength=n_atoms)
                    + np.bincount(tgt, weights=es, minlength=n_atoms)
                ).astype(dtype, copy=False)
                energies = np.where(
                    has_neighbor, e_embedding + e_pair - e0, -e0
                ).astype(dtype, copy=False)
                out["energies"] = energies
                if "energy" in want:
                    out["energy"] = np.array([energies.sum()], dtype=dtype)
            elif "energy" in want:
                e_atom = np.where(has_neighbor, e_embedding - e0, -e0)
                out["energy"] = np.array(
                    [e_atom.sum() + 2.0 * es.sum()], dtype=dtype
                )

            if with_derivatives:
                dw_over_w = acut * (w - 1.0)
                dsigma1 = exp_eta_w * (dw_over_w - eta2)
                dE_dds = (
                    -e0 * lam * lam * ds * exp_lam
                    - 6.0 * v0 * kappa * exp_kappa
                )
                dE_dsigma1 = dE_dds / (-beta * eta2 * sigma1_safe)
                emb_deriv = (dE_dsigma1[src] + dE_dsigma1[tgt]) * dsigma1
                pair_deriv = 2.0 * es * (dw_over_w - kappa / beta)
                coeff = (emb_deriv + pair_deriv) / r_in
                vec_in = view.vectors[idx]
                g = coeff[:, None] * vec_in
                if "forces" in want:
                    out["forces"] = segment_sum(
                        g, src, n_atoms
                    ) - segment_sum(g, tgt, n_atoms)
                if "stress" in want:
                    virial = (g.T @ vec_in).reshape(1, 3, 3)
                    out["stress"] = (
                        virial / graph_volume(system)[:, None, None]
                    )
            return out

        si = species[src]
        sj = species[tgt]
        s0_i = params["s0"][si]
        s0_j = params["s0"][sj]
        eta2_i = params["eta2"][si]
        eta2_j = params["eta2"][sj]
        kappa_i = params["kappa"][si]
        kappa_j = params["kappa"][sj]
        chi = params["n0"][sj] / params["n0"][si]
        inv_chi = 1.0 / chi

        exp_eta_j_w = np.exp(-eta2_j * (r_in - beta * s0_j)) * chi * w
        exp_eta_i_w = np.exp(-eta2_i * (r_in - beta * s0_i)) * inv_chi * w
        sigma1 = (
            np.bincount(src, weights=exp_eta_j_w, minlength=n_atoms)
            + np.bincount(tgt, weights=exp_eta_i_w, minlength=n_atoms)
        ).astype(dtype, copy=False)
        has_neighbor = sigma1 > 0.0
        sigma1_safe = np.where(has_neighbor, sigma1, 1.0)
        eta2 = params["eta2"][species]
        inv12g1 = params["inv12gamma1"][species]
        ds = -np.log(sigma1_safe * inv12g1) / (beta * eta2)
        lam = params["lambda"][species]
        kappa = params["kappa"][species]
        v0 = params["V0"][species]
        exp_lam = np.exp(-lam * ds)
        exp_kappa = np.exp(-kappa * ds)
        e_embedding = e0 * (1.0 + lam * ds) * exp_lam + 6.0 * v0 * exp_kappa

        nhalf = params["neghalfv0overgamma2"]
        es = (
            nhalf[si] * np.exp(-kappa_j * (r_in / beta - s0_j)) * chi * w
        )
        eo = (
            nhalf[sj] * np.exp(-kappa_i * (r_in / beta - s0_i)) * inv_chi * w
        )

        out = {}
        if "energies" in want:
            half_ep = 0.5 * (es + eo)
            e_pair = (
                np.bincount(src, weights=half_ep, minlength=n_atoms)
                + np.bincount(tgt, weights=half_ep, minlength=n_atoms)
            ).astype(dtype, copy=False)
            energies = np.where(
                has_neighbor, e_embedding + e_pair - e0, -e0
            ).astype(dtype, copy=False)
            out["energies"] = energies
            if "energy" in want:
                out["energy"] = np.array([energies.sum()], dtype=dtype)
        elif "energy" in want:
            e_atom = np.where(has_neighbor, e_embedding - e0, -e0)
            out["energy"] = np.array(
                [e_atom.sum() + (es + eo).sum()], dtype=dtype
            )

        if with_derivatives:
            dw_over_w = acut * (w - 1.0)
            dsigma1s = exp_eta_j_w * (dw_over_w - eta2_j)
            dsigma1o = exp_eta_i_w * (dw_over_w - eta2_i)
            dE_dds = (
                -e0 * lam * lam * ds * exp_lam
                - 6.0 * v0 * kappa * exp_kappa
            )
            dE_dsigma1 = dE_dds / (-beta * eta2 * sigma1_safe)
            emb_deriv = (
                dE_dsigma1[src] * dsigma1s + dE_dsigma1[tgt] * dsigma1o
            )
            pair_deriv = es * (dw_over_w - kappa_j / beta) + eo * (
                dw_over_w - kappa_i / beta
            )
            coeff = (emb_deriv + pair_deriv) / r_in
            vec_in = view.vectors[idx]
            g = coeff[:, None] * vec_in
            if "forces" in want:
                out["forces"] = segment_sum(g, src, n_atoms) - segment_sum(
                    g, tgt, n_atoms
                )
            if "stress" in want:
                virial = (g.T @ vec_in).reshape(1, 3, 3)
                out["stress"] = virial / graph_volume(system)[:, None, None]
        return out

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        fast = self._emt_half_numpy(system, nbrs, params, ("energies",))
        if fast is not None:
            return fast["energies"]
        energies, _, _ = self._emt_terms(
            system, nbrs, params, with_derivatives=False
        )
        return energies

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        fast = self._emt_half_numpy(system, nbrs, params, want)
        if fast is not None:
            return fast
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
