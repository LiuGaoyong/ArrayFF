"""Fixed-charge Coulomb potentials (direct, Ewald, Smooth PME, Wolf, DSF).

Reuses the existing :mod:`arrayff.models.electrostatics.solvers` for direct
summation, half-space Ewald and Smooth PME, and adds the purely short-ranged
Wolf (``coul/wolf``) and Damped Shifted Force (``coul/dsf``) forms.
"""

from __future__ import annotations

import dataclasses as dc
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics._routing import (
    all_pairs_table,
    build_electrostatics_table,
    select_solver,
    solver_from_neighbors,
)
from arrayff.models.electrostatics.kernels import KE, PointKernel
from arrayff.models.electrostatics.solvers import (
    CoulombSolver,
    DirectSolver,
    EwaldSolver,
    PMESolver,
)
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import PairView, half_edge_table, pair_view

__all__ = ["Coulomb"]

_SOLVERS = ("auto", "direct", "ewald", "pme", "wolf", "dsf")
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


def _coul_half_forces_virial(
    view: PairView,
    coefficient: Any,
    system: System,
    *,
    want_forces: bool,
    want_stress: bool,
    is_half: bool,
) -> tuple[Any, Any]:
    """Compute real-space forces and virial for full or canonical half-edges."""
    forces = None
    virial = None
    if is_half:
        vec = view.vectors
        g_vec = coefficient[:, None] * vec
        if want_forces:
            forces = segment_sum(g_vec, view.centre, view.n_atoms) - (
                segment_sum(g_vec, view.neighbour, view.n_atoms)
            )
        if want_stress:
            virial = do(
                "reshape", do("matmul", do("transpose", g_vec), vec), (1, 3, 3)
            )
    else:
        if want_forces:
            forces = view.forces(coefficient)
        if want_stress:
            virial = view.virial(coefficient, system)
    return forces, virial


def _coul_short_range_half_numpy(
    model: Coulomb,
    system: System,
    nbrs: Neighbors,
    q: Any,
    *,
    with_derivatives: bool,
    with_stress: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    """Half-edge eager float64 NumPy path for Wolf and DSF Coulomb."""
    if (
        system.n_graphs != 1
        or type(system.positions) is not np.ndarray
        or system.positions.dtype != np.float64
        or type(q) is not np.ndarray
    ):
        return None
    half_table = half_edge_table(nbrs.pairs)
    if half_table is None:
        return None
    view = pair_view(system, half_table)
    n = view.n_atoms
    rc = model.cutoff
    alpha = model.alpha
    erfc_rc = math.erfc(alpha * rc)
    exp_rc = math.exp(-(alpha * rc) ** 2)
    e_shift = erfc_rc / rc
    f_shift = erfc_rc / (rc * rc) + _TWO_OVER_SQRT_PI * alpha * exp_rc / rc
    e_self_term = (
        0.5 * (e_shift + f_shift * rc)
        if model.solver == "dsf"
        else 0.5 * e_shift
    )
    self_coeff = -model.ke * (e_self_term + alpha / math.sqrt(math.pi))
    energies = self_coeff * (q * q)

    act = np.flatnonzero((view.r < rc) & (view.r > 0.0))
    if act.size == 0:
        forces = (
            np.zeros((n, 3), dtype=np.float64) if with_derivatives else None
        )
        virial = (
            np.zeros((1, 3, 3), dtype=np.float64)
            if with_derivatives and with_stress
            else None
        )
        return energies, forces, virial

    from scipy.special import erfc as sp_erfc

    r_a = view.r[act]
    src = view.centre[act]
    tgt = view.neighbour[act]
    inv_r = 1.0 / r_a
    erfc_ar = sp_erfc(alpha * r_a)
    if model.solver == "dsf":
        phi = erfc_ar * inv_r - e_shift + f_shift * (r_a - rc)
    else:
        phi = erfc_ar * inv_r - e_shift
    qq = model.ke * q[src] * q[tgt]
    pair_e = 0.5 * qq * phi
    energies = energies + np.bincount(src, weights=pair_e, minlength=n)
    energies = energies + np.bincount(tgt, weights=pair_e, minlength=n)
    if not with_derivatives:
        return energies, None, None

    exp_ar = np.exp(-(alpha * alpha) * (r_a * r_a))
    dphi = -(
        erfc_ar * inv_r * inv_r + _TWO_OVER_SQRT_PI * alpha * exp_ar * inv_r
    )
    if model.solver == "dsf":
        dphi = dphi + f_shift
    coeff = qq * dphi * inv_r
    vec_a = view.vectors[act]
    g_vec = coeff[:, None] * vec_a
    forces = segment_sum(g_vec, src, n) - segment_sum(g_vec, tgt, n)
    virial = (g_vec.T @ vec_a)[None] if with_stress else None
    return energies, forces, virial


class Coulomb(Potential[dict[str, Any]]):
    """Fixed-charge electrostatic potential.

    Parameters
    ----------
    charges:
        Per-element charges ``{Z: q}`` in elementary charge units.  When
        ``None``, charges are read from ``atoms.get_initial_charges()``.
    solver:
        ``"auto"`` (Ewald/PME for periodic cells, direct sum for clusters),
        ``"direct"``, ``"ewald"``, ``"pme"``, ``"wolf"`` (damped shifted
        potential) or ``"dsf"`` (damped shifted force, matching LAMMPS
        ``pair_style coul/dsf``).
    cutoff:
        Real-space cutoff (Angstrom) used by ``ewald``, ``pme``, ``wolf``
        and ``dsf``.
    alpha:
        Damping parameter (1/Angstrom) for ``wolf`` and ``dsf``.
    ewald_accuracy:
        Target accuracy of the Ewald / PME reciprocal splitting.
    pme_threshold:
        Atom-count threshold above which ``solver="auto"`` selects Smooth PME.
    pme_grid_spacing:
        Optional PME grid spacing (Angstrom).
    ke:
        Coulomb constant in eV * Angstrom / e^2.
    """

    name = "coul"
    supports_charges = True
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        produces_charges=True,
        batched=False,
    )

    def __init__(
        self,
        charges: Mapping[int, float] | None = None,
        *,
        solver: str | CoulombSolver = "auto",
        cutoff: float = 10.0,
        alpha: float = 0.2,
        ewald_accuracy: float = 1e-6,
        pme_threshold: int = 512,
        pme_grid_spacing: float | None = None,
        ke: float = KE,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        jit: bool | None = None,
        method: str = "auto",
        skin: float = 0.0,
        builder: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if not isinstance(solver, CoulombSolver) and solver not in _SOLVERS:
            raise ValueError(
                f"solver must be one of {_SOLVERS} or a CoulombSolver, got "
                f"{solver!r}"
            )
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if cutoff <= 0.0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        super().__init__(
            cutoff,
            backend=backend,
            dtype=dtype,
            device=device,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout="edges",
            element_map=element_map,
        )
        self.element_charges: dict[int, float] | None = (
            {int(k): float(v) for k, v in charges.items()}
            if charges is not None
            else None
        )
        self.solver = solver
        self.alpha = float(alpha)
        self.ke = float(ke)
        self.pme_threshold = int(pme_threshold)
        self.kernel = PointKernel()
        self._ewald = EwaldSolver(ewald_accuracy, cutoff)
        self._pme = PMESolver(
            ewald_accuracy, cutoff, grid_spacing=pme_grid_spacing
        )
        self._direct = DirectSolver()
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        if self._is_short_range():
            self.capabilities = dc.replace(
                self.capabilities, per_atom_energy=True, batched=True
            )

    # -- solver & neighbour handling -----------------------------------------
    def _is_short_range(self) -> bool:
        return isinstance(self.solver, str) and self.solver in ("wolf", "dsf")

    def _solver_for_atoms(self, atoms: Atoms) -> CoulombSolver:
        return select_solver(
            atoms,
            owner_name=type(self).__name__,
            solver=self.solver,
            direct=self._direct,
            ewald=self._ewald,
            pme=self._pme,
            allow_pme=True,
            pme_threshold=self.pme_threshold,
        )

    def _solver_from(self, nbrs: Neighbors) -> CoulombSolver:
        return solver_from_neighbors(
            nbrs,
            solver=self.solver,
            direct=self._direct,
            ewald=self._ewald,
            pme=self._pme,
        )

    def _all_pairs(self, atoms: Atoms):
        return all_pairs_table(
            atoms, backend=self.backend, device=self.device
        )

    def _table(self, atoms: Atoms) -> Neighbors:
        if self._is_short_range():
            return super()._table(atoms)
        solver = self._solver_for_atoms(atoms)
        return build_electrostatics_table(self, atoms, solver, self.kernel)

    def _batch_context(self, atoms_list: Sequence[Atoms]):
        if self._is_short_range():
            system, nbrs, params = super()._batch_context(atoms_list)
            if self.element_charges is None:
                q_init = np.concatenate(
                    [
                        np.asarray(a.get_initial_charges(), dtype=float)
                        for a in atoms_list
                    ]
                )
                params = dict(params)
                params["atom_charges"] = self._to_backend(q_init)
            return system, nbrs, params
        raise ScopeError(
            f"{type(self).__name__} evaluates one structure at a time"
        )

    def _context(
        self, atoms: Atoms
    ) -> tuple[System, Neighbors, dict[str, Any]]:
        system, nbrs, params = super()._context(atoms)
        if self.element_charges is None:
            q_init = np.asarray(atoms.get_initial_charges(), dtype=float)
            params = dict(params)
            params["atom_charges"] = self._to_backend(q_init)
        return system, nbrs, params

    # -- parameters ----------------------------------------------------------
    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        if self.element_charges is None:
            return {}
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        missing = [
            int(z) for z in mapped if int(z) not in self.element_charges
        ]
        if missing:
            raise KeyError(f"Missing Coulomb charges for Z={missing}")
        arr = np.array(
            [self.element_charges[int(z)] for z in mapped], dtype=float
        )
        out = {"species_charges": self._to_backend(arr)}
        self._param_cache[key] = out
        return out

    # -- kernels -------------------------------------------------------------
    @staticmethod
    def _atom_charges(system: System, params: dict[str, Any]) -> Any:
        if "atom_charges" in params:
            return params["atom_charges"]
        return params["species_charges"][system.species]

    def _short_range_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
    ) -> tuple[Any, Any, Any, Any]:
        """Wolf / DSF pair energies and optional force coefficient."""
        q = self._atom_charges(system, params)
        view = pair_view(system, nbrs.pairs)
        rc = self.cutoff
        alpha = self.alpha
        inside = view.valid(do("logical_and", view.r < rc, view.r > 0.0))
        r_safe = do("where", inside, view.r, rc)
        inv_r = 1.0 / r_safe

        erfc_ar = do("scipy.special.erfc", alpha * r_safe)
        erfc_rc = math.erfc(alpha * rc)
        exp_rc = math.exp(-(alpha * rc) ** 2)
        e_shift = erfc_rc / rc
        f_shift = erfc_rc / (rc * rc) + _TWO_OVER_SQRT_PI * alpha * exp_rc / rc

        if self.solver == "dsf":
            phi = erfc_ar * inv_r - e_shift + f_shift * (r_safe - rc)
            e_self_term = 0.5 * (e_shift + f_shift * rc)
        else:
            phi = erfc_ar * inv_r - e_shift
            e_self_term = 0.5 * e_shift

        qi = view.gather_i(q)
        qj = view.gather_j(q)
        qq = self.ke * qi * qj
        pair_e = do("where", inside, qq * phi, 0.0)
        self_coeff = -self.ke * (e_self_term + alpha / math.sqrt(math.pi))
        energies = self_coeff * (q * q) + 0.5 * view.to_atoms(pair_e)

        if not with_derivatives:
            return energies, q, view, None

        exp_ar = do("exp", -(alpha * alpha) * (r_safe * r_safe))
        dphi = -(
            erfc_ar * inv_r * inv_r + _TWO_OVER_SQRT_PI * alpha * exp_ar * inv_r
        )
        if self.solver == "dsf":
            dphi = dphi + f_shift
        coeff = do("where", inside, qq * dphi * inv_r, 0.0)
        return energies, q, view, coeff

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        if not self._is_short_range():
            raise ScopeError(
                f"{type(self).__name__} with solver={self.solver!r} does not "
                "provide per-atom energies"
            )
        energies, _, _, _ = self._short_range_terms(
            system, nbrs, params, with_derivatives=False
        )
        return energies

    def total_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        if self._is_short_range():
            q = self._atom_charges(system, params)
            fast = _coul_short_range_half_numpy(
                self, system, nbrs, q, with_derivatives=False, with_stress=False
            )
            if fast is not None:
                return graph_sum(fast[0], system)
            energies, _, _, _ = self._short_range_terms(
                system, nbrs, params, with_derivatives=False
            )
            return graph_sum(energies, system)
        if system.n_graphs != 1:
            raise ScopeError("Coulomb Ewald/PME/direct is not batched")
        q = self._atom_charges(system, params)
        solver = self._solver_from(nbrs)
        view, phi, _, is_half = solver.real_space_half(
            system, nbrs, self.kernel, params, with_derivative=False
        )
        if isinstance(solver, PMESolver):
            real_e = (1.0 if is_half else 0.5) * do(
                "sum", view.gather_i(q) * view.gather_j(q) * phi
            )
            lat_e, _, _ = solver.fixed_charge_lattice(
                q,
                system,
                nbrs,
                want_energy=True,
                want_forces=False,
                want_stress=False,
            )
            energy = self.ke * (real_e + lat_e)
            return do("reshape", energy, (1,))
        j_mv, _, _ = solver.operator(view, phi, system, nbrs, is_half=is_half)
        energy = 0.5 * self.ke * do("sum", q * j_mv(q))
        return do("reshape", energy, (1,))

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        if self._is_short_range():
            with_deriv = "forces" in want or "stress" in want
            q = self._atom_charges(system, params)
            fast = _coul_short_range_half_numpy(
                self,
                system,
                nbrs,
                q,
                with_derivatives=with_deriv,
                with_stress="stress" in want,
            )
            if fast is not None:
                energies_f, forces_f, virial_f = fast
                out: dict[str, Any] = {}
                if "energy" in want:
                    out["energy"] = graph_sum(energies_f, system)
                if "energies" in want:
                    out["energies"] = energies_f
                if "charges" in want:
                    out["charges"] = q
                if "forces" in want:
                    out["forces"] = forces_f
                if "stress" in want:
                    out["stress"] = (
                        virial_f / graph_volume(system)[:, None, None]
                    )
                return out
            energies, q, view, coeff = self._short_range_terms(
                system, nbrs, params, with_derivatives=with_deriv
            )
            out = {}
            if "energy" in want:
                out["energy"] = graph_sum(energies, system)
            if "energies" in want:
                out["energies"] = energies
            if "charges" in want:
                out["charges"] = q
            if "forces" in want:
                out["forces"] = view.forces(coeff)
            if "stress" in want:
                out["stress"] = (
                    view.virial(coeff, system)
                    / graph_volume(system)[:, None, None]
                )
            return out

        if system.n_graphs != 1:
            raise ScopeError("Coulomb Ewald/PME/direct is not batched")
        q = self._atom_charges(system, params)
        if want == ("charges",):
            return {"charges": q}
        solver = self._solver_from(nbrs)
        want_energy = "energy" in want
        want_forces = "forces" in want
        want_stress = "stress" in want
        view, phi, dphi, is_half = solver.real_space_half(
            system,
            nbrs,
            self.kernel,
            params,
            with_derivative=want_forces or want_stress,
        )
        out = {}
        if "charges" in want:
            out["charges"] = q

        if isinstance(solver, PMESolver):
            lat_e, lattice_forces, lattice_virial = (
                solver.fixed_charge_lattice(
                    q,
                    system,
                    nbrs,
                    want_energy=want_energy,
                    want_forces=want_forces,
                    want_stress=want_stress,
                )
            )
            if want_energy:
                real_e = (1.0 if is_half else 0.5) * do(
                    "sum", view.gather_i(q) * view.gather_j(q) * phi
                )
                out["energy"] = do("reshape", self.ke * (real_e + lat_e), (1,))
        else:
            structure = None
            if want_energy:
                j_mv, _, structure = solver.operator(
                    view, phi, system, nbrs, is_half=is_half
                )
                energy = 0.5 * self.ke * do("sum", q * j_mv(q))
                out["energy"] = do("reshape", energy, (1,))
            if not (want_forces or want_stress):
                return out
            lattice_forces, lattice_virial = solver.lattice_derivatives(
                q,
                system,
                nbrs,
                want_forces=want_forces,
                want_stress=want_stress,
                structure=structure,
            )

        if not (want_forces or want_stress):
            return out
        pos_r = view.r > 0.0
        r_safe = do("where", pos_r, view.r, 1.0)
        coefficient = do(
            "where",
            pos_r,
            self.ke * view.gather_i(q) * view.gather_j(q) * dphi / r_safe,
            0.0,
        )
        forces, virial = _coul_half_forces_virial(
            view,
            coefficient,
            system,
            want_forces=want_forces,
            want_stress=want_stress,
            is_half=is_half,
        )
        if want_forces:
            if lattice_forces is not None:
                forces = forces + self.ke * lattice_forces
            out["forces"] = forces
        if want_stress:
            if lattice_virial is not None:
                virial = virial + self.ke * lattice_virial[None]
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out

    def charges(self, atoms: Atoms) -> np.ndarray:
        """Return the fixed atomic charges."""
        return self.evaluate(atoms, properties=("charges",))["charges"]
