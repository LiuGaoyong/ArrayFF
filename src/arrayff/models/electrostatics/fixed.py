"""Fixed-charge Coulomb potentials (direct, Ewald, Smooth PME, Wolf, DSF).

Reuses the existing :mod:`arrayff.models.electrostatics.solvers` for direct
summation, half-space Ewald and Smooth PME, and adds the purely short-ranged
Wolf (``coul/wolf``) and Damped Shifted Force (``coul/dsf``) forms.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics.kernels import KE, PointKernel
from arrayff.models.electrostatics.solvers import (
    CoulombSolver,
    DirectSolver,
    EwaldSolver,
    PMELattice,
    PMESolver,
)
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["Coulomb"]

_SOLVERS = ("auto", "direct", "ewald", "pme", "wolf", "dsf")
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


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

    # -- solver & neighbour handling -----------------------------------------
    def _is_short_range(self) -> bool:
        return isinstance(self.solver, str) and self.solver in ("wolf", "dsf")

    def _solver_for_atoms(self, atoms: Atoms) -> CoulombSolver:
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if pbc.any() and not pbc.all():
            raise NotImplementedError(
                f"{type(self).__name__} supports fully periodic or "
                f"non-periodic systems only; got pbc={pbc.tolist()}"
            )
        if pbc.all() and atoms.cell.rank != 3:
            raise ValueError("a periodic system needs a full 3D cell")
        if isinstance(self.solver, CoulombSolver):
            return self.solver
        if self.solver == "direct":
            return self._direct
        if self.solver == "ewald":
            return self._ewald
        if self.solver == "pme":
            return self._pme
        if pbc.all():
            if len(atoms) >= self.pme_threshold:
                return self._pme
            return self._ewald
        return self._direct

    def _solver_from(self, nbrs: Neighbors) -> CoulombSolver:
        if isinstance(self.solver, CoulombSolver):
            return self.solver
        if isinstance(nbrs.reciprocal, PMELattice):
            return self._pme
        return self._direct if nbrs.reciprocal is None else self._ewald

    def _all_pairs(self, atoms: Atoms) -> NeighborEdgeList:
        n = len(atoms)
        source, target = np.nonzero(~np.eye(n, dtype=bool))
        zeros = np.zeros(len(source), dtype=np.int64)
        table = NeighborEdgeList(
            source=source.astype(np.int64),
            target=target.astype(np.int64),
            shift_x=zeros,
            shift_y=zeros.copy(),
            shift_z=zeros.copy(),
        )
        return table.to_backend(self.backend, device=self.device)

    def _table(self, atoms: Atoms) -> Neighbors:
        if self._is_short_range():
            return super()._table(atoms)
        solver = self._solver_for_atoms(atoms)
        cutoff = solver.pair_cutoff(atoms, self.kernel)

        def build(radius: float) -> Neighbors:
            reciprocal = solver.prepare(atoms, self.kernel)
            if cutoff is None:
                pairs = self._all_pairs(atoms)
            else:
                pairs = NeighborEdgeList.from_ase(
                    atoms,
                    radius,
                    backend=self.backend,
                    builder=self.builder,
                    device=self.device,
                )
            if isinstance(reciprocal, PMELattice):
                reciprocal = PMELattice(
                    kvectors=self._to_backend(reciprocal.kvectors),
                    alpha=reciprocal.alpha,
                    mesh=reciprocal.mesh,
                    b_mod=self._to_backend(reciprocal.b_mod),
                    rfft_mult=self._to_backend(reciprocal.rfft_mult),
                )
            elif reciprocal is not None:
                reciprocal = type(reciprocal)(
                    kvectors=self._to_backend(reciprocal.kvectors),
                    alpha=reciprocal.alpha,
                )
            return Neighbors(pairs=pairs, reciprocal=reciprocal)

        return self._neighbors.get(
            atoms,
            np.inf if cutoff is None else cutoff,
            build,
            self._table_options() + (solver.name,),
        )

    def _batch_context(self, atoms_list: Sequence[Atoms]):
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
        missing = [
            int(z) for z in elements if int(z) not in self.element_charges
        ]
        if missing:
            raise KeyError(f"Missing Coulomb charges for Z={missing}")
        arr = np.array(
            [self.element_charges[int(z)] for z in elements], dtype=float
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
            energies, _, _, _ = self._short_range_terms(
                system, nbrs, params, with_derivatives=False
            )
            return graph_sum(energies, system)
        if system.n_graphs != 1:
            raise ScopeError("Coulomb Ewald/PME/direct is not batched")
        q = self._atom_charges(system, params)
        solver = self._solver_from(nbrs)
        view, phi, _ = solver.real_space(system, nbrs, self.kernel, params)
        j_mv, _, _ = solver.operator(view, phi, system, nbrs)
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
            energies, q, view, coeff = self._short_range_terms(
                system, nbrs, params, with_derivatives=with_deriv
            )
            out: dict[str, Any] = {}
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
        view, phi, dphi = solver.real_space(system, nbrs, self.kernel, params)
        j_mv, _, structure = solver.operator(view, phi, system, nbrs)
        out = {}
        if "energy" in want:
            energy = 0.5 * self.ke * do("sum", q * j_mv(q))
            out["energy"] = do("reshape", energy, (1,))
        if "charges" in want:
            out["charges"] = q
        want_forces = "forces" in want
        want_stress = "stress" in want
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
        lattice_forces, lattice_virial = solver.lattice_derivatives(
            q,
            system,
            nbrs,
            want_forces=want_forces,
            want_stress=want_stress,
            structure=structure,
        )
        if want_forces:
            forces = view.forces(coefficient)
            if lattice_forces is not None:
                forces = forces + self.ke * lattice_forces
            out["forces"] = forces
        if want_stress:
            virial = view.virial(coefficient, system)
            if lattice_virial is not None:
                virial = virial + self.ke * lattice_virial[None]
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out

    def charges(self, atoms: Atoms) -> np.ndarray:
        """Return the fixed atomic charges."""
        return self.evaluate(atoms, properties=("charges",))["charges"]
