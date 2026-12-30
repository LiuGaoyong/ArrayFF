"""Polarizable charge equilibration (PQEq).

Each atom is a Gaussian core of charge ``q + Z`` and a Gaussian shell of
charge ``-Z`` bound by ``1/2 K_s |r_s - r_c|^2`` (Naserifar et al., 2017;
Kwon et al., 2018).  Charges and shell positions are minimised together:
a charge solve alternates with a per-atom Newton step on the shell until
both are stationary.  Forces and stress use the envelope theorem at that
joint minimum.

The intra-atom core–shell interaction is purely harmonic
(``1/2 K_s |r_s - r_c|^2``), with Gaussian Coulomb terms summed strictly over
distinct atoms (``i != j``) per Naserifar et al. (2017).  When ``K_s -> inf``
the shell collapses onto the core and the model reduces to Gaussian QEq.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core import ad
from arrayff.core.dispatch import do, to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics._pqeq_relax import (
    _cg,
    _column,
    _kernel_derivatives,
    _kernel_derivatives_array,
    _pair_beta,
    _smooth_erf_over_r,
    build_relax_frame,
    forces_and_stress,
    relax_shells,
    relax_trial,
    shell_pairs,
    strain_difference,
)
from arrayff.models.electrostatics._pqeq_universal import (
    PQEQ_UNIVERSAL_LAM,
    PQEQ_UNIVERSAL_PARAMETERS,
)
from arrayff.models.electrostatics.kernels import KE, PairGaussianKernel
from arrayff.models.electrostatics.solvers import DirectSolver, EwaldSolver
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.cache import NeighborCache
from arrayff.neighbors.container import Neighbors

__all__ = [
    "PQEQ_PARAMETERS",
    "PQEQ_UNIVERSAL_LAM",
    "PQEQ_UNIVERSAL_PARAMETERS",
    "PQEq",
]

# Keep re-exported private helpers referenced by tests.
_ = (_kernel_derivatives, _pair_beta)

#: ``(chi eV, J eV/e^2, R Angstrom, K_s eV/Angstrom^2, Z)``.
#: Built-in prototype parameters (see Naserifar et al., J. Chem. Phys. 146,
#: 124117 (2017) and Kwon et al., J. Phys. Chem. A 122, 9350 (2018); prefer
#: ``preset="universal"`` or explicit parameters for production work).
PQEQ_PARAMETERS: dict[int, tuple[float, float, float, float, float]] = {
    1: (2.385, 13.249, 0.354, 452.0, 1.0),
    6: (5.343, 10.126, 0.421, 380.0, 4.0),
    7: (6.899, 11.760, 0.358, 450.0, 5.0),
    8: (8.741, 13.364, 0.296, 520.0, 6.0),
    29: (4.200, 7.800, 0.615, 210.0, 1.0),
}


def _has_active_grad_or_tracer(value: Any) -> bool:
    """Return True if ``value`` requires grad or is a JAX/autograd tracer."""
    if getattr(value, "requires_grad", False):
        return True
    tname = type(value).__name__
    return "Tracer" in tname or "ArrayBox" in tname


def _cached_energy_array(
    model: Any, params: Any, system: System
) -> Any | None:
    """Return cached relaxed energy on backend when no grad/tracer active."""
    cached_e = params.get("_relaxed_energy")
    if cached_e is None:
        return None
    if _has_active_grad_or_tracer(system.positions):
        return None
    if any(_has_active_grad_or_tracer(v) for v in params.values()):
        return None
    return model._to_backend(np.array([float(cached_e)], dtype=np.float64))


class PQEq(Potential[dict[str, Any]]):
    """Core–shell PQEq.

    Parameters
    ----------
    chi, J, radius, spring, charge:
        Per-element parameters.  Omit them to use :data:`PQEQ_PARAMETERS`
        (every element in the structure must be in that table).
    lam:
        Universal factor in ``alpha = lam / (2 R^2)``.
    field:
        Uniform external field (eV / (e Angstrom)), used by the induced-dipole
        response.  Periodic cells reject it.
    solver_method:
        ``"auto"`` (default, uses cached Cholesky factorisation of the dense
        core matrix), ``"dense"`` or ``"cg"`` for the charge solve.
    """

    name = "pqeq"
    supports_charges = True
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        produces_charges=True,
        batched=False,
        exact_second_derivatives=False,
    )
    _auto_jit = False

    def __init__(
        self,
        chi: float | dict[int, float] | None = None,
        J: float | dict[int, float] | None = None,
        radius: float | dict[int, float] | None = None,
        spring: float | dict[int, float] | None = None,
        charge: float | dict[int, float] | None = None,
        *,
        preset: str = "default",
        lam: float | None = None,
        q_total: float = 0.0,
        field: tuple[float, float, float] | None = None,
        solver_method: str = "auto",
        tol: float = 1e-10,
        max_iter: int = 100,
        ewald_accuracy: float = 1e-10,
        ewald_cutoff: float = 8.0,
        site_skin: float = 0.5,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if solver_method not in ("auto", "dense", "cg"):
            raise ValueError(
                "solver_method must be 'auto', 'dense' or 'cg', got "
                f"{solver_method!r}"
            )
        if preset not in ("default", "universal"):
            raise ValueError(
                f"preset must be 'default' or 'universal', got {preset!r}"
            )
        resolved_lam = (
            (PQEQ_UNIVERSAL_LAM if preset == "universal" else 0.5)
            if lam is None
            else float(lam)
        )
        if resolved_lam <= 0.0:
            raise ValueError("lam must be positive")
        super().__init__(
            ewald_cutoff,
            backend=backend,
            dtype=dtype,
            device=device,
            skin=0.0,
            jit=jit,
            method=method,
            layout="edges",
            element_map=element_map,
        )
        self.preset = preset
        self._preset_table = (
            PQEQ_UNIVERSAL_PARAMETERS
            if preset == "universal"
            else PQEQ_PARAMETERS
        )
        self._chi = chi
        self._J = J
        self._radius = radius
        self._spring = spring
        self._core_charge = charge
        self.lam = resolved_lam
        self.q_total = float(q_total)
        self.field = None if field is None else np.asarray(field, dtype=float)
        self.solver_method = solver_method
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.ke = KE
        self._ewald = EwaldSolver(ewald_accuracy, ewald_cutoff)
        self._direct = DirectSolver()
        self._warm: np.ndarray | None = None
        self._warm_cores: np.ndarray | None = None
        self._warm_numbers: np.ndarray | None = None
        self._warm_cell: np.ndarray | None = None
        self._warm_pbc: np.ndarray | None = None
        self._last_relaxed_energy: float | None = None
        self.shell_displacements = np.zeros((0, 3))
        self.site_skin = float(site_skin)
        # Cache of the N-site core pair table and 2N core/shell pair table
        # (Verlet skin).  The table is built to cutoff + site_skin and reused
        # while no site moved more than site_skin / 2, so a whole relax() or
        # optimization trajectory builds each table once.
        self._core_neighbors = NeighborCache(self.site_skin)
        self._site_neighbors = NeighborCache(self.site_skin)
        self._shell_rows_cache: dict[bool, tuple[Any, ...]] = {}

    def _invalidate(self) -> None:
        """Forget the per-element tables (call after changing parameters)."""
        self._element_cache = {}
        self._ghost_memo = None
        self._setup_cache = None

    def _coulomb_setup(self, atoms: Atoms) -> tuple[Any, ...]:
        """``(kernel, solver, kernel params, pair cutoff, reciprocal)``.

        Depends on the cell, the periodicity and the element radii only, so
        it is kept until the geometry key changes or :meth:`_invalidate`
        runs (after a parameter change).  ``ewald_setup`` used to run twice
        for every 2N-site table.
        """
        numbers = np.unique(np.asarray(atoms.numbers))
        key = (
            numbers.tobytes(),
            np.asarray(atoms.cell.array, dtype=float).tobytes(),
            np.asarray(atoms.pbc, dtype=bool).tobytes(),
        )
        cached = getattr(self, "_setup_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if pbc.any() and not pbc.all():
            raise NotImplementedError(
                "PQEq supports fully periodic or non-periodic systems only; "
                f"got pbc={pbc.tolist()}"
            )
        periodic = bool(pbc.all())
        kernel = self._kernel(numbers)
        solver = self._ewald if periodic else self._direct
        params = {
            name: np.asarray(value)
            for name, value in kernel.element_parameters(numbers).items()
        }
        cutoff = solver.pair_cutoff(atoms, kernel)
        reciprocal = solver.prepare(atoms, kernel)
        setup = (kernel, solver, params, cutoff, reciprocal)
        self._setup_cache = (key, setup)
        return setup

    def _element_data(self, numbers: np.ndarray) -> dict[str, np.ndarray]:
        numbers = np.asarray(numbers)
        cache = getattr(self, "_element_cache", None)
        if cache is None:
            cache = self._element_cache = {}
        key = numbers.tobytes()
        cached = cache.get(key)
        if cached is None:
            cached = cache[key] = self._element_tables(numbers)
        return cached

    def _element_tables(self, numbers: np.ndarray) -> dict[str, np.ndarray]:
        unique = np.unique(numbers)
        mapped = self._map_elements(unique)

        def values(override, column: int, name: str) -> np.ndarray:
            if override is None:
                missing = [
                    int(z)
                    for z in mapped
                    if int(z) not in self._preset_table
                ]
                if missing:
                    raise KeyError(
                        f"PQEq (preset={self.preset!r}) has no published "
                        f"parameters for Z={missing}; pass them explicitly or "
                        "use preset='universal'."
                    )
                table = {
                    int(z): self._preset_table[int(z)][column] for z in mapped
                }
                return _column(table, mapped, name)
            return _column(override, mapped, name)

        index = {int(z): i for i, z in enumerate(unique)}
        species = np.array([index[int(z)] for z in numbers], dtype=np.int64)
        alpha = self.lam / (
            2.0 * values(self._radius, 2, "PQEq R") ** 2
        )
        return {
            "species": species,
            "chi": values(self._chi, 0, "PQEq chi"),
            "hardness": values(self._J, 1, "PQEq J"),
            "alpha": alpha,
            "spring": values(self._spring, 3, "PQEq K_s"),
            "Z": values(self._core_charge, 4, "PQEq Z"),
        }

    def _sites(
        self, atoms: Atoms, displacement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        cores = np.asarray(atoms.positions, dtype=float)
        shells = cores + displacement
        positions = np.vstack([cores, shells])
        numbers = np.concatenate([atoms.numbers, atoms.numbers])
        return positions, numbers

    def _ghost(self, atoms: Atoms, displacement: np.ndarray):
        """The 2N core and shell sites as a system for the Coulomb solver.

        The minimum-image pair of an atom's own core and shell is removed;
        :meth:`_intra` adds its coupling back.  Periodic images of the own
        shell keep the full kernel.  The last result is reused for a
        bitwise-identical geometry: one ``relax()`` trial asks for it from
        both the charge solve and the shell gradient.
        """
        key = (
            np.asarray(atoms.numbers).tobytes(),
            np.asarray(atoms.positions, dtype=float).tobytes(),
            np.asarray(atoms.cell.array, dtype=float).tobytes(),
            np.asarray(atoms.pbc).tobytes(),
            np.asarray(displacement, dtype=float).tobytes(),
        )
        memo = getattr(self, "_ghost_memo", None)
        if memo is not None and memo[0] == key:
            return memo[1]
        result = self._build_ghost(atoms, displacement)
        self._ghost_memo = (key, result)
        return result

    def _build_ghost(self, atoms: Atoms, displacement: np.ndarray):
        positions, _ = self._sites(atoms, displacement)
        kernel, solver, params, cutoff, reciprocal = self._coulomb_setup(atoms)
        pairs, _, ghost = self._site_pairs(
            atoms, positions, cutoff, solver.name
        )
        system = System.from_atoms(ghost)
        nbrs = Neighbors(pairs=pairs, reciprocal=reciprocal)
        return system, nbrs, kernel, params, solver

    def _site_pairs(
        self,
        atoms: Atoms,
        positions: np.ndarray,
        cutoff: float | None,
        solver_name: str,
    ) -> tuple[NeighborEdgeList, np.ndarray, Atoms]:
        """Filtered 2N-site pair table, its pair vectors and the site atoms.

        The table comes from the Verlet cache; the own core-shell pair of
        every atom (zero shift) and, with a skin, the pairs beyond the
        cutoff are removed.
        """
        n = len(atoms)
        pairs, ghost = self._cached_site_pairs(
            atoms, positions, cutoff, solver_name
        )
        source = np.asarray(pairs.source)
        target = np.asarray(pairs.target)
        shift = np.stack(
            [
                np.asarray(pairs.shift_x),
                np.asarray(pairs.shift_y),
                np.asarray(pairs.shift_z),
            ],
            axis=1,
        )
        partner = np.concatenate([np.arange(n) + n, np.arange(n)])
        drop = (partner[source] == target) & np.all(shift == 0, axis=1)
        vectors = (
            positions[target]
            - positions[source]
            + shift @ np.asarray(atoms.cell.array, dtype=float)
        )
        if cutoff is not None and self.site_skin > 0.0:
            # The cached table reaches cutoff + skin; pairs beyond the cutoff
            # would make the energy depend on when the table was built.
            drop |= np.einsum("ij,ij->i", vectors, vectors) > cutoff**2
        if np.any(drop):
            keep = ~drop
            pairs = NeighborEdgeList(
                source=source[keep],
                target=target[keep],
                shift_x=np.asarray(pairs.shift_x)[keep],
                shift_y=np.asarray(pairs.shift_y)[keep],
                shift_z=np.asarray(pairs.shift_z)[keep],
            )
            vectors = vectors[keep]
        return pairs, vectors, ghost

    def _cached_site_pairs(
        self,
        atoms: Atoms,
        positions: np.ndarray,
        cutoff: float | None,
        solver_name: str,
    ) -> tuple[NeighborEdgeList, Atoms]:
        """Unfiltered 2N-site table from the Verlet cache, and the sites."""
        n = len(atoms)
        numbers = np.asarray(atoms.numbers)
        ghost = Atoms(
            numbers=np.concatenate([numbers, numbers]),
            positions=positions,
            cell=atoms.cell,
            pbc=atoms.pbc,
        )

        def build(radius: float) -> NeighborEdgeList:
            if cutoff is None:
                source, target = np.nonzero(~np.eye(2 * n, dtype=bool))
                zeros = np.zeros(len(source), dtype=np.int64)
                return NeighborEdgeList(
                    source=source.astype(np.int64),
                    target=target.astype(np.int64),
                    shift_x=zeros,
                    shift_y=zeros.copy(),
                    shift_z=zeros.copy(),
                )
            return NeighborEdgeList.from_ase(ghost, radius)

        # Cache key: geometry (cell/pbc/2n) plus the cutoff and solver name;
        # the cutoff only depends on the (fixed) element radii, not on the
        # displacement, so repeated calls with the same shell positions hit
        # the cache exactly (skin=0.0 default) instead of rebuilding.
        pairs = self._site_neighbors.get(
            ghost,
            np.inf if cutoff is None else cutoff,
            build,
            (solver_name,),
        )
        return pairs, ghost

    def _site_table(self, atoms: Atoms, displacement: np.ndarray) -> Neighbors:
        """The 2N-site pair table of :meth:`_ghost`, moved to the backend.

        Only integer indices/shifts and the reciprocal indices move; the
        positions and cell enter :meth:`total_energy` from ``system``, so
        the energy stays differentiable in them.
        """
        _, nbrs, _, _, _ = self._ghost(atoms, displacement)
        pairs = nbrs.pairs.to_backend(self.backend, device=self.device)
        reciprocal = nbrs.reciprocal
        if reciprocal is not None:
            reciprocal = type(reciprocal)(
                kvectors=self._to_backend(reciprocal.kvectors),
                alpha=reciprocal.alpha,
                cutoff=reciprocal.cutoff,
            )
        return Neighbors(pairs=pairs, reciprocal=reciprocal)

    def _intra(
        self, atoms: Atoms, displacement: np.ndarray, nbrs: Neighbors
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Own core–shell Ewald correction ``f(u)`` and its derivatives.

        Per Naserifar et al. (J. Chem. Phys. 146, 124117, 2017), there is no
        intra-atom Gaussian Coulomb coupling (only the harmonic spring).  In a
        periodic cell the Ewald reciprocal sum still includes
        ``erf(alpha_ew u) / u`` for the own core–shell pair, so it is
        subtracted here; for clusters all three terms are identically zero.
        """
        return self._intra_terms(atoms, displacement, nbrs.reciprocal)

    def _intra_terms(
        self, atoms: Atoms, displacement: np.ndarray, reciprocal: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`_intra` given the reciprocal lattice (or ``None``)."""
        del atoms
        distance = np.linalg.norm(displacement, axis=1)
        if reciprocal is None:
            zeros = np.zeros_like(distance)
            return zeros, zeros, zeros
        ewald = np.full_like(distance, float(reciprocal.alpha))
        w, e1, e2 = _kernel_derivatives_array(ewald, distance)
        return -w, -e1, -e2

    def _matrix(self, atoms: Atoms, displacement: np.ndarray) -> np.ndarray:
        """Coulomb matrix of the 2N core and shell sites, in units of ``ke``."""
        n = len(atoms)
        system, nbrs, kernel, params, solver = self._ghost(atoms, displacement)
        matrix = np.asarray(
            to_numpy(solver.matrix(system, nbrs, kernel, params)), dtype=float
        )
        value, _, _ = self._intra(atoms, displacement, nbrs)
        index = np.arange(n)
        matrix[index, n + index] += value
        matrix[n + index, index] += value
        return matrix

    def _site_charges(self, atoms: Atoms, charges: np.ndarray) -> np.ndarray:
        data = self._element_data(np.asarray(atoms.numbers))
        zeta = data["Z"][data["species"]]
        return np.concatenate([charges + zeta, -zeta])

    def _site_forces(
        self, atoms: Atoms, displacement: np.ndarray, charges: np.ndarray
    ) -> tuple[np.ndarray, Neighbors]:
        """Coulomb force on every site at fixed charges (own pair excluded).

        Uses the solver's own real-space and lattice derivatives, so the
        force is the exact gradient of the energy built by :meth:`_matrix`.
        """
        system, nbrs, kernel, params, solver = self._ghost(atoms, displacement)
        sites = self._site_charges(atoms, charges)
        view, _phi, dphi = solver.real_space(system, nbrs, kernel, params)
        product = view.gather_i(sites) * view.gather_j(sites)
        coefficient = self.ke * product * dphi / view.r
        forces = np.asarray(to_numpy(view.forces(coefficient)), dtype=float)
        lattice, _ = solver.lattice_derivatives(
            sites, system, nbrs, want_forces=True, want_stress=False
        )
        if lattice is not None:
            forces = forces + self.ke * np.asarray(to_numpy(lattice))
        return forces, nbrs

    def _kernel(self, numbers: np.ndarray) -> PairGaussianKernel:
        numbers = np.unique(numbers)
        mapped = self._map_elements(numbers)
        if self._radius is None:
            missing = [
                int(mz) for mz in mapped if int(mz) not in self._preset_table
            ]
            if missing:
                raise KeyError(
                    f"PQEq (preset={self.preset!r}) has no published "
                    f"parameters for Z={missing}; pass them explicitly or "
                    "use preset='universal'."
                )
            radii = {
                int(z): self._preset_table[int(mz)][2]
                for z, mz in zip(numbers, mapped, strict=True)
            }
        elif isinstance(self._radius, dict):
            radii = {
                int(z): float(self._radius[int(mz)])
                for z, mz in zip(numbers, mapped, strict=True)
            }
        else:
            radii = {int(z): float(self._radius) for z in numbers}
        return PairGaussianKernel(radii, self.lam)

    def _equilibrate(self, matrix: np.ndarray, chi: np.ndarray) -> np.ndarray:
        n = matrix.shape[0]
        if n == 0:
            return np.zeros(0, dtype=float)
        if self.solver_method in ("auto", "dense"):
            bordered = np.zeros((n + 1, n + 1))
            bordered[:n, :n] = matrix
            bordered[:n, n] = 1.0
            bordered[n, :n] = 1.0
            rhs = np.concatenate([-chi, [self.q_total]])
            return np.linalg.solve(bordered, rhs)[:n]
        mean_diag = float(np.abs(np.diag(matrix)).mean())
        mean_all = float(matrix.mean())
        shift_r1 = max(0.0, (max(1.0, mean_diag) - n * mean_all) / n)
        shifted = matrix + shift_r1 if shift_r1 > 0.0 else matrix
        diag = np.maximum(np.diag(shifted), 1e-12)
        ones = np.ones(n)
        guess = None
        if self._warm is not None and len(self._warm) == n:
            guess = self._warm
        response = _cg(shifted, -chi, diag, None if guess is None else guess)
        constraint = _cg(shifted, -ones, diag, None)
        scale = (response.sum() - self.q_total) / constraint.sum()
        charges = response - scale * constraint
        self._warm = charges.copy()
        return charges

    def _charges(
        self, atoms: Atoms, displacement: np.ndarray, coulomb: np.ndarray
    ) -> np.ndarray:
        n = len(atoms)
        if n == 0:
            return np.zeros(0, dtype=float)
        params = self._element_data(np.asarray(atoms.numbers))
        species = params["species"]
        hardness = np.diag(params["hardness"][species])
        zeta = params["Z"][species]
        fixed = np.concatenate([zeta, -zeta])
        # chi_eff absorbs every Coulomb term that does not depend on q.
        shift = self.ke * coulomb[:n] @ fixed
        chi = params["chi"][species] + shift
        if self.field is not None:
            chi = chi - np.asarray(atoms.positions, dtype=float) @ self.field
        return self._equilibrate(hardness + self.ke * coulomb[:n, :n], chi)

    def _gradients(
        self,
        atoms: Atoms,
        displacement: np.ndarray,
        charges: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Energy gradients at fixed charges.

        Returns ``(dE/dr_shell, F_core, own-pair second derivative)``.  The
        Coulomb part comes from the solver's site forces, so it is the exact
        gradient of the energy assembled by :meth:`_matrix`; the own core-
        shell coupling, the spring and the field are added explicitly.
        """
        n = len(atoms)
        data = self._element_data(np.asarray(atoms.numbers))
        species = data["species"]
        spring = data["spring"][species]
        zeta = data["Z"][species]
        core_q = charges + zeta
        shell_q = -zeta
        sites, nbrs = self._site_forces(atoms, displacement, charges)
        _value, first, second = self._intra(atoms, displacement, nbrs)
        distance = np.linalg.norm(displacement, axis=1)
        safe = np.where(distance > 1e-12, distance, 1.0)
        unit = np.where(
            distance[:, None] > 1e-12, displacement / safe[:, None], 0.0
        )
        # Own pair energy ke q_c q_s f(|u|), u = r_shell - r_core.
        own = (self.ke * core_q * shell_q * first)[:, None] * unit
        shell_gradient = -sites[n:] + spring[:, None] * displacement + own
        core_force = sites[:n] + spring[:, None] * displacement + own
        if self.field is not None:
            # E_field = -q r . E.
            shell_gradient = shell_gradient - shell_q[:, None] * self.field
            core_force = core_force + core_q[:, None] * self.field
        curvature = self.ke * core_q * shell_q * second
        return shell_gradient, core_force, curvature

    def _shell_step(
        self,
        atoms: Atoms,
        displacement: np.ndarray,
        charges: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shell gradient and a per-atom 3x3 Newton preconditioner.

        The preconditioner is the spring plus the own core-shell curvature,
        the dominant (and positive) part of the shell Hessian.
        """
        data = self._element_data(np.asarray(atoms.numbers))
        spring = data["spring"][data["species"]]
        gradient, _, curvature = self._gradients(atoms, displacement, charges)
        stiffness = np.maximum(spring + curvature, 0.1 * spring)
        hessian = stiffness[:, None, None] * np.eye(3)[None]
        return gradient, hessian

    def _relaxed_energy(self, atoms: Atoms, displacement: np.ndarray):
        coulomb = self._matrix(atoms, displacement)
        charges = self._charges(atoms, displacement, coulomb)
        energy = self._energy_from(atoms, charges, displacement, coulomb)
        return energy, charges

    def _relax_frame(self, atoms: Atoms) -> dict[str, Any]:
        """What stays fixed while :meth:`relax` moves only the shells."""
        return build_relax_frame(self, atoms)

    def _shell_pairs(
        self, frame: dict[str, Any], positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(source, target, vectors)`` of the filtered pairs with a shell."""
        return shell_pairs(self, frame, positions)

    def _relax_trial(
        self, frame: dict[str, Any], displacement: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """``(energy, charges, shell gradient, preconditioner)`` at ``u``."""
        return relax_trial(self, frame, displacement)

    def relax(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(charges, shell displacements)`` at the joint minimum."""
        return relax_shells(self, atoms)

    def _energy_from(
        self,
        atoms: Atoms,
        charges: np.ndarray,
        displacement: np.ndarray,
        coulomb: np.ndarray,
    ) -> float:
        n = len(atoms)
        params = self._element_data(np.asarray(atoms.numbers))
        species = params["species"]
        zeta = params["Z"][species]
        site = np.concatenate([charges + zeta, -zeta])
        onsite = float(
            params["chi"][species] @ charges
            + 0.5 * params["hardness"][species] @ charges**2
        )
        spring = 0.5 * float(
            params["spring"][species] @ np.sum(displacement**2, axis=1)
        )
        coulomb_energy = 0.5 * self.ke * float(site @ coulomb @ site)
        field = 0.0
        if self.field is not None:
            shells = np.asarray(atoms.positions) + displacement
            field = -float(site[:n] @ (atoms.positions @ self.field))
            field -= float(site[n:] @ (shells @ self.field))
        return onsite + spring + coulomb_energy + field

    def _forces_and_stress(
        self,
        atoms: Atoms,
        charges: np.ndarray,
        displacement: np.ndarray,
        *,
        want_forces: bool,
        want_stress: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Fused closed-form envelope forces and stress."""
        return forces_and_stress(
            self,
            atoms,
            charges,
            displacement,
            want_forces=want_forces,
            want_stress=want_stress,
        )

    def _stress(
        self, atoms: Atoms, charges: np.ndarray, displacement: np.ndarray
    ) -> np.ndarray:
        """Closed-form stress at the relaxed charges and shells."""
        _, stress = self._forces_and_stress(
            atoms, charges, displacement, want_forces=False, want_stress=True
        )
        assert stress is not None
        return stress

    def _strain_difference(
        self, atoms: Atoms, charges: np.ndarray, displacement: np.ndarray
    ) -> np.ndarray:
        """Central-difference strain derivative (reference for the tests)."""
        return strain_difference(self, atoms, charges, displacement)

    def clear_neighbor_cache(self) -> None:
        """Drop cached neighbour tables while preserving compiled kernels."""
        super().clear_neighbor_cache()
        self._core_neighbors.clear()
        self._site_neighbors.clear()
        self._shell_rows_cache.clear()
        self._ghost_memo = None

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        """Drop the base model's cache and the 2N-site pair-table cache."""
        super().clear_cache(keep_compiled=keep_compiled)
        self._core_neighbors.clear()
        self._site_neighbors.clear()
        self._shell_rows_cache.clear()
        self._ghost_memo = None
        self._warm = None
        self._warm_cores = None
        self._warm_numbers = None
        self._warm_cell = None
        self._warm_pbc = None
        self._invalidate()

    # -- backend pipeline ------------------------------------------------------
    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        data = self._element_data(np.asarray(elements))
        return {
            name: self._to_backend(value)
            for name, value in data.items()
            if name != "species"
        }

    def _context(self, atoms: Atoms) -> tuple[System, Neighbors, Any]:
        """Relax in numpy, then hand ``q`` and ``u`` over as constants.

        By the envelope theorem the energy gradients with ``q`` and ``u``
        held fixed are the exact relaxed gradients, so detaching them keeps
        autodiff forces, stress and parameter gradients exact.
        """
        charges, displacement = self.relax(atoms)
        system = System.from_atoms(
            atoms, self.backend, dtype=self.dtype, device=self.device
        )
        params = dict(self.element_parameters(system.elements))
        params["charges"] = ad.stop_gradient(self._to_backend(charges))
        params["displacement"] = ad.stop_gradient(
            self._to_backend(displacement)
        )
        if self._last_relaxed_energy is not None:
            params["_relaxed_energy"] = self._last_relaxed_energy
        return system, self._site_table(atoms, displacement), params

    def _batch_context(self, atoms_list: Sequence[Atoms]):
        raise ScopeError("PQEq evaluates one structure at a time")

    def _own_coupling(self, system: System, nbrs: Neighbors, params) -> Any:
        """Backend version of the Ewald correction returned by ``_intra``."""
        squared = do("sum", params["displacement"] ** 2, axis=1)
        if nbrs.reciprocal is None:
            return squared * 0.0
        ewald = squared * 0.0 + float(nbrs.reciprocal.alpha)
        return -_smooth_erf_over_r(ewald, squared)

    def total_energy(
        self, system: System, nbrs: Neighbors, params: Any
    ) -> Any:
        if system.n_graphs != 1:
            raise ScopeError("PQEq is not batched")
        species = system.species
        charges = params["charges"]
        displacement = params["displacement"]
        zeta = params["Z"][species]
        core_q = charges + zeta
        shell_q = -zeta
        positions = system.positions
        shells = positions + displacement
        sites = system.replace(
            positions=do("concatenate", [positions, shells], axis=0),
            species=do("concatenate", [species, species], axis=0),
        )
        solver = self._direct if nbrs.reciprocal is None else self._ewald
        kernel = self._kernel(system.elements)
        site_q = do("concatenate", [core_q, shell_q], axis=0)
        view, phi, _ = solver.real_space(sites, nbrs, kernel, params)
        jq = view.to_atoms(phi * view.gather_j(site_q))
        lattice_op = solver.lattice_operator(sites, nbrs)
        if lattice_op is not None:
            jq = jq + lattice_op[0](site_q)
        energy = 0.5 * self.ke * do("sum", site_q * jq)
        own = self._own_coupling(system, nbrs, params)
        energy = energy + self.ke * do("sum", core_q * shell_q * own)
        energy = energy + do(
            "sum",
            params["chi"][species] * charges
            + 0.5 * params["hardness"][species] * charges**2,
        )
        energy = energy + 0.5 * do(
            "sum",
            params["spring"][species] * do("sum", displacement**2, axis=1),
        )
        if self.field is not None:
            field = self._to_backend(self.field)
            energy = energy - do(
                "sum", core_q * do("matmul", positions, field)
            )
            energy = energy - do(
                "sum", shell_q * do("matmul", shells, field)
            )
        return do("reshape", energy, (1,))

    @staticmethod
    def _numpy_state(
        system: System, params: Any
    ) -> tuple[Atoms, np.ndarray, np.ndarray]:
        """``(atoms, q, u)`` in numpy for the envelope-force kernels."""
        species = np.asarray(to_numpy(system.species), dtype=np.int64)
        atoms = Atoms(
            numbers=np.asarray(system.elements)[species],
            positions=np.asarray(to_numpy(system.positions), dtype=float),
            cell=np.asarray(to_numpy(system.cell), dtype=float)[0],
            pbc=np.asarray(system.pbc)[0],
        )
        charges = np.asarray(to_numpy(params["charges"]), dtype=float)
        shells = np.asarray(to_numpy(params["displacement"]), dtype=float)
        return atoms, charges, shells

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: Any,
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        """Envelope-theorem forces and stress from the numpy kernels.

        The energy comes from :meth:`total_energy`, so it keeps the graph to
        the parameters; forces and stress are constants of the parameters.
        """
        out: dict[str, Any] = {}
        if "energy" in want:
            cached_e = _cached_energy_array(self, params, system)
            out["energy"] = (
                cached_e
                if cached_e is not None
                else self.total_energy(system, nbrs, params)
            )
        if "charges" in want:
            out["charges"] = params["charges"]
        if "forces" not in want and "stress" not in want:
            return out
        atoms, charges, displacement = self._numpy_state(system, params)
        forces, stress = self._forces_and_stress(
            atoms,
            charges,
            displacement,
            want_forces="forces" in want,
            want_stress="stress" in want,
        )
        if forces is not None:
            out["forces"] = self._to_backend(forces)
        if stress is not None:
            out["stress"] = self._to_backend(stress)
        return out

    # -- user API --------------------------------------------------------------
    def per_atom_energy(self, system, nbrs, params):
        raise ScopeError("PQEq does not provide per-atom energies")

    def charges(self, atoms: Atoms) -> np.ndarray:
        result = self.evaluate(atoms, properties=("charges",))
        return np.asarray(result["charges"])

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        """:meth:`Potential.evaluate` plus ``"shell_displacements"``."""
        props = tuple(properties)
        shells = "shell_displacements" in props
        rest = tuple(p for p in props if p != "shell_displacements")
        out = super().evaluate(
            atoms, properties=rest or ("energy",), method=method
        )
        if not rest:
            out = {}
        if shells:
            out["shell_displacements"] = self.shell_displacements.copy()
        return out
