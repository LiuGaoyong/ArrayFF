"""Polarizable charge equilibration (PQEq).

Each atom is a Gaussian core of charge ``q + Z`` and a Gaussian shell of
charge ``-Z`` bound by ``1/2 K_s |r_s - r_c|^2`` (Naserifar et al., 2017;
Kwon et al., 2018).  Charges and shell positions are minimised together:
a charge solve alternates with a per-atom Newton step on the shell until
both are stationary.  Forces and stress use the envelope theorem at that
joint minimum.

The on-atom core–shell coupling is ``K(r) - K(0)``.  It vanishes when the
shell sits on the core, and the model then reduces to Gaussian QEq with the
same ``chi``, ``J`` and pair exponent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core import ad
from arrayff.core.dispatch import do, to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics.charges.base import per_element
from arrayff.models.electrostatics.kernels import KE, PairGaussianKernel
from arrayff.models.electrostatics.solvers import DirectSolver, EwaldSolver
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.cache import NeighborCache
from arrayff.neighbors.container import Neighbors

__all__ = ["PQEQ_PARAMETERS", "PQEq"]

#: ``(chi eV, J eV/e^2, R Angstrom, K_s eV/Angstrom^2, Z)``.
#: H, C, N, O follow the PQEq column of Naserifar et al., J. Phys. Chem. A
#: 121, 6580 (2017); Cu follows Kwon et al., J. Chem. Theory Comput. 14,
#: 1021 (2018).  ``lam`` in :class:`PQEq` is the universal scale in
#: ``alpha = lam / (2 R^2)``.
PQEQ_PARAMETERS: dict[int, tuple[float, float, float, float, float]] = {
    1: (2.385, 13.249, 0.354, 452.0, 1.0),
    6: (5.343, 10.126, 0.421, 380.0, 4.0),
    7: (6.899, 11.760, 0.358, 450.0, 5.0),
    8: (8.741, 13.364, 0.296, 520.0, 6.0),
    29: (4.200, 7.800, 0.615, 210.0, 1.0),
}

_SQRT_PI = float(np.sqrt(np.pi))


def _column(table: dict[int, float] | float, elements: np.ndarray, name: str):
    return np.asarray(per_element(table, elements, name), dtype=float)


def _pair_beta(alpha_i: float, alpha_j: float) -> float:
    return float(np.sqrt(alpha_i * alpha_j / (alpha_i + alpha_j)))


def _cg(
    matrix: np.ndarray,
    rhs: np.ndarray,
    diag: np.ndarray,
    guess: np.ndarray | None,
) -> np.ndarray:
    """Jacobi-preconditioned conjugate gradient."""
    solution = (
        np.zeros(len(rhs)) if guess is None else np.array(guess, dtype=float)
    )
    residual = rhs - matrix @ solution
    step = residual / diag
    direction = step.copy()
    rho = float(residual @ step)
    for _ in range(max(2 * len(rhs), 1)):
        if float(residual @ residual) < 1e-24:
            break
        curvature = matrix @ direction
        alpha = rho / float(direction @ curvature)
        solution = solution + alpha * direction
        residual = residual - alpha * curvature
        step = residual / diag
        rho_next = float(residual @ step)
        direction = step + (rho_next / rho) * direction
        rho = rho_next
    return solution


#: Number of ``(s, y)`` pairs kept by the shell L-BFGS.
_LBFGS_MEMORY = 8


def _lbfgs_direction(
    gradient: np.ndarray,
    stiffness: np.ndarray,
    history: list[tuple[np.ndarray, np.ndarray, float]],
) -> np.ndarray:
    """L-BFGS two-loop step ``H^-1 g`` with per-atom diagonal ``H0 = k I_3``.

    ``history`` holds ``(s, y, 1 / (s . y))`` pairs, oldest first.  With an
    empty history this is the preconditioned Newton step.
    """
    r = gradient.ravel().copy()
    alphas = []
    for s, y, rho in reversed(history):
        a = rho * float(s @ r)
        alphas.append(a)
        r -= a * y
    r = (r.reshape(-1, 3) / stiffness[:, None]).ravel()
    for (s, y, rho), a in zip(history, reversed(alphas), strict=True):
        b = rho * float(y @ r)
        r += (a - b) * s
    return r.reshape(gradient.shape)


def _kernel_derivatives(
    beta: float, distance: float
) -> tuple[float, float, float]:
    """``K``, ``dK/dr`` and ``d²K/dr²`` of ``erf(beta r) / r`` (scalar)."""
    if distance < 1e-8:
        contact = 2.0 * beta / _SQRT_PI
        second = -4.0 * beta**3 / (3.0 * _SQRT_PI)
        return contact, 0.0, second
    argument = beta * distance
    erf = math.erf(argument)
    gauss = 2.0 * beta / _SQRT_PI * float(np.exp(-(argument**2)))
    first = gauss / distance - erf / distance**2
    second = -2.0 * beta**2 * gauss - 2.0 * gauss / distance**2
    second += 2.0 * erf / distance**3
    return erf / distance, first, second


def _kernel_derivatives_array(
    beta: np.ndarray, distance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ``K``, ``dK/dr`` and ``d²K/dr²`` of ``erf(beta r) / r``.

    Per-atom array version of :func:`_kernel_derivatives`; ``distance < 1e-8``
    is handled with the same small-argument limit, via ``np.where`` so the
    division by zero never happens.
    """
    from scipy.special import erf as scipy_erf

    near = distance < 1e-8
    safe = np.where(near, 1.0, distance)
    argument = beta * safe
    erf = scipy_erf(argument)
    gauss = 2.0 * beta / _SQRT_PI * np.exp(-(argument**2))
    first = gauss / safe - erf / safe**2
    second = (
        -2.0 * beta**2 * gauss - 2.0 * gauss / safe**2 + 2.0 * erf / safe**3
    )
    contact = 2.0 * beta / _SQRT_PI
    value = np.where(near, contact, erf / safe)
    # The closed-form derivatives cancel catastrophically for a shell close
    # to its core (relative error ~1e-16 / (beta r)^2, i.e. order one at
    # r ~ 1e-8); below beta r = 0.05 the series of erf(x) / x is used.
    x2 = (beta * distance) ** 2
    d1 = np.zeros_like(x2)
    d2 = np.zeros_like(x2)
    for n, c in enumerate(_ERF_SERIES):
        if n == 0:
            continue
        d1 = d1 + c * 2 * n * x2 ** (n - 1)
        d2 = d2 + c * 2 * n * (2 * n - 1) * x2 ** (n - 1)
    series = x2 < 0.05**2
    first = np.where(series, contact * beta**2 * distance * d1, first)
    second = np.where(series, contact * beta**2 * d2, second)
    return value, first, second


#: ``erf(x) / x = 2 / sqrt(pi) sum_n c_n x^(2n)``; seven terms reach float64
#: rounding for ``x < 0.05``.
_ERF_SERIES = tuple(
    (-1) ** n / (math.factorial(n) * (2 * n + 1)) for n in range(7)
)


def _smooth_erf_over_r(beta: Any, squared: Any) -> Any:
    """``erf(beta r) / r`` of ``r = sqrt(squared)``, any backend.

    Below ``r = 1e-8`` the series ``2 beta / sqrt(pi) (1 - (beta r)^2 / 3)``
    replaces it; ``where`` keeps the masked branch finite so gradients stay
    defined at ``r = 0``.
    """
    near = squared < 1e-16
    distance = do("sqrt", do("where", near, squared * 0.0 + 1.0, squared))
    exact = do("scipy.special.erf", beta * distance) / distance
    series = 2.0 * beta / _SQRT_PI * (1.0 - beta**2 * squared / 3.0)
    return do("where", near, series, exact)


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
        ``"cg"`` (default) or ``"dense"`` for the charge solve.
    """

    name = "pqeq"
    supports_charges = True
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        produces_charges=True,
        batched=False,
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
        lam: float = 0.5,
        q_total: float = 0.0,
        field: tuple[float, float, float] | None = None,
        solver_method: str = "cg",
        tol: float = 1e-10,
        max_iter: int = 100,
        ewald_accuracy: float = 1e-8,
        ewald_cutoff: float = 8.0,
        site_skin: float = 0.5,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        jit: bool | None = None,
        method: str = "auto",
    ) -> None:
        if solver_method not in ("dense", "cg"):
            raise ValueError(
                f"solver_method must be 'dense' or 'cg', got {solver_method!r}"
            )
        if lam <= 0.0:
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
        )
        self._chi = chi
        self._J = J
        self._radius = radius
        self._spring = spring
        self._core_charge = charge
        self.lam = float(lam)
        self.q_total = float(q_total)
        self.field = None if field is None else np.asarray(field, dtype=float)
        self.solver_method = solver_method
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.ke = KE
        self._ewald = EwaldSolver(ewald_accuracy, ewald_cutoff)
        self._direct = DirectSolver()
        self._warm: np.ndarray | None = None
        self.shell_displacements = np.zeros((0, 3))
        self.site_skin = float(site_skin)
        # Cache of the 2N core/shell pair table (Verlet skin).  The table is
        # built to cutoff + site_skin and reused while no site moved more
        # than site_skin / 2, so a whole relax() usually builds it once;
        # _build_ghost drops the pairs beyond the cutoff, so the energy does
        # not depend on when the table was built.  ``site_skin=0`` reuses a
        # bitwise-identical geometry only.
        self._site_neighbors = NeighborCache(self.site_skin)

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
        periodic = bool(np.asarray(atoms.pbc).all())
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

        def values(override, column: int, name: str) -> np.ndarray:
            if override is None:
                missing = [
                    int(z) for z in unique if int(z) not in PQEQ_PARAMETERS
                ]
                if missing:
                    raise KeyError(
                        f"PQEq has no published parameters for Z={missing}; "
                        "pass them explicitly."
                    )
                table = {
                    int(z): PQEQ_PARAMETERS[int(z)][column] for z in unique
                }
                return _column(table, unique, name)
            return _column(override, unique, name)

        index = {int(z): i for i, z in enumerate(unique)}
        species = np.array([index[int(z)] for z in numbers])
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
            )
        return Neighbors(pairs=pairs, reciprocal=reciprocal)

    def _intra(
        self, atoms: Atoms, displacement: np.ndarray, nbrs: Neighbors
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Own core–shell kernel ``f(u)`` and its first two derivatives.

        ``f = K(u) - K(0)``.  In a periodic cell the Ewald reciprocal sum
        already contains ``erf(alpha u) / u`` for this pair, so it is
        subtracted to keep the total coupling at ``K(u) - K(0)``.

        Vectorized over atoms (no Python loop): the own-pair ``beta`` is
        ``_pair_beta(a, a) == sqrt(a / 2)``, so it is derived once for the
        whole array and the per-atom kernel derivatives are one batched call.
        """
        return self._intra_terms(atoms, displacement, nbrs.reciprocal)

    def _intra_terms(
        self, atoms: Atoms, displacement: np.ndarray, reciprocal: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`_intra` given the reciprocal lattice (or ``None``)."""
        data = self._element_data(np.asarray(atoms.numbers))
        alpha = data["alpha"][data["species"]]
        beta = np.sqrt(alpha / 2.0)
        distance = np.linalg.norm(displacement, axis=1)
        value, first, second = _kernel_derivatives_array(beta, distance)
        value = value - 2.0 * beta / _SQRT_PI
        if reciprocal is not None:
            ewald = np.full_like(beta, float(reciprocal.alpha))
            w, e1, e2 = _kernel_derivatives_array(ewald, distance)
            value, first, second = value - w, first - e1, second - e2
        return value, first, second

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
        if self._radius is None:
            radii = {int(z): PQEQ_PARAMETERS[int(z)][2] for z in numbers}
        elif isinstance(self._radius, dict):
            radii = {int(z): float(self._radius[int(z)]) for z in numbers}
        else:
            radii = {int(z): float(self._radius) for z in numbers}
        return PairGaussianKernel(radii, self.lam)

    def _equilibrate(self, matrix: np.ndarray, chi: np.ndarray) -> np.ndarray:
        n = matrix.shape[0]
        if self.solver_method == "dense":
            bordered = np.zeros((n + 1, n + 1))
            bordered[:n, :n] = matrix
            bordered[:n, n] = 1.0
            bordered[n, :n] = 1.0
            rhs = np.concatenate([-chi, [self.q_total]])
            return np.linalg.solve(bordered, rhs)[:n]
        diag = np.maximum(np.diag(matrix), 1e-12)
        ones = np.ones(n)
        guess = None
        if self._warm is not None and len(self._warm) == n:
            guess = self._warm
        response = _cg(matrix, -chi, diag, None if guess is None else guess)
        constraint = _cg(matrix, -ones, diag, None)
        scale = (response.sum() - self.q_total) / constraint.sum()
        charges = response - scale * constraint
        self._warm = charges.copy()
        return charges

    def _charges(
        self, atoms: Atoms, displacement: np.ndarray, coulomb: np.ndarray
    ) -> np.ndarray:
        n = len(atoms)
        params = self._element_data(np.asarray(atoms.numbers))
        species = params["species"]
        hardness = np.diag(params["hardness"][species])
        zeta = params["Z"][species]
        fixed = np.concatenate([zeta, -zeta])
        # chi_eff absorbs every Coulomb term that does not depend on q.
        shift = self.ke * coulomb[:n] @ fixed
        chi = params["chi"][species] + shift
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
        """What stays fixed while :meth:`relax` moves only the shells.

        The cores do not move, so the core-core Coulomb block, the charge
        matrix ``A = J + ke M_cc``, the constraint solve ``A^-1 1`` and the
        core reciprocal phases are computed once per relax.
        """
        n = len(atoms)
        data = self._element_data(np.asarray(atoms.numbers))
        species = data["species"]
        kernel, solver, kparams, cutoff, reciprocal = self._coulomb_setup(
            atoms
        )
        cores = np.asarray(atoms.positions, dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float)
        sites = np.concatenate([species, species])
        # pair_terms only reads ``reciprocal`` from its Neighbors argument.
        context = Neighbors(
            pairs=None,  # type: ignore[arg-type]
            reciprocal=reciprocal,
        )
        pairs, vectors, _ = self._site_pairs(
            atoms, np.vstack([cores, cores]), cutoff, solver.name
        )
        source = np.asarray(pairs.source)
        target = np.asarray(pairs.target)
        block = (source < n) & (target < n)
        coulomb = np.zeros((n, n))
        if np.any(block):
            distance = np.linalg.norm(vectors[block], axis=1)
            phi, _ = solver.pair_terms(
                distance,
                sites[source[block]],
                sites[target[block]],
                kernel,
                kparams,
                context,
            )
            np.add.at(coulomb, (source[block], target[block]), phi)
        frame: dict[str, Any] = {
            "atoms": atoms,
            "n": n,
            "species": species,
            "sites": sites,
            "kernel": kernel,
            "solver": solver,
            "kparams": kparams,
            "cutoff": cutoff,
            "context": context,
            "cores": cores,
            "zeta": data["Z"][species],
            "chi": data["chi"][species],
            "hardness": data["hardness"][species],
            "spring": data["spring"][species],
            "lattice": None,
        }
        if reciprocal is not None:
            alpha = float(reciprocal.alpha)
            k, _, weight = EwaldSolver._reciprocal(
                cell, np.asarray(reciprocal.kvectors, dtype=float), alpha
            )
            volume = abs(float(np.linalg.det(cell)))
            phase = cores @ k.T
            cos, sin = np.cos(phase), np.sin(phase)
            coulomb += (
                (cos * weight) @ cos.T + (sin * weight) @ sin.T
            ) / volume
            background = np.pi / (volume * alpha * alpha)
            self_term = 2.0 * alpha / _SQRT_PI
            coulomb -= background
            coulomb[np.diag_indices(n)] -= self_term
            frame["lattice"] = (
                k, weight, volume, cos, sin, background, self_term
            )
        frame["coulomb"] = coulomb
        matrix = np.diag(frame["hardness"]) + self.ke * coulomb
        frame["matrix"] = matrix
        ones = np.ones(n)
        if self.solver_method == "dense":
            from scipy.linalg import (
                LinAlgError,
                cho_factor,
                cho_solve,
                lu_factor,
                lu_solve,
            )

            try:
                c_fac = cho_factor(matrix)
                h_inv_1 = cho_solve(c_fac, ones)
                denom = float(h_inv_1.sum())

                def _solve_cho(chi: np.ndarray) -> np.ndarray:
                    y = cho_solve(c_fac, -chi)
                    scale = (float(y.sum()) - self.q_total) / denom
                    return y - scale * h_inv_1

                frame["solve"] = _solve_cho
            except LinAlgError:
                # Indefinite periodic cell: fall back to bordered LU.
                bordered = np.zeros((n + 1, n + 1))
                bordered[:n, :n] = matrix
                bordered[:n, n] = 1.0
                bordered[n, :n] = 1.0
                factor = lu_factor(bordered)
                frame["solve"] = lambda chi: lu_solve(
                    factor, np.concatenate([-chi, [self.q_total]])
                )[:n]
        else:
            diag = np.maximum(np.diag(matrix), 1e-12)
            frame["diag"] = diag
            frame["constraint"] = _cg(matrix, -ones, diag, None)
        return frame

    def _shell_pairs(
        self, frame: dict[str, Any], positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(source, target, vectors)`` of the filtered pairs with a shell.

        The same pairs, in the same order, as :meth:`_site_pairs` followed
        by keeping the rows that touch a shell.  The rows, their indices
        and their lattice offsets are kept in ``frame`` until the Verlet
        cache hands out another table, so a trial only forms the vectors
        and applies the cutoff.
        """
        atoms = frame["atoms"]
        n = frame["n"]
        cutoff = frame["cutoff"]
        rows = frame.get("shell_rows")
        if rows is not None and rows[4] is not None:
            diff = positions - rows[4]
            if (
                len(diff) == 0
                or float(np.einsum("ij,ij->i", diff, diff).max()) <= rows[5]
            ):
                _, source, target, offset, _, _ = rows
                vectors = positions[target] - positions[source] + offset
                if cutoff is not None and self.site_skin > 0.0:
                    keep = np.einsum("ij,ij->i", vectors, vectors) <= cutoff**2
                    if not keep.all():
                        return source[keep], target[keep], vectors[keep]
                return source, target, vectors
        pairs, _ = self._cached_site_pairs(
            atoms, positions, cutoff, frame["solver"].name
        )
        tag = (id(pairs), self._site_neighbors.version)
        if rows is None or rows[0] != tag:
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
            own = (partner[source] == target) & np.all(shift == 0, axis=1)
            touch = ((source >= n) | (target >= n)) & ~own
            offset = shift[touch] @ np.asarray(atoms.cell.array, dtype=float)
            ref_pos = (
                self._site_neighbors._positions
                if self.site_skin > 0.0
                and self._site_neighbors._positions is not None
                else None
            )
            limit2 = (0.5 * self.site_skin) ** 2
            rows = (tag, source[touch], target[touch], offset, ref_pos, limit2)
            frame["shell_rows"] = rows
        _, source, target, offset, _, _ = rows
        vectors = positions[target] - positions[source] + offset
        if cutoff is not None and self.site_skin > 0.0:
            keep = np.einsum("ij,ij->i", vectors, vectors) <= cutoff**2
            if not keep.all():
                return source[keep], target[keep], vectors[keep]
        return source, target, vectors

    def _relax_trial(
        self, frame: dict[str, Any], displacement: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """``(energy, charges, shell gradient, preconditioner)`` at ``u``.

        Same quantities as :meth:`_relaxed_energy` plus :meth:`_shell_step`,
        but only the pairs and reciprocal phases that involve a shell are
        evaluated, once, for both the energy and the gradient.
        """
        atoms = frame["atoms"]
        n = frame["n"]
        zeta = frame["zeta"]
        sites = frame["sites"]
        solver = frame["solver"]
        cores = frame["cores"]
        shells = cores + displacement
        positions = np.vstack([cores, shells])
        source, target, vectors = self._shell_pairs(frame, positions)
        distance = np.linalg.norm(vectors, axis=1)
        phi, dphi = solver.pair_terms(
            distance,
            sites[source],
            sites[target],
            frame["kernel"],
            frame["kparams"],
            frame["context"],
        )
        # v = M_cs Z and w = Z^T M_ss Z: the shell charges -Z are fixed.
        mixed = source < n
        v = np.bincount(
            source[mixed],
            weights=phi[mixed] * zeta[target[mixed] - n],
            minlength=n,
        )
        pair_ss = ~mixed & (target >= n)
        w = float(
            np.sum(
                zeta[source[pair_ss] - n]
                * zeta[target[pair_ss] - n]
                * phi[pair_ss]
            )
        )
        reciprocal = frame["context"].reciprocal
        value, first, second = self._intra_terms(
            atoms, displacement, reciprocal
        )
        v = v + value * zeta
        lattice = frame["lattice"]
        if lattice is not None:
            k, weight, volume, cos_c, sin_c, background, self_term = lattice
            phase = shells @ k.T
            cos_s, sin_s = np.cos(phase), np.sin(phase)
            shell_cos = zeta @ cos_s
            shell_sin = zeta @ sin_s
            total = float(zeta.sum())
            v = v + (
                cos_c @ (weight * shell_cos) + sin_c @ (weight * shell_sin)
            ) / volume
            v = v - background * total
            w += float(
                np.sum(weight * (shell_cos**2 + shell_sin**2)) / volume
            )
            w -= background * total**2 + self_term * float(zeta @ zeta)
        coulomb = frame["coulomb"]
        chi = frame["chi"] + self.ke * (coulomb @ zeta - v)
        if self.solver_method == "dense":
            charges = frame["solve"](chi)
        else:
            guess = None
            if self._warm is not None and len(self._warm) == n:
                guess = self._warm
            response = _cg(frame["matrix"], -chi, frame["diag"], guess)
            constraint = frame["constraint"]
            scale = (response.sum() - self.q_total) / constraint.sum()
            charges = response - scale * constraint
            self._warm = response.copy()
        core_q = charges + zeta
        energy = float(
            frame["chi"] @ charges + 0.5 * frame["hardness"] @ charges**2
        )
        energy += 0.5 * float(
            frame["spring"] @ np.sum(displacement**2, axis=1)
        )
        energy += 0.5 * self.ke * (
            float(core_q @ coulomb @ core_q) - 2.0 * float(core_q @ v) + w
        )
        if self.field is not None:
            energy -= float(core_q @ (cores @ self.field))
            energy += float(zeta @ (shells @ self.field))
        # Coulomb force on the shells at fixed charges.
        site_q = np.concatenate([core_q, -zeta])
        own_rows = source >= n
        coefficient = (
            self.ke
            * site_q[source[own_rows]]
            * site_q[target[own_rows]]
            * dphi[own_rows]
            / distance[own_rows]
        )
        weighted = coefficient[:, None] * vectors[own_rows]
        force = np.stack(
            [
                np.bincount(
                    source[own_rows] - n, weights=weighted[:, a], minlength=n
                )
                for a in range(3)
            ],
            axis=1,
        )
        if lattice is not None:
            k, weight, volume, cos_c, sin_c, _, _ = lattice
            total_cos = core_q @ cos_c - shell_cos
            total_sin = core_q @ sin_c - shell_sin
            term = -zeta[:, None] * (
                sin_s * total_cos[None, :] - cos_s * total_sin[None, :]
            )
            force = force + self.ke * ((term * weight[None, :]) @ k) / volume
        norm = np.linalg.norm(displacement, axis=1)
        safe = np.where(norm > 1e-12, norm, 1.0)
        unit = np.where(norm[:, None] > 1e-12, displacement / safe[:, None], 0)
        pair = self.ke * core_q * (-zeta)
        spring = frame["spring"]
        gradient = (
            -force
            + spring[:, None] * displacement
            + (pair * first)[:, None] * unit
        )
        if self.field is not None:
            gradient = gradient + zeta[:, None] * self.field
        stiffness = np.maximum(spring + pair * second, 0.1 * spring)
        return energy, charges, gradient, stiffness

    def relax(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(charges, shell displacements)`` at the joint minimum.

        Each iteration solves the charges at fixed shells, then takes an
        L-BFGS step on the shells with a backtracking line search on the
        charge-relaxed energy.  The per-atom spring plus own-pair curvature
        is the initial inverse Hessian; L-BFGS adds the charge response
        (the Schur complement of the charge block), which the per-atom
        preconditioner misses and which made plain preconditioned Newton
        converge only linearly.
        """
        if self.field is not None and np.asarray(atoms.pbc).any():
            raise ValueError("an external field is only supported for clusters")
        displacement = np.zeros((len(atoms), 3))
        frame = self._relax_frame(atoms)
        energy, charges, gradient, hessian = self._relax_trial(
            frame, displacement
        )
        history: list[tuple[np.ndarray, np.ndarray, float]] = []
        self.iterations = 0
        for _ in range(self.max_iter):
            if float(np.max(np.abs(gradient))) < self.tol:
                break
            step = _lbfgs_direction(gradient, hessian, history)
            slope = -float(np.sum(gradient * step))
            if slope >= 0.0:  # not a descent direction: restart
                history.clear()
                step = _lbfgs_direction(gradient, hessian, history)
                slope = -float(np.sum(gradient * step))
            # Below this the energy change is lost in float64 rounding and
            # the Armijo test is meaningless; accept a smaller gradient.
            resolvable = -slope > 1e-12 * max(1.0, abs(energy))
            norm = float(np.linalg.norm(gradient))
            scale = 1.0
            for _ in range(30):
                trial = displacement - scale * step
                (
                    trial_energy,
                    trial_charges,
                    trial_gradient,
                    trial_hessian,
                ) = self._relax_trial(frame, trial)
                if resolvable:
                    if trial_energy <= energy + 1e-4 * scale * slope:
                        break
                elif float(np.linalg.norm(trial_gradient)) < norm:
                    break
                scale *= 0.5
            s = (trial - displacement).ravel()
            y = (trial_gradient - gradient).ravel()
            curvature = float(s @ y)
            scale_sy = float(np.linalg.norm(s) * np.linalg.norm(y))
            if curvature > 1e-16 * scale_sy:
                history.append((s, y, 1.0 / curvature))
                del history[:-_LBFGS_MEMORY]
            displacement, energy, charges = trial, trial_energy, trial_charges
            gradient, hessian = trial_gradient, trial_hessian
            self.iterations += 1
        else:
            raise RuntimeError(
                f"PQEq did not converge in {self.max_iter} iterations "
                f"(max |shell gradient| = {np.max(np.abs(gradient)):.3e})"
            )
        self.shell_displacements = displacement.copy()
        return charges, displacement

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

    def _core_forces(
        self,
        atoms: Atoms,
        charges: np.ndarray,
        displacement: np.ndarray,
    ) -> np.ndarray:
        """Envelope force on the cores (shell forces vanish at the minimum).

        The force with the shells relaxed is ``-dE/dr_core`` at fixed shell
        positions.  Subtracting the residual shell gradient gives the
        derivative at fixed displacement instead; both agree at the minimum,
        and the second form stays consistent with :meth:`_stress`.
        """
        shell_gradient, core_force, _ = self._gradients(
            atoms, displacement, charges
        )
        return core_force - shell_gradient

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
        periodic = bool(np.asarray(atoms.pbc).all())
        need_stress = want_stress and periodic
        if not want_forces and not need_stress:
            return None, (np.zeros((1, 3, 3)) if want_stress else None)
        system, nbrs, kernel, params, solver = self._ghost(atoms, displacement)
        sites = self._site_charges(atoms, charges)
        view, _phi, dphi = solver.real_space(system, nbrs, kernel, params)
        product = view.gather_i(sites) * view.gather_j(sites)
        coefficient = self.ke * product * dphi / view.r
        lattice_f, lattice_v = solver.lattice_derivatives(
            sites,
            system,
            nbrs,
            want_forces=want_forces,
            want_stress=need_stress,
        )
        n = len(atoms)
        forces: np.ndarray | None = None
        if want_forces:
            site_f = np.asarray(to_numpy(view.forces(coefficient)), dtype=float)
            if lattice_f is not None:
                site_f = site_f + self.ke * np.asarray(
                    to_numpy(lattice_f), dtype=float
                )
            forces = site_f[:n] + site_f[n:]
            if self.field is not None:
                forces = forces + charges[:, None] * self.field
        stress: np.ndarray | None = None
        if want_stress:
            if not periodic:
                stress = np.zeros((1, 3, 3))
            else:
                virial = np.asarray(
                    to_numpy(view.virial(coefficient, system))
                )[0]
                if lattice_v is not None:
                    virial = virial + self.ke * np.asarray(to_numpy(lattice_v))
                _value, first, _ = self._intra(atoms, displacement, nbrs)
                distance = np.linalg.norm(displacement, axis=1)
                safe = np.where(distance > 1e-12, distance, 1.0)
                pair = self.ke * sites[:n] * sites[n:] * first / safe
                own = np.where(distance > 1e-12, pair, 0.0)
                data = self._element_data(np.asarray(atoms.numbers))
                spring = data["spring"][data["species"]]
                weight = own + spring
                virial = virial + np.einsum(
                    "n,ni,nj->ij", weight, displacement, displacement
                )
                virial = 0.5 * (virial + virial.T)
                stress = (virial / float(atoms.get_volume())).reshape(1, 3, 3)
        return forces, stress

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
        if not np.asarray(atoms.pbc).all():
            return np.zeros((1, 3, 3))
        # Holding the displacement (not the Cartesian shell position) fixed
        # is the envelope derivative, the shell force being zero.
        cell = np.asarray(atoms.cell.array, dtype=float)
        volume = float(atoms.get_volume())
        step = 1e-5

        def strained(i: int, j: int, amount: float) -> float:
            scaled = atoms.copy()
            deform = np.eye(3)
            deform[i, j] += amount
            # Rows of ``cell`` are lattice vectors: r -> deform r.
            scaled.set_cell(cell @ deform.T, scale_atoms=True)
            # Displacements are Cartesian and scale with the cell.
            moved = displacement @ deform.T
            return self._energy_from(
                scaled, charges, moved, self._matrix(scaled, moved)
            )

        # Central differences: the one-sided form was only accurate to
        # ~1e-6 eV/A^3, short of the autodiff stress.
        stress = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                high = strained(i, j, step)
                low = strained(i, j, -step)
                stress[i, j] = (high - low) / (2.0 * step) / volume
        return stress.reshape(1, 3, 3)

    def clear_cache(self) -> None:
        """Drop the base model's cache and the 2N-site pair-table cache."""
        super().clear_cache()
        self._site_neighbors.clear()
        self._ghost_memo = None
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
        return system, self._site_table(atoms, displacement), params

    def _batch_context(self, atoms_list: Sequence[Atoms]):
        raise ScopeError("PQEq evaluates one structure at a time")

    def _own_coupling(self, system: System, nbrs: Neighbors, params) -> Any:
        """Backend version of the ``f(|u|)`` returned by :meth:`_intra`."""
        alpha = params["alpha"][system.species]
        beta = do("sqrt", alpha / 2.0)
        squared = do("sum", params["displacement"] ** 2, axis=1)
        value = _smooth_erf_over_r(beta, squared) - 2.0 * beta / _SQRT_PI
        if nbrs.reciprocal is not None:
            ewald = beta * 0.0 + float(nbrs.reciprocal.alpha)
            value = value - _smooth_erf_over_r(ewald, squared)
        return value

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
            out["energy"] = self.total_energy(system, nbrs, params)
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
