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

from typing import Any

import math

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics.charges.base import per_element
from arrayff.models.electrostatics.kernels import KE, PairGaussianKernel
from arrayff.models.electrostatics.solvers import DirectSolver, EwaldSolver
from arrayff.neighbors._table import NeighborEdgeList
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
    second_contact = -4.0 * beta**3 / (3.0 * _SQRT_PI)
    value = np.where(near, contact, erf / safe)
    first = np.where(near, 0.0, first)
    second = np.where(near, second_contact, second)
    return value, first, second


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
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        jit: bool = False,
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

    def _element_data(self, numbers: np.ndarray) -> dict[str, np.ndarray]:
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
        shell keep the full kernel.
        """
        n = len(atoms)
        positions, numbers = self._sites(atoms, displacement)
        ghost = Atoms(
            numbers=numbers, positions=positions, cell=atoms.cell, pbc=atoms.pbc
        )
        periodic = bool(np.asarray(atoms.pbc).all())
        kernel = PairGaussianKernel(self._radius_table(atoms), self.lam)
        solver = self._ewald if periodic else self._direct
        system = System.from_atoms(ghost)
        params = {
            key: np.asarray(value)
            for key, value in kernel.element_parameters(system.elements).items()
        }
        cutoff = solver.pair_cutoff(ghost, kernel)
        reciprocal = solver.prepare(ghost, kernel)
        if cutoff is None:
            source, target = np.nonzero(~np.eye(2 * n, dtype=bool))
            zeros = np.zeros(len(source), dtype=np.int64)
            pairs = NeighborEdgeList(
                source=source.astype(np.int64),
                target=target.astype(np.int64),
                shift_x=zeros,
                shift_y=zeros.copy(),
                shift_z=zeros.copy(),
            )
        else:
            pairs = NeighborEdgeList.from_ase(ghost, cutoff)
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
        if np.any(own):
            keep = ~own
            pairs = NeighborEdgeList(
                source=source[keep],
                target=target[keep],
                shift_x=np.asarray(pairs.shift_x)[keep],
                shift_y=np.asarray(pairs.shift_y)[keep],
                shift_z=np.asarray(pairs.shift_z)[keep],
            )
        nbrs = Neighbors(pairs=pairs, reciprocal=reciprocal)
        return system, nbrs, kernel, params, solver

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
        data = self._element_data(np.asarray(atoms.numbers))
        alpha = data["alpha"][data["species"]]
        beta = np.sqrt(alpha / 2.0)
        distance = np.linalg.norm(displacement, axis=1)
        value, first, second = _kernel_derivatives_array(beta, distance)
        value = value - 2.0 * beta / _SQRT_PI
        if nbrs.reciprocal is not None:
            ewald = np.full_like(beta, float(nbrs.reciprocal.alpha))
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

    def _radius_table(self, atoms: Atoms) -> dict[int, float]:
        numbers = np.unique(np.asarray(atoms.numbers))
        if self._radius is None:
            return {int(z): PQEQ_PARAMETERS[int(z)][2] for z in numbers}
        if isinstance(self._radius, dict):
            return {int(z): float(self._radius[int(z)]) for z in numbers}
        return {int(z): float(self._radius) for z in numbers}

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

    def relax(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(charges, shell displacements)`` at the joint minimum.

        Each iteration solves the charges at fixed shells, then takes a
        preconditioned Newton step on the shells with a backtracking line
        search on the charge-relaxed energy.
        """
        if self.field is not None and np.asarray(atoms.pbc).any():
            raise ValueError("an external field is only supported for clusters")
        displacement = np.zeros((len(atoms), 3))
        energy, charges = self._relaxed_energy(atoms, displacement)
        gradient = np.zeros_like(displacement)
        self.iterations = 0
        for _ in range(self.max_iter):
            gradient, hessian = self._shell_step(atoms, displacement, charges)
            if float(np.max(np.abs(gradient))) < self.tol:
                break
            step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
            slope = -float(np.sum(gradient * step))
            # Below this the energy change is lost in float64 rounding and
            # the Armijo test is meaningless; take the full Newton step.
            resolvable = -slope > 1e-12 * max(1.0, abs(energy))
            scale = 1.0
            for _ in range(30):
                trial = displacement - scale * step
                trial_energy, trial_charges = self._relaxed_energy(
                    atoms, trial
                )
                if not resolvable:
                    break
                if trial_energy <= energy + 1e-4 * scale * slope:
                    break
                scale *= 0.5
            displacement, energy, charges = trial, trial_energy, trial_charges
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

    def _stress(
        self, atoms: Atoms, charges: np.ndarray, displacement: np.ndarray
    ) -> np.ndarray:
        if not np.asarray(atoms.pbc).all():
            return np.zeros((1, 3, 3))
        # Finite-difference strain at the relaxed shells.  The shell force is
        # zero, so holding the displacement (not the Cartesian shell position)
        # fixed is the envelope derivative.
        cell = np.asarray(atoms.cell.array, dtype=float)
        volume = float(atoms.get_volume())
        step = 1e-5
        stress = np.zeros((3, 3))
        base = self._energy_from(
            atoms, charges, displacement, self._matrix(atoms, displacement)
        )
        for i in range(3):
            for j in range(3):
                scaled = atoms.copy()
                deform = np.eye(3)
                deform[i, j] += step
                scaled.set_cell(deform @ cell, scale_atoms=True)
                # Displacements are Cartesian and scale with the cell.
                moved = displacement @ deform.T
                energy = self._energy_from(
                    scaled, charges, moved, self._matrix(scaled, moved)
                )
                stress[i, j] = (energy - base) / step / volume
        return stress.reshape(1, 3, 3)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        return self._element_data(elements)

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
        resolved = self.method if method is None else method
        if resolved == "finite-difference":
            return super().evaluate(
                atoms, properties=properties, method=resolved
            )
        charges, displacement = self.relax(atoms)
        coulomb = self._matrix(atoms, displacement)
        out: dict[str, Any] = {}
        if "energy" in properties or "stress" in properties:
            out["energy"] = self._energy_from(
                atoms, charges, displacement, coulomb
            )
        if "charges" in properties:
            out["charges"] = charges
        if "shell_displacements" in properties:
            out["shell_displacements"] = displacement
        if "forces" in properties:
            out["forces"] = self._core_forces(atoms, charges, displacement)
        if "stress" in properties:
            self._check_properties([atoms], ("stress",))
            out["stress"] = self._stress(atoms, charges, displacement)
        return out
