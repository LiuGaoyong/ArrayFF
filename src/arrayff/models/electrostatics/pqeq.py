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
    """``K``, ``dK/dr`` and ``d²K/dr²`` of ``erf(beta r) / r``."""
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
        max_iter: int = 40,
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

    def _matrix(self, atoms: Atoms, displacement: np.ndarray) -> np.ndarray:
        """Coulomb matrix of the 2N core and shell sites, in units of ``ke``."""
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
        # The on-atom core–shell pair is added as K(r) - K(0) below.
        keep = np.ones(len(pairs), dtype=bool)
        intra = {i: n + i for i in range(n)}
        intra.update({n + i: i for i in range(n)})
        for edge, (src, dst) in enumerate(zip(pairs.source, pairs.target)):
            if intra.get(int(src)) == int(dst):
                keep[edge] = False
        if not np.all(keep):
            pairs = NeighborEdgeList(
                source=np.asarray(pairs.source)[keep],
                target=np.asarray(pairs.target)[keep],
                shift_x=np.asarray(pairs.shift_x)[keep],
                shift_y=np.asarray(pairs.shift_y)[keep],
                shift_z=np.asarray(pairs.shift_z)[keep],
            )
        nbrs = Neighbors(pairs=pairs, reciprocal=reciprocal)
        matrix = np.asarray(
            to_numpy(solver.matrix(system, nbrs, kernel, params)), dtype=float
        )
        params_atom = self._element_data(np.asarray(atoms.numbers))
        for i, alpha in enumerate(params_atom["alpha"][params_atom["species"]]):
            contact = 2.0 * _pair_beta(float(alpha), float(alpha)) / _SQRT_PI
            distance = float(np.linalg.norm(displacement[i]))
            value = _kernel_derivatives(
                _pair_beta(float(alpha), float(alpha)), distance
            )[0]
            matrix[i, n + i] += value - contact
            matrix[n + i, i] += value - contact
        return matrix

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

    def _shell_step(
        self,
        atoms: Atoms,
        displacement: np.ndarray,
        charges: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shell energy gradient and Hessian, per atom."""
        n = len(atoms)
        params = self._element_data(np.asarray(atoms.numbers))
        species = params["species"]
        alpha = params["alpha"][species]
        spring = params["spring"][species]
        zeta = params["Z"][species]
        core_q = charges + zeta
        shell_q = -zeta
        gradient = spring[:, None] * displacement
        hessian = np.zeros((n, 3, 3))
        for i in range(n):
            hessian[i] = spring[i] * np.eye(3)
        cores = np.asarray(atoms.positions, dtype=float)
        shells = cores + displacement
        positions = np.vstack([cores, shells])
        site_q = np.concatenate([core_q, shell_q])
        site_alpha = np.concatenate([alpha, alpha])
        periodic = bool(np.asarray(atoms.pbc).any())
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        for i in range(n):
            for site in range(2 * n):
                if site == n + i:
                    continue
                vector = shells[i] - positions[site]
                if periodic and site != i:
                    from ase.geometry import find_mic

                    vector, _ = find_mic(vector, cell, pbc)
                    vector = np.asarray(vector, dtype=float).reshape(3)
                distance = float(np.linalg.norm(vector))
                beta = _pair_beta(float(alpha[i]), float(site_alpha[site]))
                value, first, second = _kernel_derivatives(beta, distance)
                if site == i:
                    contact = 2.0 * beta / _SQRT_PI
                    value = value - contact
                coefficient = self.ke * shell_q[i] * site_q[site]
                self._accumulate(
                    gradient,
                    hessian,
                    i,
                    vector,
                    distance,
                    first,
                    second,
                    coefficient,
                )
        if self.field is not None:
            # E = -q r·E, so dE/dr_s = -q_shell E.
            gradient -= shell_q[:, None] * self.field
        return gradient, hessian

    @staticmethod
    def _accumulate(
        gradient, hessian, index, vector, distance, first, second, coefficient
    ) -> None:
        if distance < 1e-8:
            hessian[index] += coefficient * second * np.eye(3)
            return
        unit = vector / distance
        gradient[index] += coefficient * first * unit
        outer = np.outer(unit, unit)
        radial = second * outer
        angular = first / distance * (np.eye(3) - outer)
        hessian[index] += coefficient * (radial + angular)

    def relax(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(charges, shell displacements)`` at the joint minimum."""
        if self.field is not None and np.asarray(atoms.pbc).any():
            raise ValueError("an external field is only supported for clusters")
        displacement = np.zeros((len(atoms), 3))
        charges = np.zeros(len(atoms))
        for _ in range(self.max_iter):
            coulomb = self._matrix(atoms, displacement)
            charges = self._charges(atoms, displacement, coulomb)
            gradient, hessian = self._shell_step(atoms, displacement, charges)
            if float(np.max(np.abs(gradient))) < self.tol:
                break
            step = np.zeros_like(displacement)
            for i in range(len(atoms)):
                step[i] = np.linalg.solve(hessian[i], gradient[i])
            displacement = displacement - step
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
        """Envelope force on the cores (shell forces vanish at the minimum)."""
        n = len(atoms)
        params = self._element_data(np.asarray(atoms.numbers))
        species = params["species"]
        alpha = params["alpha"][species]
        spring = params["spring"][species]
        zeta = params["Z"][species]
        core_q = charges + zeta
        shell_q = -zeta
        forces = np.zeros((n, 3))
        # Spring pulls the core toward the shell: F = K_s u.
        forces += spring[:, None] * displacement
        cores = np.asarray(atoms.positions, dtype=float)
        shells = cores + displacement
        positions = np.vstack([cores, shells])
        site_q = np.concatenate([core_q, shell_q])
        site_alpha = np.concatenate([alpha, alpha])
        periodic = bool(np.asarray(atoms.pbc).any())
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        for i in range(n):
            for site in range(2 * n):
                if site == i:
                    continue
                vector = cores[i] - positions[site]
                own_shell = site == n + i
                if periodic and not own_shell:
                    from ase.geometry import find_mic

                    vector, _ = find_mic(vector, cell, pbc)
                    vector = np.asarray(vector, dtype=float).reshape(3)
                distance = float(np.linalg.norm(vector))
                if distance < 1e-12:
                    continue
                beta = _pair_beta(float(alpha[i]), float(site_alpha[site]))
                _value, first, _second = _kernel_derivatives(beta, distance)
                coefficient = self.ke * core_q[i] * site_q[site]
                forces[i] -= coefficient * first * vector / distance
        if self.field is not None:
            forces += core_q[:, None] * self.field
        return forces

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
