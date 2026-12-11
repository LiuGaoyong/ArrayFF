"""Charge equilibration model assembled from a kernel, a solver and charges.

The charges minimise

    E(q) = sum_i (chi_i q_i + 1/2 h_i q_i^2) + 1/2 ke q^T J q

under ``sum(q) = q_total``, which is the extended linear system used by
DMFF's QEq solver::

    [ H  1 ] [q   ]   [ -chi ]
    [ 1T 0 ] [lam ] = [  Q   ]      H = diag(h) + ke J

Forces and stress at the equilibrium charges follow from the envelope
theorem (the charge response term vanishes at the minimum), so the analytic
path differentiates ``1/2 ke q^T J q`` at fixed charges.  Automatic
differentiation either detaches the charges (``response="frozen"``) or
differentiates through the linear solve (``"relaxed"``); both agree.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core import ad
from arrayff.core.dispatch import do, to_numpy
from arrayff.core.exceptions import AccuracyWarning, ScopeError
from arrayff.core.system import System, graph_volume
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics.charges.base import ChargeModel
from arrayff.models.electrostatics.kernels import KE, CoulombKernel
from arrayff.models.electrostatics.solvers import (
    CoulombSolver,
    DirectSolver,
    EwaldSolver,
    PMELattice,
    PMESolver,
)
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.container import Neighbors

__all__ = ["Electrostatics"]

_SOLVERS = ("auto", "direct", "ewald", "pme")
_SOLVER_METHODS = ("dense", "cg", "minres")


class Electrostatics(Potential[dict[str, Any]]):
    """Equilibrated charges and their electrostatic energy.

    Parameters
    ----------
    charges:
        The :class:`ChargeModel` (QEq, EEM, ...).
    kernel:
        The :class:`CoulombKernel` (point, Gaussian, shielded, ReaxFF).
    solver:
        ``"auto"`` (Ewald for periodic cells unless the kernel is tapered,
        direct summation otherwise), ``"direct"``, ``"ewald"`` or a
        :class:`CoulombSolver` instance.
    ewald_accuracy, ewald_cutoff:
        Accuracy and real-space cutoff of the Ewald solver.
        ke:
        Coulomb constant (eV Angstrom / e^2).
    solver_method:
        ``"dense"`` (default) factorises the bordered system.
        ``"cg"`` runs two Jacobi-preconditioned conjugate-gradient solves
        (the charge response and the constraint vector) and warm-starts
        them from the previous geometry.  PQEq and Monte Carlo use ``"cg"``.
    skin:
        Verlet skin of the real-space pair list; ``0`` (default) rebuilds
        whenever the positions change.
    """

    name = "electrostatics"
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
        charges: ChargeModel,
        kernel: CoulombKernel,
        *,
        solver: str | CoulombSolver = "auto",
        ewald_accuracy: float = 1e-6,
        ewald_cutoff: float = 10.0,
        pme_threshold: int = 512,
        pme_grid_spacing: float | None = None,
        ke: float = KE,
        solver_method: str = "dense",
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
        if solver_method not in _SOLVER_METHODS:
            raise ValueError(
                f"solver_method must be one of {_SOLVER_METHODS}, got "
                f"{solver_method!r}"
            )
        effective_jit = (
            False
            if jit is None and solver_method != "dense"
            else jit
        )
        super().__init__(
            ewald_cutoff,
            backend=backend,
            dtype=dtype,
            device=device,
            builder=builder,
            skin=skin,
            jit=effective_jit,
            method=method,
            layout="edges",
        )
        self.charge_model = charges
        self.kernel = kernel
        self.solver = solver
        self.ke = float(ke)
        self.solver_method = solver_method
        self.pme_threshold = int(pme_threshold)
        self._cg_warm: tuple[int, np.ndarray, np.ndarray] | None = None
        self._minres_warm: tuple[int, np.ndarray] | None = None
        self._ewald = EwaldSolver(ewald_accuracy, ewald_cutoff)
        self._pme = PMESolver(
            ewald_accuracy, ewald_cutoff, grid_spacing=pme_grid_spacing
        )
        self._direct = DirectSolver()
        self._warned_inexact = False

    # -- solver selection ----------------------------------------------------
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
        if pbc.all() and self.kernel.range is None:
            if len(atoms) >= self.pme_threshold and self.solver_method in (
                "minres",
                "cg",
            ):
                return self._pme
            return self._ewald
        return self._direct

    def _solver_from(self, nbrs: Neighbors) -> CoulombSolver:
        if isinstance(self.solver, CoulombSolver):
            return self.solver
        if isinstance(nbrs.reciprocal, PMELattice):
            return self._pme
        return self._direct if nbrs.reciprocal is None else self._ewald

    def _warn_inexact(self) -> None:
        if self._warned_inexact:
            return
        self._warned_inexact = True
        warnings.warn(
            f"{type(self.kernel).__name__} in a periodic cell truncates the "
            "slowly decaying kernel remainder of the Ewald sum, an "
            "approximation that can shift equilibrated energies noticeably; "
            "use the gaussian kernel for an exact Ewald sum.",
            AccuracyWarning,
            stacklevel=5,
        )

    # -- neighbour tables ----------------------------------------------------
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
        solver = self._solver_for_atoms(atoms)
        cutoff = solver.pair_cutoff(atoms, self.kernel)

        def build(radius: float) -> Neighbors:
            reciprocal = solver.prepare(atoms, self.kernel)
            if reciprocal is not None and not self.kernel.exact_ewald:
                self._warn_inexact()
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

    # -- parameters ----------------------------------------------------------
    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        data = dict(self.charge_model.element_parameters(elements))
        data.update(self.kernel.element_parameters(elements))
        return {name: self._to_backend(value) for name, value in data.items()}

    # -- kernels ---------------------------------------------------------------
    def per_atom_energy(self, system, nbrs, params):
        raise ScopeError(
            f"{type(self).__name__} does not provide per-atom energies"
        )

    def _hardness(self, coulomb: Any, system: System, params: Any) -> Any:
        hardness = params["hardness"][system.species]
        return self.ke * coulomb + do("diag", hardness)

    def _solve_with_mu(self, matrix: Any, chi: Any) -> tuple[Any, Any]:
        if self.solver_method == "cg":
            return self._solve_cg_with_mu(matrix, chi)
        if self.solver_method == "minres":
            return self._solve_minres_operator_with_mu(
                lambda v: matrix @ v, chi
            )
        return self._solve_dense_with_mu(matrix, chi)

    def _solve(self, matrix: Any, chi: Any) -> Any:
        return self._solve_with_mu(matrix, chi)[0]

    def _solve_dense_with_mu(self, matrix: Any, chi: Any) -> tuple[Any, Any]:
        n = matrix.shape[0]
        if (
            self.backend == "numpy"
            and type(matrix) is np.ndarray
            and type(chi) is np.ndarray
        ):
            from scipy.linalg import LinAlgError, cho_factor, cho_solve

            try:
                fac = cho_factor(matrix, check_finite=False)
                rhs_mat = np.column_stack((-chi, np.ones(n, dtype=chi.dtype)))
                sol = cho_solve(fac, rhs_mat, check_finite=False)
                y, z = sol[:, 0], sol[:, 1]
                lam = (y.sum() - self.charge_model.q_total) / z.sum()
                return y - lam * z, lam
            except LinAlgError:
                from scipy.linalg import solve as sym_solve

                bordered = np.zeros((n + 1, n + 1), dtype=matrix.dtype)
                bordered[:n, :n] = matrix
                bordered[:n, n] = 1.0
                bordered[n, :n] = 1.0
                rhs_b = np.empty(n + 1, dtype=chi.dtype)
                rhs_b[:n] = -chi
                rhs_b[n] = self.charge_model.q_total
                sol_b = sym_solve(
                    bordered, rhs_b, assume_a="sym", check_finite=False
                )
                return sol_b[:n], sol_b[n]
        elif self.backend == "torch" and not self._compiles:
            import torch

            if isinstance(matrix, torch.Tensor) and isinstance(
                chi, torch.Tensor
            ):
                chol, info = torch.linalg.cholesky_ex(matrix)
                if int(info.item()) == 0:
                    ones = torch.ones_like(chi)
                    rhs_mat = torch.stack((-chi, ones), dim=1)
                    sol = torch.cholesky_solve(rhs_mat, chol)
                    y, z = sol[:, 0], sol[:, 1]
                    lam = (y.sum() - self.charge_model.q_total) / z.sum()
                    return y - lam * z, lam
        top = do(
            "concatenate", [matrix, do("ones", (n, 1), like=matrix)], axis=1
        )
        bottom = do(
            "concatenate",
            [do("ones", (1, n), like=matrix), do("zeros", (1, 1), like=matrix)],
            axis=1,
        )
        augmented = do("concatenate", [top, bottom], axis=0)
        # Derive the constraint entry from ``chi`` so it inherits the
        # dtype/device (and the trace) of the inputs.
        total = do(
            "reshape", do("sum", chi * 0.0) + self.charge_model.q_total, (1,)
        )
        rhs = do("concatenate", [-chi, total], axis=0)
        sol = do("linalg.solve", augmented, rhs)
        return sol[:n], sol[n]

    def _solve_dense(self, matrix: Any, chi: Any) -> Any:
        return self._solve_dense_with_mu(matrix, chi)[0]

    def _cg_guess(self, n: int, like: Any) -> tuple[Any, Any]:
        """Warm start for the two CG solves (numpy only; a constant there)."""
        warm = self._cg_warm
        if warm is None or warm[0] != n or self.backend != "numpy":
            zero = do("zeros", (n,), like=like)
            return zero, zero
        return self._to_backend(warm[1]), self._to_backend(warm[2])

    def _cg(self, matvec: Any, rhs: Any, guess: Any, diag: Any) -> Any:
        """Jacobi-preconditioned conjugate gradient, ``H x = rhs``."""
        residual = rhs - matvec(guess)
        step = residual / diag
        direction = step
        rho = do("sum", residual * step)
        solution = guess
        limit = max(2 * int(rhs.shape[0]), 1)
        for _ in range(limit):
            squared = do("sum", residual * residual)
            if float(np.asarray(to_numpy(squared))) < 1e-24:
                break
            rho_val = float(np.asarray(to_numpy(rho)))
            if abs(rho_val) < 1e-30:
                break
            curvature = matvec(direction)
            denom = do("sum", direction * curvature)
            if abs(float(np.asarray(to_numpy(denom)))) < 1e-30:
                break
            alpha = rho / denom
            solution = solution + alpha * direction
            residual = residual - alpha * curvature
            step = residual / diag
            rho_next = do("sum", residual * step)
            direction = step + (rho_next / rho) * direction
            rho = rho_next
        return solution

    def _solve_cg_operator_with_mu(
        self, matvec: Any, diag: Any, chi: Any
    ) -> tuple[Any, Any]:
        """Two preconditioned matrix-free solves, then the charge constraint."""
        n = int(chi.shape[0])
        ones = do("ones", (n,), like=chi)
        guess_s, guess_t = self._cg_guess(n, chi)
        response = self._cg(matvec, -chi, guess_s, diag)
        constraint = self._cg(matvec, -ones, guess_t, diag)
        scale = (do("sum", response) - self.charge_model.q_total) / do(
            "sum", constraint
        )
        if self.backend == "numpy":
            self._cg_warm = (
                n,
                np.asarray(to_numpy(response), dtype=float).copy(),
                np.asarray(to_numpy(constraint), dtype=float).copy(),
            )
        return response - scale * constraint, -scale

    def _solve_cg_operator(
        self, matvec: Any, diag: Any, chi: Any
    ) -> Any:
        return self._solve_cg_operator_with_mu(matvec, diag, chi)[0]

    def _solve_minres_operator_with_mu(
        self, matvec: Any, chi: Any
    ) -> tuple[Any, Any]:
        """Matrix-free MINRES on the symmetric bordered KKT system."""
        n = int(chi.shape[0])
        total = do(
            "reshape", do("sum", chi * 0.0) + self.charge_model.q_total, (1,)
        )
        rhs = do("concatenate", [-chi, total], axis=0)

        def aug_mv(x: Any) -> Any:
            q_part, mu = x[:n], x[n]
            top = matvec(q_part) + mu
            bot = do("reshape", do("sum", q_part), (1,))
            return do("concatenate", [top, bot], axis=0)

        warm = self._minres_warm
        if warm is not None and warm[0] == n + 1 and self.backend == "numpy":
            x = self._to_backend(warm[1])
        else:
            x = do("zeros", (n + 1,), like=rhs)

        rhs_norm = float(np.asarray(to_numpy(do("sqrt", do("sum", rhs * rhs)))))
        tol = 1e-12 * max(1.0, rhs_norm)

        r = rhs - aug_mv(x)
        beta1_t = do("sqrt", do("sum", r * r))
        beta1 = float(np.asarray(to_numpy(beta1_t)))
        if beta1 <= tol:
            return x[:n], x[n]

        v_prev = do("zeros", (n + 1,), like=rhs)
        v = r / beta1_t
        w_prev = do("zeros", (n + 1,), like=rhs)
        w = do("zeros", (n + 1,), like=rhs)
        gamma_old, sigma_old = 1.0, 0.0
        gamma, sigma = 1.0, 0.0
        beta_prev: Any = 0.0
        eta: Any = beta1_t
        limit = max(2 * (n + 1), 1)
        for _ in range(limit):
            u = aug_mv(v) - beta_prev * v_prev
            alpha = do("sum", v * u)
            u = u - alpha * v
            beta_next = do("sqrt", do("sum", u * u))
            beta_next_f = float(np.asarray(to_numpy(beta_next)))

            eps = sigma_old * beta_prev
            delta_bar = gamma_old * beta_prev
            delta = gamma * delta_bar + sigma * alpha
            gamma_bar = -sigma * delta_bar + gamma * alpha
            rho = do("sqrt", gamma_bar * gamma_bar + beta_next * beta_next)
            gamma_new = gamma_bar / rho
            sigma_new = beta_next / rho

            w_new = (v - delta * w - eps * w_prev) / rho
            x = x + (gamma_new * eta) * w_new
            eta = -sigma_new * eta
            eta_f = abs(float(np.asarray(to_numpy(eta))))
            if eta_f < tol or beta_next_f < 1e-15:
                break
            v_prev, v = v, u / beta_next
            w_prev, w = w, w_new
            gamma_old, sigma_old = gamma, sigma
            gamma, sigma = gamma_new, sigma_new
            beta_prev = beta_next

        if self.backend == "numpy":
            self._minres_warm = (
                n + 1,
                np.asarray(to_numpy(x), dtype=float).copy(),
            )
        return x[:n], x[n]

    def _solve_minres_operator(self, matvec: Any, chi: Any) -> Any:
        return self._solve_minres_operator_with_mu(matvec, chi)[0]

    def _solve_operator(self, matvec: Any, diag: Any, chi: Any) -> Any:
        if self.solver_method == "minres":
            return self._solve_minres_operator(matvec, chi)
        return self._solve_cg_operator(matvec, diag, chi)

    def _solve_cg_with_mu(self, matrix: Any, chi: Any) -> tuple[Any, Any]:
        """Two preconditioned solves on a dense matrix, then the constraint."""
        diag = do("einsum", "ii->i", matrix)
        return self._solve_cg_operator_with_mu(
            lambda v: do("matmul", matrix, v), diag, chi
        )

    def _solve_cg(self, matrix: Any, chi: Any) -> Any:
        return self._solve_cg_with_mu(matrix, chi)[0]

    def _hardness_operator(
        self,
        solver: Any,
        view: Any,
        phi: Any,
        system: System,
        nbrs: Neighbors,
        params: Any,
    ) -> tuple[Any, Any, Any]:
        """Matrix-free ``(H_matvec, diag(H), structure)``."""
        j_mv, j_diag, structure = solver.operator(view, phi, system, nbrs)
        hardness = params["hardness"][system.species]
        ke = self.ke
        diag = hardness + ke * j_diag

        def h_mv(v: Any) -> Any:
            return hardness * v + ke * j_mv(v)

        return h_mv, diag, structure

    @staticmethod
    def _energy(charges: Any, chi: Any, matrix: Any) -> Any:
        quadratic = do("sum", charges * do("matmul", matrix, charges))
        return do("sum", chi * charges) + 0.5 * quadratic

    @staticmethod
    def _energy_from_hq(charges: Any, chi: Any, hq: Any) -> Any:
        return do("sum", chi * charges) + 0.5 * do("sum", charges * hq)

    @staticmethod
    def _single(system: System) -> None:
        if system.n_graphs != 1:
            raise ScopeError("charge equilibration is not batched")

    def matrix(self, system: System, nbrs: Neighbors, params: Any) -> Any:
        """Hardness matrix ``H = diag(h) + ke J``."""
        self._single(system)
        coulomb = self._solver_from(nbrs).matrix(
            system, nbrs, self.kernel, params
        )
        return self._hardness(coulomb, system, params)

    def solve_charges(
        self, system: System, nbrs: Neighbors, params: Any
    ) -> Any:
        """Equilibrium charges (backend array, graph attached)."""
        chi = params["chi"][system.species]
        if self.solver_method in ("cg", "minres"):
            self._single(system)
            solver = self._solver_from(nbrs)
            view, phi, _ = solver.real_space(system, nbrs, self.kernel, params)
            h_mv, diag, _ = self._hardness_operator(
                solver, view, phi, system, nbrs, params
            )
            return self._solve_operator(h_mv, diag, chi)
        return self._solve(self.matrix(system, nbrs, params), chi)

    def total_energy(
        self, system: System, nbrs: Neighbors, params: Any
    ) -> Any:
        chi = params["chi"][system.species]
        if self.solver_method in ("cg", "minres"):
            self._single(system)
            solver = self._solver_from(nbrs)
            view, phi, _ = solver.real_space(system, nbrs, self.kernel, params)
            h_mv, diag, _ = self._hardness_operator(
                solver, view, phi, system, nbrs, params
            )
            charges = self._solve_operator(h_mv, diag, chi)
            if self.charge_model.response == "frozen":
                charges = ad.stop_gradient(charges)
            energy = self._energy_from_hq(charges, chi, h_mv(charges))
            return do("reshape", energy, (1,))
        matrix = self.matrix(system, nbrs, params)
        charges = self._solve(matrix, chi)
        if self.charge_model.response == "frozen":
            charges = ad.stop_gradient(charges)
        return do("reshape", self._energy(charges, chi, matrix), (1,))

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: Any,
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        self._single(system)
        solver = self._solver_from(nbrs)
        view, phi, dphi = solver.real_space(system, nbrs, self.kernel, params)
        chi = params["chi"][system.species]
        structure = None
        if self.solver_method in ("cg", "minres"):
            h_mv, diag, structure = self._hardness_operator(
                solver, view, phi, system, nbrs, params
            )
            if self.solver_method == "minres":
                charges, mu = self._solve_minres_operator_with_mu(h_mv, chi)
            else:
                charges, mu = self._solve_cg_operator_with_mu(h_mv, diag, chi)
            out: dict[str, Any] = {}
            if "energy" in want:
                # At equilibrium H q* + mu 1 = -chi, so
                # E(q*) = 0.5 * (chi^T q* - mu * q_total) without an extra h_mv.
                energy = 0.5 * (
                    do("sum", chi * charges) - mu * self.charge_model.q_total
                )
                out["energy"] = do("reshape", energy, (1,))
        else:
            coulomb, structure = solver.assemble_with_structure(
                view, phi, system, nbrs
            )
            matrix = self._hardness(coulomb, system, params)
            charges, mu = self._solve_with_mu(matrix, chi)
            out = {}
            if "energy" in want:
                energy = 0.5 * (
                    do("sum", chi * charges) - mu * self.charge_model.q_total
                )
                out["energy"] = do("reshape", energy, (1,))
        if "charges" in want:
            out["charges"] = charges
        want_forces = "forces" in want
        want_stress = "stress" in want
        if not (want_forces or want_stress):
            return out
        coefficient = (
            self.ke
            * view.gather_i(charges)
            * view.gather_j(charges)
            * dphi
            / view.r
        )
        lattice_forces, lattice_virial = solver.lattice_derivatives(
            charges,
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

    # -- user API --------------------------------------------------------------
    def charges(self, atoms: Atoms) -> np.ndarray:
        """Equilibrium charges in units of the elementary charge."""
        return self.evaluate(atoms, properties=("charges",))["charges"]

    def hardness_matrix(self, atoms: Atoms) -> np.ndarray:
        """The ``(N, N)`` hardness matrix ``H`` of ``atoms`` (numpy)."""
        system, nbrs, params = self._context(atoms)
        return np.asarray(to_numpy(self.matrix(system, nbrs, params)))
