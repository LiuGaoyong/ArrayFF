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

import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core import ad
from arrayff.core.dispatch import do, segment_sum, to_numpy
from arrayff.core.exceptions import AccuracyWarning, ScopeError
from arrayff.core.system import System, graph_volume
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics._routing import (
    all_pairs_table,
    build_electrostatics_table,
    select_solver,
    solver_from_neighbors,
)
from arrayff.models.electrostatics.charges.base import ChargeModel
from arrayff.models.electrostatics.kernels import KE, CoulombKernel
from arrayff.models.electrostatics.solvers import (
    CoulombSolver,
    DirectSolver,
    EwaldSolver,
    PMESolver,
)
from arrayff.neighbors.container import Neighbors

__all__ = ["Electrostatics"]

_SOLVERS = ("auto", "direct", "ewald", "pme")
_SOLVER_METHODS = ("auto", "dense", "cg", "minres")


def _krylov_rtol(x: Any) -> float:
    """Relative Krylov tolerance matching ``x``'s floating-point precision."""
    dt = getattr(x, "dtype", None)
    if dt is not None and "float32" in str(dt):
        return 1e-5
    return 1e-12


def _elec_forces_virial(
    view: Any,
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


def _hardness_inplace_or_new(
    coulomb: Any, ke: float, hardness: Any
) -> Any:
    """Compute ``ke * coulomb + diag(hardness)`` in-place on NumPy."""
    if type(coulomb) is np.ndarray and type(hardness) is np.ndarray:
        coulomb *= ke
        coulomb[np.diag_indices(coulomb.shape[0])] += hardness
        return coulomb
    return ke * coulomb + do("diag", hardness)


def _check_krylov_residual_numpy(
    matvec: Any,
    chi: np.ndarray,
    q: np.ndarray,
    g_est: np.ndarray,
    rtol: float,
    solver_name: str,
) -> tuple[float, bool]:
    """Verify projected residual of a Krylov solve and warn if unconverged."""
    chi_p = chi - float(chi.mean())
    scale = max(1.0, float(np.linalg.norm(chi_p)))
    tol_warn = max(1e-6, 100.0 * float(rtol))
    r_est = g_est - float(g_est.mean())
    if float(np.linalg.norm(r_est)) <= tol_warn * scale:
        return float(g_est.mean()), True
    g_true = -chi - matvec(q)
    r_true = g_true - float(g_true.mean())
    rel = float(np.linalg.norm(r_true)) / scale
    if rel > tol_warn:
        warnings.warn(
            f"Electrostatics {solver_name} solver did not converge "
            f"(relative projected residual {rel:.3e} > {tol_warn:.3e}); "
            "falling back to quadratic energy evaluation.",
            AccuracyWarning,
            stacklevel=5,
        )
        return float(g_true.mean()), False
    return float(g_true.mean()), True


def _check_krylov_residual_generic(
    matvec: Any,
    chi: Any,
    q: Any,
    g_est: Any,
    rtol: float,
    solver_name: str,
) -> tuple[Any, bool]:
    """Verify projected residual on eager non-NumPy Krylov solves."""
    n = int(chi.shape[0])
    if n <= 1:
        return do("sum", g_est) / float(max(n, 1)), True
    chi_np = np.asarray(to_numpy(chi), dtype=float)
    g_np = np.asarray(to_numpy(g_est), dtype=float)
    chi_p = chi_np - float(chi_np.mean())
    scale = max(1.0, float(np.linalg.norm(chi_p)))
    tol_warn = max(1e-6, 100.0 * float(rtol))
    r_np = g_np - float(g_np.mean())
    if float(np.linalg.norm(r_np)) <= tol_warn * scale:
        return do("sum", g_est) / float(n), True
    g_true = -chi - matvec(q)
    g_true_np = np.asarray(to_numpy(g_true), dtype=float)
    r_true_np = g_true_np - float(g_true_np.mean())
    rel = float(np.linalg.norm(r_true_np)) / scale
    if rel > tol_warn:
        warnings.warn(
            f"Electrostatics {solver_name} solver did not converge "
            f"(relative projected residual {rel:.3e} > {tol_warn:.3e}); "
            "falling back to quadratic energy evaluation.",
            AccuracyWarning,
            stacklevel=5,
        )
        return do("sum", g_true) / float(n), False
    return do("sum", g_true) / float(n), True


def _numpy_projected_pcg_checked(
    matvec: Any,
    diag: np.ndarray,
    chi: np.ndarray,
    q_total: float,
    q0: np.ndarray | None = None,
    rtol: float = 1e-12,
    *,
    warn: bool = True,
) -> tuple[np.ndarray, float, bool]:
    """Projected Jacobi-PCG on ``sum(q) = q_total`` (NumPy fast path)."""
    n = int(chi.shape[0])
    if n == 0:
        return np.zeros(0, dtype=float), 0.0, True
    if n == 1:
        q = np.array([q_total], dtype=float)
        mu = float(-chi[0] - matvec(q)[0])
        return q, mu, True
    inv_d = 1.0 / np.maximum(np.abs(np.asarray(diag, dtype=float)), 1.0)
    inv_d_sum = float(inv_d.sum())
    if q0 is None:
        q = np.full(n, q_total / n, dtype=float)
    else:
        q = np.array(q0, dtype=float, copy=True)
        q += (q_total - float(q.sum())) / n
    g = -chi - matvec(q)
    r = g - float(g.mean())
    chi_p = chi - float(chi.mean())
    tol2 = (rtol * max(1.0, float(np.linalg.norm(chi_p)))) ** 2
    if float(np.dot(r, r)) <= tol2:
        return q, float(g.mean()), True
    z = inv_d * r
    z -= (float(z.sum()) / inv_d_sum) * inv_d
    p = z.copy()
    rz = float(np.dot(r, z))
    limit = max(2 * n, 1)
    for _ in range(limit):
        if float(np.dot(r, r)) <= tol2 or abs(rz) < 1e-30:
            break
        hp = matvec(p)
        php = float(np.dot(p, hp))
        if php <= 1e-30:
            # Indefinite on the zero-sum subspace: fall back to PMINRES.
            return _numpy_projected_pminres_checked(
                matvec, diag, chi, q_total, q0=q, rtol=rtol, warn=warn
            )
        alpha = rz / php
        q += alpha * p
        g -= alpha * hp
        r = g - float(g.mean())
        z = inv_d * r
        z -= (float(z.sum()) / inv_d_sum) * inv_d
        rz_next = float(np.dot(r, z))
        p = z + (rz_next / rz) * p
        rz = rz_next
    if warn:
        mu, converged = _check_krylov_residual_numpy(
            matvec, chi, q, g, rtol, "cg"
        )
        return q, mu, converged
    return q, float(g.mean()), True


def _numpy_projected_pcg(
    matvec: Any,
    diag: np.ndarray,
    chi: np.ndarray,
    q_total: float,
    q0: np.ndarray | None = None,
    rtol: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Projected Jacobi-PCG on ``sum(q) = q_total`` (NumPy fast path)."""
    q, mu, _ = _numpy_projected_pcg_checked(
        matvec, diag, chi, q_total, q0=q0, rtol=rtol, warn=False
    )
    return q, mu


def _numpy_projected_pminres_checked(
    matvec: Any,
    diag: np.ndarray | None,
    chi: np.ndarray,
    q_total: float,
    q0: np.ndarray | None = None,
    rtol: float = 1e-12,
    *,
    warn: bool = True,
) -> tuple[np.ndarray, float, bool]:
    """Projected Jacobi-preconditioned MINRES on ``sum(q) = q_total``."""
    n = int(chi.shape[0])
    if n == 0:
        return np.zeros(0, dtype=float), 0.0, True
    if n == 1:
        q = np.array([q_total], dtype=float)
        mu = float(-chi[0] - matvec(q)[0])
        return q, mu, True
    if diag is None:
        inv_d = np.ones(n, dtype=float)
    else:
        inv_d = 1.0 / np.maximum(np.abs(np.asarray(diag, dtype=float)), 1.0)
    inv_d_sum = float(inv_d.sum())

    def prec(vec: np.ndarray) -> np.ndarray:
        out = inv_d * vec
        out -= (float(out.sum()) / inv_d_sum) * inv_d
        return out

    if q0 is None:
        q = np.full(n, q_total / n, dtype=float)
    else:
        q = np.array(q0, dtype=float, copy=True)
        q += (q_total - float(q.sum())) / n
    hq = matvec(q)
    g = -chi - hq
    r = g - float(g.mean())
    z = prec(r)
    beta1 = float(np.sqrt(max(float(np.dot(r, z)), 0.0)))
    chi_p = -chi + float(chi.mean())
    rhs_norm = max(
        1.0, float(np.sqrt(max(float(np.dot(chi_p, prec(chi_p))), 0.0)))
    )
    tol = rtol * rhs_norm
    if beta1 <= tol:
        return q, float(g.mean()), True
    v_prev = np.zeros(n, dtype=float)
    v = r / beta1
    z_v = z / beta1
    w_prev = np.zeros(n, dtype=float)
    w = np.zeros(n, dtype=float)
    hw_prev = np.zeros(n, dtype=float)
    hw = np.zeros(n, dtype=float)
    c_old, s_old = 1.0, 0.0
    c, s = 1.0, 0.0
    beta_prev = 0.0
    eta = beta1
    limit = max(2 * n, 1)
    for _ in range(limit):
        hz = matvec(z_v)
        u = (hz - float(hz.mean())) - beta_prev * v_prev
        alpha = float(np.dot(z_v, u))
        u -= alpha * v
        z_u = prec(u)
        beta_next = float(np.sqrt(max(float(np.dot(u, z_u)), 0.0)))
        eps = s_old * beta_prev
        delta_bar = c_old * beta_prev
        delta = c * delta_bar + s * alpha
        gamma_bar = -s * delta_bar + c * alpha
        rho = float(np.hypot(gamma_bar, beta_next))
        if rho < 1e-30:
            break
        c_new = gamma_bar / rho
        s_new = beta_next / rho
        w_new = (z_v - delta * w - eps * w_prev) / rho
        hw_new = (hz - delta * hw - eps * hw_prev) / rho
        step = c_new * eta
        q += step * w_new
        hq += step * hw_new
        eta = -s_new * eta
        if abs(eta) < tol or beta_next < 1e-15:
            break
        v_prev, v = v, u / beta_next
        z_v = z_u / beta_next
        w_prev, w = w, w_new
        hw_prev, hw = hw, hw_new
        c_old, s_old = c, s
        c, s = c_new, s_new
        beta_prev = beta_next
    if warn:
        mu, converged = _check_krylov_residual_numpy(
            matvec, chi, q, -chi - hq, rtol, "minres"
        )
        return q, mu, converged
    return q, float((-chi - hq).mean()), True


def _numpy_projected_pminres(
    matvec: Any,
    diag: np.ndarray | None,
    chi: np.ndarray,
    q_total: float,
    q0: np.ndarray | None = None,
    rtol: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Projected Jacobi-preconditioned MINRES on ``sum(q) = q_total``."""
    q, mu, _ = _numpy_projected_pminres_checked(
        matvec, diag, chi, q_total, q0=q0, rtol=rtol, warn=False
    )
    return q, mu


def _jax_solve_krylov_with_mu(
    matvec: Any,
    diag: Any,
    chi: Any,
    q_total: float,
    *,
    kind: str,
) -> tuple[Any, Any]:
    """Differentiable, JIT-safe JAX Krylov solve via ``custom_linear_solve``."""
    import jax
    import jax.numpy as jnp

    n = int(chi.shape[0])
    total = jnp.reshape(jnp.sum(chi * 0.0) + q_total, (1,))
    rhs_aug = jnp.concatenate([-chi, total], axis=0)
    inv_d = (
        jnp.ones_like(chi)
        if diag is None
        else 1.0 / jnp.maximum(jnp.abs(diag), 1.0)
    )
    inv_d_sum = jnp.sum(inv_d)

    def prec(vec: Any) -> Any:
        out = inv_d * vec
        return out - (jnp.sum(out) / inv_d_sum) * inv_d

    def aug_mv(x: Any) -> Any:
        q_part, mu_part = x[:n], x[n]
        top = matvec(q_part) + mu_part
        bot = jnp.reshape(jnp.sum(q_part), (1,))
        return jnp.concatenate([top, bot], axis=0)

    def solve_fn(mv: Any, b: Any) -> Any:
        b_q = b[:n]
        b_tot = b[n]
        zero1 = jnp.zeros((1,), dtype=b.dtype)

        def h_mv(v: Any) -> Any:
            return mv(jnp.concatenate([v, zero1], axis=0))[:n]

        if n == 0:
            return jnp.zeros((1,), dtype=b.dtype)
        q0 = jnp.full((n,), b_tot / float(n), dtype=b.dtype)
        if n == 1:
            mu0 = jnp.reshape(b_q[0] - h_mv(q0)[0], (1,))
            return jnp.concatenate([q0, mu0], axis=0)

        hq0 = h_mv(q0)
        g0 = b_q - hq0
        r0 = g0 - jnp.mean(g0)
        b_p = b_q - jnp.mean(b_q)
        limit = max(2 * n, 1)
        rtol = 1e-5 if b.dtype == jnp.float32 else 1e-12

        def _solve_minres() -> Any:
            z0 = prec(r0)
            beta1 = jnp.sqrt(jnp.maximum(jnp.sum(r0 * z0), 0.0))
            rhs_norm = jnp.maximum(
                1.0, jnp.sqrt(jnp.maximum(jnp.sum(b_p * prec(b_p)), 0.0))
            )
            tol = rtol * rhs_norm
            beta1_safe = jnp.where(beta1 > tol, beta1, 1.0)
            zeros = jnp.zeros((n,), dtype=b.dtype)
            v0 = jnp.where(beta1 > tol, r0 / beta1_safe, zeros)
            zv0 = jnp.where(beta1 > tol, z0 / beta1_safe, zeros)
            init = (
                q0,
                hq0,
                zeros,
                v0,
                zv0,
                zeros,
                zeros,
                zeros,
                zeros,
                jnp.asarray(1.0, dtype=b.dtype),
                jnp.asarray(0.0, dtype=b.dtype),
                jnp.asarray(1.0, dtype=b.dtype),
                jnp.asarray(0.0, dtype=b.dtype),
                jnp.asarray(0.0, dtype=b.dtype),
                beta1,
                jnp.asarray(True),
                0,
            )

            def cond_mr(state: Any) -> Any:
                _, _, _, _, _, _, _, _, _, _, _, _, _, _, eta, active, k = state
                return active & (jnp.abs(eta) > tol) & (k < limit)

            def body_mr(state: Any) -> Any:
                (
                    q,
                    hq,
                    v_prev,
                    v,
                    z_v,
                    w_prev,
                    w,
                    hw_prev,
                    hw,
                    c_old,
                    s_old,
                    c,
                    s,
                    beta_prev,
                    eta,
                    _active,
                    k,
                ) = state
                hz = h_mv(z_v)
                u = (hz - jnp.mean(hz)) - beta_prev * v_prev
                alpha = jnp.sum(z_v * u)
                u = u - alpha * v
                z_u = prec(u)
                beta_next = jnp.sqrt(jnp.maximum(jnp.sum(u * z_u), 0.0))
                eps = s_old * beta_prev
                delta_bar = c_old * beta_prev
                delta = c * delta_bar + s * alpha
                gamma_bar = -s * delta_bar + c * alpha
                rho = jnp.hypot(gamma_bar, beta_next)
                valid = rho > 1e-30
                rho_safe = jnp.where(valid, rho, 1.0)
                c_new = jnp.where(valid, gamma_bar / rho_safe, 1.0)
                s_new = jnp.where(valid, beta_next / rho_safe, 0.0)
                w_new = jnp.where(
                    valid, (z_v - delta * w - eps * w_prev) / rho_safe, 0.0
                )
                hw_new = jnp.where(
                    valid, (hz - delta * hw - eps * hw_prev) / rho_safe, 0.0
                )
                step = c_new * eta
                q = q + step * w_new
                hq = hq + step * hw_new
                eta_next = -s_new * eta
                cont = valid & (beta_next >= 1e-15)
                bn_safe = jnp.where(cont, beta_next, 1.0)
                v_next = jnp.where(cont, u / bn_safe, zeros)
                zv_next = jnp.where(cont, z_u / bn_safe, zeros)
                return (
                    q,
                    hq,
                    v,
                    v_next,
                    zv_next,
                    w,
                    w_new,
                    hw,
                    hw_new,
                    c,
                    s,
                    c_new,
                    s_new,
                    beta_next,
                    eta_next,
                    cont,
                    k + 1,
                )

            q_sol, hq_sol, *_ = jax.lax.while_loop(cond_mr, body_mr, init)
            mu_sol = jnp.reshape(jnp.mean(b_q - hq_sol), (1,))
            return jnp.concatenate([q_sol, mu_sol], axis=0)

        if kind == "cg":
            z0 = prec(r0)
            rz0 = jnp.sum(r0 * z0)
            tol2 = (rtol * jnp.maximum(1.0, jnp.sqrt(jnp.sum(b_p * b_p)))) ** 2

            def cond_cg(state: Any) -> Any:
                _, _, r, _, rz, bad, k = state
                return (
                    (~bad)
                    & (jnp.sum(r * r) > tol2)
                    & (jnp.abs(rz) > 1e-30)
                    & (k < limit)
                )

            def body_cg(state: Any) -> Any:
                q, g, r, p, rz, _bad, k = state
                hp = h_mv(p)
                php = jnp.sum(p * hp)
                bad = php <= 1e-30
                safe_php = jnp.where(bad, 1.0, php)
                alpha = jnp.where(bad, 0.0, rz / safe_php)
                q = q + alpha * p
                g = g - alpha * hp
                r = g - jnp.mean(g)
                z = prec(r)
                rz_next = jnp.sum(r * z)
                safe_rz = jnp.where(jnp.abs(rz) > 1e-30, rz, 1.0)
                p = z + (rz_next / safe_rz) * p
                return (q, g, r, p, rz_next, bad, k + 1)

            q_sol, g_sol, _r, _p, _rz, bad_cg, _k = jax.lax.while_loop(
                cond_cg, body_cg, (q0, g0, r0, z0, rz0, jnp.asarray(False), 0)
            )
            mu_sol = jnp.reshape(jnp.mean(g_sol), (1,))
            cg_out = jnp.concatenate([q_sol, mu_sol], axis=0)
            return jax.lax.cond(
                bad_cg, lambda _: _solve_minres(), lambda _: cg_out, None
            )

        return _solve_minres()

    sol = jax.lax.custom_linear_solve(
        aug_mv, rhs_aug, solve_fn, symmetric=True
    )
    return sol[:n], sol[n]


def _is_autograd_tracing() -> bool:
    ag_tracer = sys.modules.get("autograd.tracer")
    return ag_tracer is not None and ag_tracer.trace_stack.top >= 0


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
        ``"auto"`` (default): uses dense Cholesky for ``N < pme_threshold``
        and switches to matrix-free ``"minres"`` (with Smooth PME when
        periodic) for ``N >= pme_threshold`` or explicit ``solver="pme"``.
        ``"dense"`` always factorises the bordered system; ``"cg"`` and
        ``"minres"`` always use matrix-free preconditioned Krylov solvers.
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
        solver_method: str = "auto",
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
        if solver_method not in _SOLVER_METHODS:
            raise ValueError(
                f"solver_method must be one of {_SOLVER_METHODS}, got "
                f"{solver_method!r}"
            )
        if (
            solver == "pme" or isinstance(solver, PMESolver)
        ) and solver_method == "dense":
            warnings.warn(
                "solver='pme' with solver_method='dense' assembles the dense "
                "lattice matrix in O(N^2 log N); pass solver_method='minres' "
                "or 'cg' for O(N log N) scaling.",
                UserWarning,
                stacklevel=2,
            )
        effective_jit = (
            False
            if jit is None and solver_method in ("cg", "minres")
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
            element_map=element_map,
        )
        self.charge_model = charges
        self.capabilities = Capabilities(
            analytic_forces=True,
            analytic_stress=True,
            produces_charges=True,
            batched=False,
            exact_second_derivatives=(charges.response != "frozen"),
        )
        self.kernel = kernel
        self.solver = solver
        self.ke = float(ke)
        self.solver_method = solver_method
        self.pme_threshold = int(pme_threshold)
        self._cg_warm: tuple[int, np.ndarray] | None = None
        self._minres_warm: tuple[int, np.ndarray] | None = None
        self._cg_warm_torch: tuple[int, Any] | None = None
        self._minres_warm_torch: tuple[int, Any] | None = None
        self._last_krylov_converged: bool = True
        self._ewald = EwaldSolver(ewald_accuracy, ewald_cutoff)
        self._pme = PMESolver(
            ewald_accuracy, ewald_cutoff, grid_spacing=pme_grid_spacing
        )
        self._direct = DirectSolver()
        self._warned_inexact = False

    def _effective_solver_method(self, n_atoms: int) -> str:
        """Resolve ``solver_method='auto'`` to ``'dense'`` or ``'minres'``."""
        if self.solver_method != "auto":
            return self.solver_method
        if self.backend == "torch" and self._compiles:
            return "dense"
        if (
            self.solver == "pme"
            or isinstance(self.solver, PMESolver)
            or n_atoms >= self.pme_threshold
        ):
            return "minres"
        return "dense"

    # -- solver selection ----------------------------------------------------
    def _solver_for_atoms(self, atoms: Atoms) -> CoulombSolver:
        eff = self._effective_solver_method(len(atoms))
        return select_solver(
            atoms,
            owner_name=type(self).__name__,
            solver=self.solver,
            direct=self._direct,
            ewald=self._ewald,
            pme=self._pme,
            allow_pme=eff in ("minres", "cg"),
            pme_threshold=self.pme_threshold,
            long_range_kernel=self.kernel.range is None,
        )

    def _solver_from(self, nbrs: Neighbors) -> CoulombSolver:
        return solver_from_neighbors(
            nbrs,
            solver=self.solver,
            direct=self._direct,
            ewald=self._ewald,
            pme=self._pme,
        )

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
    def _all_pairs(self, atoms: Atoms):
        return all_pairs_table(
            atoms, backend=self.backend, device=self.device
        )

    def _table(self, atoms: Atoms) -> Neighbors:
        solver = self._solver_for_atoms(atoms)
        return build_electrostatics_table(
            self,
            atoms,
            solver,
            self.kernel,
            on_inexact=self._warn_inexact,
        )

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        super().clear_cache(keep_compiled=keep_compiled)
        self._cg_warm = None
        self._minres_warm = None
        self._cg_warm_torch = None
        self._minres_warm_torch = None

    def _batch_context(self, atoms_list: Sequence[Atoms]):
        raise ScopeError(
            f"{type(self).__name__} evaluates one structure at a time"
        )

    # -- parameters ----------------------------------------------------------
    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        mapped = self._map_elements(elements)
        data = dict(self.charge_model.element_parameters(mapped))
        data.update(self.kernel.element_parameters(mapped))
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
        eff = self._effective_solver_method(int(chi.shape[0]))
        if eff == "cg":
            return self._solve_cg_with_mu(matrix, chi)
        if eff == "minres":
            diag = do("einsum", "ii->i", matrix)
            return self._solve_minres_operator_with_mu(
                lambda v: do("matmul", matrix, v), chi, diag=diag
            )
        return self._solve_dense_with_mu(matrix, chi)

    def _solve(self, matrix: Any, chi: Any) -> Any:
        return self._solve_with_mu(matrix, chi)[0]

    def _solve_dense_with_mu(self, matrix: Any, chi: Any) -> tuple[Any, Any]:
        n = matrix.shape[0]
        if n == 0:
            return chi, do("sum", chi * 0.0)
        if (
            self.backend == "numpy"
            and type(matrix) is np.ndarray
            and type(chi) is np.ndarray
        ):
            from scipy.linalg import LinAlgError, cho_factor, cho_solve

            # Lift the rank-1 uniform Ewald background along 1 1^T so
            # H + t 1 1^T stays SPD and avoids catastrophic Schur cancellation;
            # q is invariant and lambda = lambda_t + t * q_total.
            mean_diag = float(np.abs(np.diag(matrix)).mean())
            mean_all = float(matrix.mean())
            shift_r1 = max(0.0, (max(1.0, mean_diag) - n * mean_all) / n)
            shifted = matrix + shift_r1 if shift_r1 > 0.0 else matrix
            try:
                fac = cho_factor(shifted, check_finite=False)
                rhs_mat = np.column_stack((-chi, np.ones(n, dtype=chi.dtype)))
                sol = cho_solve(fac, rhs_mat, check_finite=False)
                y, z = sol[:, 0], sol[:, 1]
                lam_t = (y.sum() - self.charge_model.q_total) / z.sum()
                lam = lam_t + shift_r1 * self.charge_model.q_total
                return y - lam_t * z, lam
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
                mean_diag_t = float(matrix.detach().diagonal().abs().mean())
                mean_all_t = float(matrix.detach().mean())
                shift_r1_t = max(
                    0.0, (max(1.0, mean_diag_t) - n * mean_all_t) / n
                )
                shifted_t = matrix + shift_r1_t if shift_r1_t > 0.0 else matrix
                chol, info = torch.linalg.cholesky_ex(shifted_t)
                if int(info.item()) == 0:
                    ones = torch.ones_like(chi)
                    rhs_mat = torch.stack((-chi, ones), dim=1)
                    sol = torch.cholesky_solve(rhs_mat, chol)
                    y, z = sol[:, 0], sol[:, 1]
                    lam_t = (y.sum() - self.charge_model.q_total) / z.sum()
                    lam = lam_t + shift_r1_t * self.charge_model.q_total
                    return y - lam_t * z, lam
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

    def _solve_cg_operator_with_mu(
        self,
        matvec: Any,
        diag: Any,
        chi: Any,
        *,
        use_warm: bool = True,
    ) -> tuple[Any, Any]:
        """Projected Jacobi-PCG on ``sum(q) = q_total``."""
        if self.backend == "jax":
            self._last_krylov_converged = True
            return _jax_solve_krylov_with_mu(
                matvec, diag, chi, self.charge_model.q_total, kind="cg"
            )
        if (
            self.backend == "numpy"
            and type(chi) is np.ndarray
            and type(diag) is np.ndarray
            and not _is_autograd_tracing()
        ):
            n = int(chi.shape[0])
            out_dtype = chi.dtype
            warm = self._cg_warm
            q0 = (
                warm[1]
                if use_warm and warm is not None and warm[0] == n
                else None
            )
            rtol = _krylov_rtol(chi)
            q, mu, converged = _numpy_projected_pcg_checked(
                matvec, diag, chi, self.charge_model.q_total, q0=q0, rtol=rtol
            )
            self._last_krylov_converged = converged
            if use_warm and converged:
                self._cg_warm = (n, q.copy())
            return q.astype(out_dtype, copy=False), out_dtype.type(mu)

        n = int(chi.shape[0])
        if n == 0:
            return chi, do("sum", chi * 0.0)
        q_total = self.charge_model.q_total
        can_warm_t = False
        if (
            use_warm
            and self.backend == "torch"
            and not self._compiles
            and not getattr(chi, "requires_grad", False)
            and self._cg_warm_torch is not None
            and self._cg_warm_torch[0] == n
            and self._cg_warm_torch[1].dtype == chi.dtype
            and self._cg_warm_torch[1].device == chi.device
        ):
            import torch

            can_warm_t = not torch.is_grad_enabled()
        if can_warm_t:
            assert self._cg_warm_torch is not None
            q = self._cg_warm_torch[1].clone()
            q = q + (q_total - do("sum", q)) / float(n)
        else:
            q = do("zeros", (n,), like=chi) + (q_total / float(n))
        if n == 1:
            mu = -chi[0] - matvec(q)[0]
            return q, mu
        abs_d = do("abs", diag)
        safe_d = do("where", abs_d > 1.0, abs_d, abs_d * 0.0 + 1.0)
        inv_d = 1.0 / safe_d
        inv_d_sum = do("sum", inv_d)

        def prec(vec: Any) -> Any:
            out = inv_d * vec
            return out - (do("sum", out) / inv_d_sum) * inv_d

        g = -chi - matvec(q)
        r = g - do("sum", g) / float(n)
        chi_p = chi - do("sum", chi) / float(n)
        rhs_norm2 = float(np.asarray(to_numpy(do("sum", chi_p * chi_p))))
        rtol = _krylov_rtol(chi)
        tol2 = (rtol * rtol) * max(1.0, rhs_norm2)
        z = prec(r)
        p = z
        rz = do("sum", r * z)
        limit = max(2 * n, 1)
        for _ in range(limit):
            if float(np.asarray(to_numpy(do("sum", r * r)))) <= tol2:
                break
            rz_val = float(np.asarray(to_numpy(rz)))
            if abs(rz_val) < 1e-30:
                break
            hp = matvec(p)
            php = do("sum", p * hp)
            if float(np.asarray(to_numpy(php))) <= 1e-30:
                return self._solve_minres_operator_with_mu(
                    matvec, chi, diag=diag
                )
            alpha = rz / php
            q = q + alpha * p
            g = g - alpha * hp
            r = g - do("sum", g) / float(n)
            z = prec(r)
            rz_next = do("sum", r * z)
            p = z + (rz_next / rz) * p
            rz = rz_next
        if not self._compiles and not _is_autograd_tracing():
            mu_out, converged = _check_krylov_residual_generic(
                matvec, chi, q, g, rtol, "cg"
            )
        else:
            mu_out, converged = do("sum", g) / float(n), True
        self._last_krylov_converged = converged
        if (
            use_warm
            and converged
            and self.backend == "torch"
            and not self._compiles
            and hasattr(q, "detach")
        ):
            self._cg_warm_torch = (n, q.detach().clone())
        return q, mu_out

    def _solve_cg_operator(
        self, matvec: Any, diag: Any, chi: Any
    ) -> Any:
        return self._solve_cg_operator_with_mu(matvec, diag, chi)[0]

    def _solve_minres_operator_with_mu(
        self, matvec: Any, chi: Any, diag: Any = None
    ) -> tuple[Any, Any]:
        """Projected Jacobi-preconditioned MINRES on ``sum(q) = q_total``."""
        if self.backend == "jax":
            self._last_krylov_converged = True
            return _jax_solve_krylov_with_mu(
                matvec, diag, chi, self.charge_model.q_total, kind="minres"
            )
        if (
            self.backend == "numpy"
            and type(chi) is np.ndarray
            and (diag is None or type(diag) is np.ndarray)
            and not _is_autograd_tracing()
        ):
            n = int(chi.shape[0])
            out_dtype = chi.dtype
            warm = self._minres_warm
            q0 = warm[1] if warm is not None and warm[0] == n else None
            diag_np = (
                np.asarray(to_numpy(diag), dtype=float)
                if diag is not None
                else None
            )
            rtol = _krylov_rtol(chi)
            q, mu, converged = _numpy_projected_pminres_checked(
                matvec,
                diag_np,
                chi,
                self.charge_model.q_total,
                q0=q0,
                rtol=rtol,
            )
            self._last_krylov_converged = converged
            if converged:
                self._minres_warm = (n, q.copy())
            return q.astype(out_dtype, copy=False), out_dtype.type(mu)

        n = int(chi.shape[0])
        if n == 0:
            return chi, do("sum", chi * 0.0)
        q_total = self.charge_model.q_total
        can_warm_t = False
        if (
            self.backend == "torch"
            and not self._compiles
            and not getattr(chi, "requires_grad", False)
            and self._minres_warm_torch is not None
            and self._minres_warm_torch[0] == n
            and self._minres_warm_torch[1].dtype == chi.dtype
            and self._minres_warm_torch[1].device == chi.device
        ):
            import torch

            can_warm_t = not torch.is_grad_enabled()
        if can_warm_t:
            assert self._minres_warm_torch is not None
            q = self._minres_warm_torch[1].clone()
            q = q + (q_total - do("sum", q)) / float(n)
        else:
            q = do("zeros", (n,), like=chi) + (q_total / float(n))
        if n == 1:
            mu = -chi[0] - matvec(q)[0]
            return q, mu
        if diag is None:
            inv_d = do("ones", (n,), like=chi)
        else:
            abs_d = do("abs", diag)
            inv_d = 1.0 / do("where", abs_d > 1.0, abs_d, abs_d * 0.0 + 1.0)
        inv_d_sum = do("sum", inv_d)

        def prec(vec: Any) -> Any:
            out = inv_d * vec
            return out - (do("sum", out) / inv_d_sum) * inv_d

        hq = matvec(q)
        g = -chi - hq
        r = g - do("sum", g) / float(n)
        z = prec(r)
        rz0 = do("sum", r * z)
        beta1_t = do(
            "where",
            rz0 > 0.0,
            do("sqrt", do("where", rz0 > 0.0, rz0, rz0 * 0.0 + 1.0)),
            rz0 * 0.0,
        )
        beta1 = float(np.asarray(to_numpy(beta1_t)))
        chi_p = -chi + do("sum", chi) / float(n)
        cpz = do("sum", chi_p * prec(chi_p))
        rhs_val = do(
            "where",
            cpz > 0.0,
            do("sqrt", do("where", cpz > 0.0, cpz, cpz * 0.0 + 1.0)),
            cpz * 0.0,
        )
        rhs_norm = max(1.0, float(np.asarray(to_numpy(rhs_val))))
        rtol = _krylov_rtol(chi)
        tol = rtol * rhs_norm
        beta_floor = 1e-7 if rtol > 1e-8 else 1e-15
        if beta1 <= tol:
            return q, do("sum", g) / float(n)

        v_prev = do("zeros", (n,), like=chi)
        v = r / beta1_t
        z_v = z / beta1_t
        w_prev = do("zeros", (n,), like=chi)
        w = do("zeros", (n,), like=chi)
        hw_prev = do("zeros", (n,), like=chi)
        hw = do("zeros", (n,), like=chi)
        c_old: Any = 1.0
        s_old: Any = 0.0
        c: Any = 1.0
        s: Any = 0.0
        beta_prev: Any = 0.0
        eta: Any = beta1_t
        limit = max(2 * n, 1)
        for _ in range(limit):
            hz = matvec(z_v)
            u = (hz - do("sum", hz) / float(n)) - beta_prev * v_prev
            alpha = do("sum", z_v * u)
            u = u - alpha * v
            z_u = prec(u)
            uz = do("sum", u * z_u)
            beta_next = do(
                "where",
                uz > 0.0,
                do("sqrt", do("where", uz > 0.0, uz, uz * 0.0 + 1.0)),
                uz * 0.0,
            )
            beta_next_f = float(np.asarray(to_numpy(beta_next)))
            eps = s_old * beta_prev
            delta_bar = c_old * beta_prev
            delta = c * delta_bar + s * alpha
            gamma_bar = -s * delta_bar + c * alpha
            rho2 = gamma_bar * gamma_bar + beta_next * beta_next
            rho = do(
                "where",
                rho2 > 0.0,
                do("sqrt", do("where", rho2 > 0.0, rho2, rho2 * 0.0 + 1.0)),
                rho2 * 0.0,
            )
            if float(np.asarray(to_numpy(rho))) < 1e-30:
                break
            c_new = gamma_bar / rho
            s_new = beta_next / rho
            w_new = (z_v - delta * w - eps * w_prev) / rho
            hw_new = (hz - delta * hw - eps * hw_prev) / rho
            step = c_new * eta
            q = q + step * w_new
            hq = hq + step * hw_new
            eta = -s_new * eta
            eta_f = abs(float(np.asarray(to_numpy(eta))))
            if eta_f < tol or beta_next_f < beta_floor:
                break
            v_prev, v = v, u / beta_next
            z_v = z_u / beta_next
            w_prev, w = w, w_new
            hw_prev, hw = hw, hw_new
            c_old, s_old = c, s
            c, s = c_new, s_new
            beta_prev = beta_next
        if not self._compiles and not _is_autograd_tracing():
            mu_out, converged = _check_krylov_residual_generic(
                matvec, chi, q, -chi - hq, rtol, "minres"
            )
        else:
            mu_out, converged = do("sum", -chi - hq) / float(n), True
        self._last_krylov_converged = converged
        if (
            converged
            and self.backend == "torch"
            and not self._compiles
            and hasattr(q, "detach")
        ):
            self._minres_warm_torch = (n, q.detach().clone())
        return q, mu_out

    def _solve_minres_operator(
        self, matvec: Any, chi: Any, diag: Any = None
    ) -> Any:
        return self._solve_minres_operator_with_mu(matvec, chi, diag=diag)[0]

    def _solve_operator(self, matvec: Any, diag: Any, chi: Any) -> Any:
        eff = self._effective_solver_method(int(chi.shape[0]))
        if eff == "minres":
            return self._solve_minres_operator(matvec, chi, diag=diag)
        return self._solve_cg_operator(matvec, diag, chi)

    def _solve_operator_frozen(
        self, matvec: Any, diag: Any, chi: Any, hardness: Any
    ) -> Any:
        """Solve operator charges, skipping torch autograd graph when frozen."""
        if (
            self.backend == "torch"
            and not self._compiles
            and not getattr(chi, "requires_grad", False)
            and not getattr(hardness, "requires_grad", False)
        ):
            import torch

            with torch.no_grad():
                return self._solve_operator(matvec, diag, chi)
        return ad.stop_gradient(self._solve_operator(matvec, diag, chi))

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
        *,
        is_half: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Matrix-free ``(H_matvec, diag(H), structure)``."""
        j_mv, j_diag, structure = solver.operator(
            view, phi, system, nbrs, is_half=is_half
        )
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
        eff = self._effective_solver_method(system.n_atoms)
        if eff in ("cg", "minres"):
            self._single(system)
            solver = self._solver_from(nbrs)
            view, phi, _, is_half = solver.real_space_half(
                system, nbrs, self.kernel, params, with_derivative=False
            )
            h_mv, diag, _ = self._hardness_operator(
                solver, view, phi, system, nbrs, params, is_half=is_half
            )
            return self._solve_operator(h_mv, diag, chi)
        return self._solve(self.matrix(system, nbrs, params), chi)

    def total_energy(
        self, system: System, nbrs: Neighbors, params: Any
    ) -> Any:
        chi = params["chi"][system.species]
        eff = self._effective_solver_method(system.n_atoms)
        if eff in ("cg", "minres"):
            self._single(system)
            solver = self._solver_from(nbrs)
            view, phi, _, is_half = solver.real_space_half(
                system, nbrs, self.kernel, params, with_derivative=False
            )
            h_mv, diag, _ = self._hardness_operator(
                solver, view, phi, system, nbrs, params, is_half=is_half
            )
            if self.charge_model.response == "frozen":
                if getattr(chi, "requires_grad", False) or getattr(
                    params["hardness"], "requires_grad", False
                ):
                    phi_q = ad.stop_gradient(phi)
                    sys_q = system.replace(
                        positions=ad.stop_gradient(system.positions),
                        cell=ad.stop_gradient(system.cell),
                    )
                    h_mv_q, diag_q, _ = self._hardness_operator(
                        solver,
                        view,
                        phi_q,
                        sys_q,
                        nbrs,
                        params,
                        is_half=is_half,
                    )
                    charges = self._solve_operator(h_mv_q, diag_q, chi)
                else:
                    charges = self._solve_operator_frozen(
                        h_mv, diag, chi, params["hardness"]
                    )
            else:
                charges = self._solve_operator(h_mv, diag, chi)
            energy = self._energy_from_hq(charges, chi, h_mv(charges))
            return do("reshape", energy, (1,))
        self._single(system)
        solver = self._solver_from(nbrs)
        view, phi, _, is_half = solver.real_space_half(
            system, nbrs, self.kernel, params, with_derivative=False
        )
        coulomb, _ = solver.assemble_with_structure(
            view, phi, system, nbrs, is_half=is_half
        )
        hardness = params["hardness"][system.species]
        if self.charge_model.response == "frozen":
            coulomb_q = ad.stop_gradient(coulomb)
            if coulomb_q is coulomb:
                matrix = _hardness_inplace_or_new(coulomb, self.ke, hardness)
                charges = self._solve(matrix, chi)
            else:
                matrix = _hardness_inplace_or_new(coulomb, self.ke, hardness)
                matrix_q = _hardness_inplace_or_new(
                    coulomb_q, self.ke, hardness
                )
                charges = self._solve(matrix_q, chi)
        else:
            matrix = _hardness_inplace_or_new(coulomb, self.ke, hardness)
            charges = self._solve(matrix, chi)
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
        want_forces = "forces" in want
        want_stress = "stress" in want
        view, phi, dphi, is_half = solver.real_space_half(
            system,
            nbrs,
            self.kernel,
            params,
            with_derivative=want_forces or want_stress,
        )
        chi = params["chi"][system.species]
        structure = None
        eff = self._effective_solver_method(system.n_atoms)
        if eff in ("cg", "minres"):
            h_mv, diag, structure = self._hardness_operator(
                solver, view, phi, system, nbrs, params, is_half=is_half
            )
            if eff == "minres":
                charges, mu = self._solve_minres_operator_with_mu(
                    h_mv, chi, diag=diag
                )
            else:
                charges, mu = self._solve_cg_operator_with_mu(h_mv, diag, chi)
            out: dict[str, Any] = {}
            if "energy" in want:
                # At equilibrium H q* + mu 1 = -chi, so
                # E(q*) = 0.5 * (chi^T q* - mu * q_total) without an extra h_mv.
                # If Krylov did not converge, evaluate the quadratic form
                # directly so energy remains consistent with total_energy().
                if self._last_krylov_converged:
                    energy = 0.5 * (
                        do("sum", chi * charges)
                        - mu * self.charge_model.q_total
                    )
                else:
                    energy = self._energy_from_hq(charges, chi, h_mv(charges))
                out["energy"] = do("reshape", energy, (1,))
        else:
            coulomb, structure = solver.assemble_with_structure(
                view, phi, system, nbrs, is_half=is_half
            )
            matrix = _hardness_inplace_or_new(
                coulomb, self.ke, params["hardness"][system.species]
            )
            charges, mu = self._solve_with_mu(matrix, chi)
            out = {}
            if "energy" in want:
                energy = 0.5 * (
                    do("sum", chi * charges) - mu * self.charge_model.q_total
                )
                out["energy"] = do("reshape", energy, (1,))
        if "charges" in want:
            out["charges"] = charges
        if not (want_forces or want_stress):
            return out
        safe_r = do("where", view.r > 0.0, view.r, 1.0)
        coefficient = do(
            "where",
            view.r > 0.0,
            self.ke
            * view.gather_i(charges)
            * view.gather_j(charges)
            * dphi
            / safe_r,
            0.0,
        )
        lattice_forces, lattice_virial = solver.lattice_derivatives(
            charges,
            system,
            nbrs,
            want_forces=want_forces,
            want_stress=want_stress,
            structure=structure,
        )
        forces, virial = _elec_forces_virial(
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

    # -- user API --------------------------------------------------------------
    def charges(self, atoms: Atoms) -> np.ndarray:
        """Equilibrium charges in units of the elementary charge."""
        return self.evaluate(atoms, properties=("charges",))["charges"]

    def hardness_matrix(self, atoms: Atoms) -> np.ndarray:
        """The ``(N, N)`` hardness matrix ``H`` of ``atoms`` (numpy)."""
        system, nbrs, params = self._context(atoms)
        return np.asarray(to_numpy(self.matrix(system, nbrs, params)))
