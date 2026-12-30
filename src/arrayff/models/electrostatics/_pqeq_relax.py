"""Numerical kernels, shell-relaxation, and envelope force/stress for PQEq."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from ase import Atoms

from scipy.special import erf as _scipy_erf
from scipy.special import erfc as _scipy_erfc

from arrayff.core.dispatch import do, to_numpy
from arrayff.models.electrostatics.charges.base import per_element
from arrayff.models.electrostatics.solvers import EwaldSolver
from arrayff.models.electrostatics.solvers.ewald import _numpy_sym_gram
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import half_edge_table, pair_view

_SQRT_PI = float(np.sqrt(np.pi))
_TWO_OVER_SQRT_PI = 2.0 / _SQRT_PI


def _np_scatter_add_3d(
    values: np.ndarray, index: np.ndarray, n: int
) -> np.ndarray:
    """Fast pure-NumPy 3-column scatter-add without autoray dispatch."""
    out = np.empty((n, 3), dtype=np.float64)
    out[:, 0] = np.bincount(index, weights=values[:, 0], minlength=n)
    out[:, 1] = np.bincount(index, weights=values[:, 1], minlength=n)
    out[:, 2] = np.bincount(index, weights=values[:, 2], minlength=n)
    return out


def _pqeq_pair_terms_numpy(
    r: np.ndarray,
    si: np.ndarray,
    sj: np.ndarray,
    beta_ss: np.ndarray,
    ewald_alpha: float | None,
    ewald_cutoff: float | None,
    *,
    with_derivative: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Direct NumPy/SciPy PQEq pair kernel avoiding autoray dispatch."""
    if r.size == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, (empty if with_derivative else None)
    beta = beta_ss[si, sj]
    inv_r = 1.0 / r
    br = beta * r
    if ewald_alpha is None:
        erf_b = _scipy_erf(br)
        phi = erf_b * inv_r
        if not with_derivative:
            return phi, None
        gauss_b = (_TWO_OVER_SQRT_PI * beta) * np.exp(-(br * br))
        dphi = (gauss_b - phi) * inv_r
        return phi, dphi
    ar = ewald_alpha * r
    erfc_a = _scipy_erfc(ar)
    erfc_b = _scipy_erfc(br)
    val = (erfc_a - erfc_b) * inv_r
    inside = r <= ewald_cutoff if ewald_cutoff is not None else None
    if inside is not None and not inside.all():
        val = np.where(inside, val, 0.0)
    if not with_derivative:
        return val, None
    gauss_a = (_TWO_OVER_SQRT_PI * ewald_alpha) * np.exp(-(ar * ar))
    gauss_b = (_TWO_OVER_SQRT_PI * beta) * np.exp(-(br * br))
    dval = ((gauss_b - gauss_a) - (erfc_a - erfc_b) * inv_r) * inv_r
    if inside is not None and not inside.all():
        dval = np.where(inside, dval, 0.0)
    return val, dval

#: Number of ``(s, y)`` pairs kept by the shell L-BFGS.
_LBFGS_MEMORY = 8

#: ``erf(x) / x = 2 / sqrt(pi) sum_n c_n x^(2n)``; seven terms reach float64
#: rounding for ``x < 0.05``.
_ERF_SERIES = tuple(
    (-1) ** n / (math.factorial(n) * (2 * n + 1)) for n in range(7)
)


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
    tol2 = 1e-24 * max(1.0, float(rhs @ rhs))
    for _ in range(max(2 * len(rhs), 1)):
        if float(residual @ residual) <= tol2 or abs(rho) < 1e-30:
            break
        curvature = matrix @ direction
        denom = float(direction @ curvature)
        if denom <= 1e-30:
            break
        alpha = rho / denom
        solution = solution + alpha * direction
        residual = residual - alpha * curvature
        step = residual / diag
        rho_next = float(residual @ step)
        direction = step + (rho_next / rho) * direction
        rho = rho_next
    return solution


def _solve_dense_constrained(
    matrix: np.ndarray,
    shifted: np.ndarray,
    chi: np.ndarray,
    q_total: float,
) -> np.ndarray:
    """Dense Cholesky / bordered LU fallback for constrained PQEq charges."""
    from scipy.linalg import (
        LinAlgError,
        cho_factor,
        cho_solve,
        lu_factor,
        lu_solve,
    )

    n = len(chi)
    if n == 0:
        return np.zeros(0, dtype=float)
    ones = np.ones(n, dtype=float)
    try:
        c_fac = cho_factor(shifted, check_finite=False)
        h_inv_1 = cho_solve(c_fac, ones, check_finite=False)
        denom = float(h_inv_1.sum())
        if abs(denom) > 1e-30:
            y = cho_solve(c_fac, -chi, check_finite=False)
            scale = (float(y.sum()) - q_total) / denom
            return y - scale * h_inv_1
    except LinAlgError:
        pass
    bordered = np.zeros((n + 1, n + 1), dtype=float)
    bordered[:n, :n] = matrix
    bordered[:n, n] = 1.0
    bordered[n, :n] = 1.0
    factor = lu_factor(bordered)
    return lu_solve(factor, np.concatenate([-chi, [q_total]]))[:n]


def _solve_constrained_iterative(
    matrix: np.ndarray,
    shifted: np.ndarray,
    diag: np.ndarray,
    chi: np.ndarray,
    q_total: float,
    guess: np.ndarray | None,
) -> np.ndarray:
    """Projected PCG -> PMINRES -> dense fallback for ``H q + mu 1 = -chi``."""
    from arrayff.models.electrostatics.model import (
        _numpy_projected_pcg,
        _numpy_projected_pminres,
    )

    n = len(chi)
    if n == 0:
        return np.zeros(0, dtype=float)

    def matvec(v: np.ndarray) -> np.ndarray:
        return shifted @ v

    q, _ = _numpy_projected_pcg(
        matvec, diag, chi, q_total, q0=guess, rtol=1e-12
    )
    res = -chi - shifted @ q
    res -= float(res.mean())
    scale = max(1.0, float(np.linalg.norm(chi - float(chi.mean()))))
    if not np.all(np.isfinite(q)) or float(np.linalg.norm(res)) > 1e-9 * scale:
        q, _ = _numpy_projected_pminres(
            matvec, diag, chi, q_total, q0=guess, rtol=1e-12
        )
        res = -chi - shifted @ q
        res -= float(res.mean())
    if not np.all(np.isfinite(q)) or float(np.linalg.norm(res)) > 1e-8 * scale:
        q = _solve_dense_constrained(matrix, shifted, chi, q_total)
    return q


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


def build_relax_frame(model: Any, atoms: Atoms) -> dict[str, Any]:
    """Precompute core-fixed quantities reused across a ``relax()`` solve."""
    n = len(atoms)
    data = model._element_data(np.asarray(atoms.numbers))
    species = data["species"]
    kernel, solver, kparams, cutoff, reciprocal = model._coulomb_setup(atoms)
    cores = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    sites = np.concatenate([species, species])
    # pair_terms only reads ``reciprocal`` from its Neighbors argument.
    context = Neighbors(
        pairs=None,  # type: ignore[arg-type]
        reciprocal=reciprocal,
    )
    # Precompute symmetric (S, S) reduced Gaussian exponent matrix once.
    alpha_el = np.asarray(kparams["alpha"], dtype=np.float64)
    beta_ss = np.sqrt(
        (alpha_el[:, None] * alpha_el[None, :])
        / (alpha_el[:, None] + alpha_el[None, :])
    )
    ewald_alpha = (
        float(reciprocal.alpha) if reciprocal is not None else None
    )
    ewald_rc = (
        getattr(reciprocal, "cutoff", None)
        if reciprocal is not None
        else None
    )
    # Build core-core Coulomb matrix on the N-site atoms (4x fewer edges than
    # the 2N core+shell table) using NeighborCache + canonical half-edges.
    if cutoff is None:
        s_c, t_c = np.triu_indices(n, k=1)
        s_c = s_c.astype(np.int64)
        t_c = t_c.astype(np.int64)
        if s_c.size > 0:
            vecs_c = cores[t_c] - cores[s_c]
            distance = np.sqrt(np.einsum("ij,ij->i", vecs_c, vecs_c))
            phi, _ = _pqeq_pair_terms_numpy(
                distance,
                species[s_c],
                species[t_c],
                beta_ss,
                ewald_alpha,
                ewald_rc,
                with_derivative=False,
            )
            half_m = np.bincount(
                s_c * n + t_c, weights=phi, minlength=n * n
            ).reshape(n, n)
            coulomb = half_m + half_m.T
        else:
            coulomb = np.zeros((n, n), dtype=float)
    else:
        core_pairs = model._core_neighbors.get(
            atoms,
            float(cutoff),
            lambda radius: NeighborEdgeList.from_ase(atoms, radius),
            (solver.name,),
        )
        half_core = half_edge_table(core_pairs)
        use_half_c = half_core is not None
        c_tbl = half_core if half_core is not None else core_pairs
        s_c = np.asarray(c_tbl.source)
        t_c = np.asarray(c_tbl.target)
        if s_c.size > 0:
            vecs_c = cores[t_c] - cores[s_c]
            sx = np.asarray(c_tbl.shift_x)
            sy = np.asarray(c_tbl.shift_y)
            sz = np.asarray(c_tbl.shift_z)
            nz = np.flatnonzero((sx != 0) | (sy != 0) | (sz != 0))
            if nz.size > 0:
                vecs_c[nz] += (
                    np.column_stack((sx[nz], sy[nz], sz[nz])).astype(float)
                    @ cell
                )
            d2_c = np.einsum("ij,ij->i", vecs_c, vecs_c)
            if model.site_skin > 0.0:
                keep_c = d2_c <= float(cutoff) ** 2
                if not keep_c.all():
                    s_c = s_c[keep_c]
                    t_c = t_c[keep_c]
                    d2_c = d2_c[keep_c]
            if s_c.size > 0:
                distance = np.sqrt(d2_c)
                phi, _ = _pqeq_pair_terms_numpy(
                    distance,
                    species[s_c],
                    species[t_c],
                    beta_ss,
                    ewald_alpha,
                    ewald_rc,
                    with_derivative=False,
                )
                flat_c = s_c * n + t_c
                if use_half_c:
                    half_m = np.bincount(
                        flat_c, weights=phi, minlength=n * n
                    ).reshape(n, n)
                    coulomb = half_m + half_m.T
                else:
                    coulomb = np.bincount(
                        flat_c, weights=phi, minlength=n * n
                    ).reshape(n, n)
            else:
                coulomb = np.zeros((n, n), dtype=float)
        else:
            coulomb = np.zeros((n, n), dtype=float)
    frame: dict[str, Any] = {
        "atoms": atoms,
        "n": n,
        "species": species,
        "sites": sites,
        "kernel": kernel,
        "solver": solver,
        "kparams": kparams,
        "beta_ss": beta_ss,
        "ewald_alpha": ewald_alpha,
        "ewald_rc": ewald_rc,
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
        coulomb += _numpy_sym_gram(cos, sin, weight, volume)
        background = np.pi / (volume * alpha * alpha)
        self_term = 2.0 * alpha / _SQRT_PI
        coulomb -= background
        coulomb[np.diag_indices(n)] -= self_term
        frame["lattice"] = (k, weight, volume, cos, sin, background, self_term)
    frame["coulomb"] = coulomb
    matrix = model.ke * coulomb
    matrix[np.diag_indices(n)] += frame["hardness"]
    frame["matrix"] = matrix
    ones = np.ones(n)
    use_dense = model.solver_method in ("auto", "dense")
    frame["use_dense"] = use_dense
    # Lift the rank-1 uniform Ewald background along 1 1^T so H + t 1 1^T is
    # well-conditioned without changing the sum(q) = q_total constrained solve.
    mean_diag = float(np.abs(np.diag(matrix)).mean()) if n > 0 else 1.0
    mean_all = float(matrix.mean()) if n > 0 else 0.0
    shift_r1 = (
        max(0.0, (max(1.0, mean_diag) - n * mean_all) / n) if n > 0 else 0.0
    )
    shifted = matrix + shift_r1 if shift_r1 > 0.0 else matrix
    frame["shifted_matrix"] = shifted
    if use_dense:
        from scipy.linalg import (
            LinAlgError,
            cho_factor,
            cho_solve,
            lu_factor,
            lu_solve,
        )

        try:
            c_fac = cho_factor(shifted, check_finite=False)
            h_inv_1 = cho_solve(c_fac, ones, check_finite=False)
            denom = float(h_inv_1.sum())

            def _solve_cho(chi: np.ndarray) -> np.ndarray:
                y = cho_solve(c_fac, -chi, check_finite=False)
                scale = (float(y.sum()) - model.q_total) / denom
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
                factor, np.concatenate([-chi, [model.q_total]])
            )[:n]
    else:
        frame["diag"] = np.maximum(np.abs(np.diag(shifted)), 1e-12)
    return frame


def shell_pairs(
    model: Any,
    frame: dict[str, Any],
    positions: np.ndarray,
    *,
    half: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(source, target, vectors)`` of the filtered pairs touching a shell."""
    atoms = frame["atoms"]
    n = frame["n"]
    cutoff = frame["cutoff"]
    cur_cell = np.asarray(atoms.cell.array, dtype=float)
    cur_pbc = np.asarray(atoms.pbc, dtype=bool)
    cache_key = "shell_rows_half" if half else "shell_rows"
    model_cache: dict[bool, tuple[Any, ...]] | None = getattr(
        model, "_shell_rows_cache", None
    )
    rows = frame.get(cache_key)
    if rows is None and model_cache is not None:
        cand = model_cache.get(half)
        if (
            cand is not None
            and len(cand) == 9
            and cand[6] == n
            and np.array_equal(cand[7], cur_cell)
            and np.array_equal(cand[8], cur_pbc)
        ):
            rows = cand
            frame[cache_key] = rows
    if (
        rows is not None
        and rows[4] is not None
        and rows[0][1] == model._site_neighbors.version
        and np.array_equal(rows[7], cur_cell)
        and np.array_equal(rows[8], cur_pbc)
    ):
        diff = positions - rows[4]
        if (
            len(diff) == 0
            or float(np.einsum("ij,ij->i", diff, diff).max()) <= rows[5]
        ):
            _, source, target, offset, _, _, _, _, _ = rows
            vectors = positions[target] - positions[source] + offset
            if cutoff is not None and model.site_skin > 0.0:
                keep = np.einsum("ij,ij->i", vectors, vectors) <= cutoff**2
                if not keep.all():
                    return source[keep], target[keep], vectors[keep]
            return source, target, vectors
    pairs, _ = model._cached_site_pairs(
        atoms, positions, cutoff, frame["solver"].name
    )
    tag = (id(pairs), model._site_neighbors.version)
    if (
        rows is None
        or rows[0] != tag
        or not np.array_equal(rows[7], cur_cell)
        or not np.array_equal(rows[8], cur_pbc)
    ):
        source = np.asarray(pairs.source)
        target = np.asarray(pairs.target)
        sx = np.asarray(pairs.shift_x)
        sy = np.asarray(pairs.shift_y)
        sz = np.asarray(pairs.shift_z)
        partner = np.concatenate([np.arange(n) + n, np.arange(n)])
        own = (partner[source] == target) & (sx == 0) & (sy == 0) & (sz == 0)
        touch = ((source >= n) | (target >= n)) & ~own
        if half:
            pos_shift = (
                (sx > 0)
                | ((sx == 0) & (sy > 0))
                | ((sx == 0) & (sy == 0) & (sz > 0))
            )
            is_canon = (source < target) | ((source == target) & pos_shift)
            touch = touch & is_canon
        src_t = source[touch]
        tgt_t = target[touch]
        offset = (
            np.column_stack((sx[touch], sy[touch], sz[touch])).astype(float)
            @ cur_cell
        )
        ref_pos = (
            model._site_neighbors._positions
            if model.site_skin > 0.0
            and model._site_neighbors._positions is not None
            else None
        )
        # Deduct cumulative wrap drift already spent in NeighborCache.
        rem_skin = max(
            0.0, 0.5 * model.site_skin - float(model._site_neighbors._drift)
        )
        limit2 = rem_skin * rem_skin
        rows = (
            tag,
            src_t,
            tgt_t,
            offset,
            ref_pos,
            limit2,
            n,
            cur_cell.copy(),
            cur_pbc.copy(),
        )
        frame[cache_key] = rows
        if model_cache is not None:
            model_cache[half] = rows
    _, source, target, offset, _, _, _, _, _ = rows
    vectors = positions[target] - positions[source] + offset
    if cutoff is not None and model.site_skin > 0.0:
        keep = np.einsum("ij,ij->i", vectors, vectors) <= cutoff**2
        if not keep.all():
            return source[keep], target[keep], vectors[keep]
    return source, target, vectors


def relax_trial(
    model: Any, frame: dict[str, Any], displacement: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """``(energy, charges, shell gradient, preconditioner)`` at ``u``."""
    atoms = frame["atoms"]
    n = frame["n"]
    zeta = frame["zeta"]
    sites = frame["sites"]
    cores = frame["cores"]
    shells = cores + displacement
    positions = np.vstack([cores, shells])
    source, target, vectors = shell_pairs(model, frame, positions, half=True)
    distance = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    if distance.size > 0:
        phi, dphi_opt = _pqeq_pair_terms_numpy(
            distance,
            sites[source],
            sites[target],
            frame["beta_ss"],
            frame["ewald_alpha"],
            frame["ewald_rc"],
            with_derivative=True,
        )
        assert dphi_opt is not None
        dphi = dphi_opt
    else:
        phi = np.empty((0,), dtype=float)
        dphi = np.empty((0,), dtype=float)
    # Canonical half-pairs touching a shell:
    # - mixed (source < n, target >= n): each core-shell pair appears once.
    # - pair_ss (source >= n, target >= n): each unordered shell-shell pair
    #   appears once, so its contribution to w = Z^T M_ss Z is doubled.
    mixed = source < n
    s_m = source[mixed]
    t_m = target[mixed] - n
    v = np.bincount(s_m, weights=phi[mixed] * zeta[t_m], minlength=n)
    pair_ss = ~mixed
    s_ss = source[pair_ss] - n
    t_ss = target[pair_ss] - n
    w = 2.0 * float(np.sum(zeta[s_ss] * zeta[t_ss] * phi[pair_ss]))
    reciprocal = frame["context"].reciprocal
    value, first, second = model._intra_terms(atoms, displacement, reciprocal)
    v = v + value * zeta
    lattice = frame["lattice"]
    cos_s = sin_s = shell_cos = shell_sin = None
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
        w += float(np.sum(weight * (shell_cos**2 + shell_sin**2)) / volume)
        w -= background * total**2 + self_term * float(zeta @ zeta)
    coulomb = frame["coulomb"]
    chi = frame["chi"] + model.ke * (coulomb @ zeta - v)
    if model.field is not None:
        chi = chi - cores @ model.field
    if frame.get("use_dense", model.solver_method in ("auto", "dense")):
        charges = frame["solve"](chi)
    else:
        guess = None
        if model._warm is not None and len(model._warm) == n:
            guess = model._warm
        shifted = frame.get("shifted_matrix", frame["matrix"])
        charges = _solve_constrained_iterative(
            frame["matrix"],
            shifted,
            frame["diag"],
            chi,
            model.q_total,
            guess,
        )
        model._warm = charges.copy()
    core_q = charges + zeta
    energy = float(
        frame["chi"] @ charges + 0.5 * frame["hardness"] @ charges**2
    )
    energy += 0.5 * float(frame["spring"] @ np.sum(displacement**2, axis=1))
    energy += 0.5 * model.ke * (
        float(core_q @ coulomb @ core_q) - 2.0 * float(core_q @ v) + w
    )
    if model.field is not None:
        energy -= float(core_q @ (cores @ model.field))
        energy += float(zeta @ (shells @ model.field))
    # Coulomb force on the shells at fixed charges from canonical half-pairs.
    force = np.zeros((n, 3), dtype=float)
    if s_m.size > 0:
        coeff_m = (
            model.ke
            * core_q[s_m]
            * (-zeta[t_m])
            * dphi[mixed]
            / distance[mixed]
        )
        force -= _np_scatter_add_3d(coeff_m[:, None] * vectors[mixed], t_m, n)
    if s_ss.size > 0:
        coeff_ss = (
            model.ke
            * zeta[s_ss]
            * zeta[t_ss]
            * dphi[pair_ss]
            / distance[pair_ss]
        )
        g_ss = coeff_ss[:, None] * vectors[pair_ss]
        force += _np_scatter_add_3d(g_ss, s_ss, n) - _np_scatter_add_3d(
            g_ss, t_ss, n
        )
    if lattice is not None:
        assert cos_s is not None and sin_s is not None
        assert shell_cos is not None and shell_sin is not None
        k, weight, volume, cos_c, sin_c, _, _ = lattice
        total_cos = core_q @ cos_c - shell_cos
        total_sin = core_q @ sin_c - shell_sin
        term = -zeta[:, None] * (
            sin_s * total_cos[None, :] - cos_s * total_sin[None, :]
        )
        force = force + model.ke * ((term * weight[None, :]) @ k) / volume
    norm = np.linalg.norm(displacement, axis=1)
    safe = np.where(norm > 1e-12, norm, 1.0)
    unit = np.where(norm[:, None] > 1e-12, displacement / safe[:, None], 0)
    pair = model.ke * core_q * (-zeta)
    spring = frame["spring"]
    gradient = (
        -force
        + spring[:, None] * displacement
        + (pair * first)[:, None] * unit
    )
    if model.field is not None:
        gradient = gradient + zeta[:, None] * model.field
    stiffness = np.maximum(spring + pair * second, 0.1 * spring)
    return energy, charges, gradient, stiffness


def relax_shells(model: Any, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
    """Joint L-BFGS charge/shell minimisation returning ``(charges, u)``."""
    if model.field is not None and np.asarray(atoms.pbc).any():
        raise ValueError("an external field is only supported for clusters")
    if len(atoms) == 0:
        empty_q = np.zeros(0, dtype=float)
        empty_u = np.zeros((0, 3), dtype=float)
        model.iterations = 0
        model.shell_displacements = empty_u.copy()
        model._last_relaxed_energy = 0.0
        return empty_q, empty_u
    frame = model._relax_frame(atoms)
    # Warm-start shell offsets from previous converged step when atoms only
    # moved slightly (same species, cell, PBC and max core drift < 0.5 A).
    displacement = np.zeros((len(atoms), 3), dtype=float)
    prev_u = getattr(model, "shell_displacements", None)
    prev_cores = getattr(model, "_warm_cores", None)
    prev_nums = getattr(model, "_warm_numbers", None)
    prev_cell = getattr(model, "_warm_cell", None)
    prev_pbc = getattr(model, "_warm_pbc", None)
    cur_nums = np.asarray(atoms.numbers)
    cur_cell = np.asarray(atoms.cell.array, dtype=float)
    cur_pbc = np.asarray(atoms.pbc, dtype=bool)
    if (
        prev_u is not None
        and prev_cores is not None
        and prev_nums is not None
        and prev_cell is not None
        and prev_pbc is not None
        and prev_u.shape == (len(atoms), 3)
        and prev_cores.shape == frame["cores"].shape
        and np.array_equal(prev_nums, cur_nums)
        and np.array_equal(prev_pbc, cur_pbc)
        and np.allclose(prev_cell, cur_cell, atol=0.2, rtol=0.02)
        and np.all(np.isfinite(prev_u))
        and (prev_u.size == 0 or float(np.max(np.abs(prev_u))) < 0.25)
    ):
        core_diff = frame["cores"] - prev_cores
        if float(np.max(np.abs(core_diff))) < 0.5:
            displacement = prev_u.copy()
    energy, charges, gradient, hessian = model._relax_trial(
        frame, displacement
    )
    history: list[tuple[np.ndarray, np.ndarray, float]] = []
    model.iterations = 0
    ewald_floor = (
        0.0
        if frame["lattice"] is None
        else 100.0
        * float(model._ewald.accuracy)
        * max(1.0, float(np.max(frame["zeta"])))
    )
    pos_scale = max(
        1.0,
        float(np.max(np.abs(frame["cores"]))) if len(atoms) > 0 else 1.0,
    )
    for _ in range(model.max_iter):
        max_grad = float(np.max(np.abs(gradient)))
        if max_grad < model.tol:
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
        step_max = float(np.max(np.abs(step))) if step.size > 0 else 0.0
        scale = 1.0
        trial = displacement
        trial_energy = energy
        trial_charges = charges
        trial_gradient = gradient
        trial_hessian = hessian
        accepted = False
        for ls_it in range(30):
            if (
                ls_it > 0
                and not resolvable
                and scale * step_max < 1e-15 * pos_scale
            ):
                break
            trial = displacement - scale * step
            (
                trial_energy,
                trial_charges,
                trial_gradient,
                trial_hessian,
            ) = model._relax_trial(frame, trial)
            if resolvable:
                if trial_energy <= energy + 1e-4 * scale * slope:
                    accepted = True
                    break
            elif float(np.linalg.norm(trial_gradient)) < norm:
                accepted = True
                break
            scale *= 0.5
        if (
            not accepted
            and not resolvable
            and max_grad <= max(model.tol, ewald_floor)
        ):
            break
        s = (trial - displacement).ravel()
        y = (trial_gradient - gradient).ravel()
        curvature = float(s @ y)
        scale_sy = float(np.linalg.norm(s) * np.linalg.norm(y))
        if curvature > 1e-16 * scale_sy:
            history.append((s, y, 1.0 / curvature))
            del history[:-_LBFGS_MEMORY]
        displacement, energy, charges = trial, trial_energy, trial_charges
        gradient, hessian = trial_gradient, trial_hessian
        model.iterations += 1
    else:
        raise RuntimeError(
            f"PQEq did not converge in {model.max_iter} iterations "
            f"(max |shell gradient| = {np.max(np.abs(gradient)):.3e})"
        )
    model.shell_displacements = displacement.copy()
    model._warm_cores = frame["cores"].copy()
    model._warm_numbers = cur_nums.copy()
    model._warm_cell = cur_cell.copy()
    model._warm_pbc = cur_pbc.copy()
    model._last_relaxed_energy = float(energy)
    return charges, displacement


def forces_and_stress(
    model: Any,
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
    system, nbrs, kernel, params, solver = model._ghost(atoms, displacement)
    sites = model._site_charges(atoms, charges)
    half_tbl = half_edge_table(nbrs.pairs)
    is_half = half_tbl is not None
    view = pair_view(system, half_tbl if is_half else nbrs.pairs)
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    alpha_el = np.asarray(params["alpha"], dtype=np.float64)
    beta_ss = np.sqrt(
        (alpha_el[:, None] * alpha_el[None, :])
        / (alpha_el[:, None] + alpha_el[None, :])
    )
    recip = nbrs.reciprocal
    ewald_alpha = float(recip.alpha) if recip is not None else None
    ewald_rc = getattr(recip, "cutoff", None) if recip is not None else None
    _, dphi_opt = _pqeq_pair_terms_numpy(
        np.asarray(view.r, dtype=np.float64),
        np.asarray(si),
        np.asarray(sj),
        beta_ss,
        ewald_alpha,
        ewald_rc,
        with_derivative=True,
    )
    assert dphi_opt is not None
    dphi = dphi_opt
    product = view.gather_i(sites) * view.gather_j(sites)
    coefficient = model.ke * product * dphi / view.r
    lattice_f, lattice_v = solver.lattice_derivatives(
        sites,
        system,
        nbrs,
        want_forces=want_forces,
        want_stress=need_stress,
    )
    n = len(atoms)
    g_vec = coefficient[:, None] * view.vectors if is_half else None
    forces: np.ndarray | None = None
    if want_forces:
        if is_half:
            assert g_vec is not None
            site_f = _np_scatter_add_3d(
                g_vec, view.centre, 2 * n
            ) - _np_scatter_add_3d(g_vec, view.neighbour, 2 * n)
        else:
            site_f = np.asarray(to_numpy(view.forces(coefficient)), dtype=float)
        if lattice_f is not None:
            site_f = site_f + model.ke * np.asarray(
                to_numpy(lattice_f), dtype=float
            )
        forces = site_f[:n] + site_f[n:]
        if model.field is not None:
            forces = forces + charges[:, None] * model.field
    stress: np.ndarray | None = None
    if want_stress:
        if not periodic:
            stress = np.zeros((1, 3, 3))
        else:
            if is_half:
                assert g_vec is not None
                virial = g_vec.T @ view.vectors
            else:
                virial = np.asarray(
                    to_numpy(view.virial(coefficient, system))
                )[0]
            if lattice_v is not None:
                virial = virial + model.ke * np.asarray(to_numpy(lattice_v))
            _value, first, _ = model._intra(atoms, displacement, nbrs)
            distance = np.linalg.norm(displacement, axis=1)
            safe = np.where(distance > 1e-12, distance, 1.0)
            pair = model.ke * sites[:n] * sites[n:] * first / safe
            own = np.where(distance > 1e-12, pair, 0.0)
            data = model._element_data(np.asarray(atoms.numbers))
            spring = data["spring"][data["species"]]
            weight = own + spring
            virial = virial + np.einsum(
                "n,ni,nj->ij", weight, displacement, displacement
            )
            virial = 0.5 * (virial + virial.T)
            stress = (virial / float(atoms.get_volume())).reshape(1, 3, 3)
    return forces, stress


def strain_difference(
    model: Any,
    atoms: Atoms,
    charges: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    """Central-difference strain derivative (reference for the tests)."""
    if not np.asarray(atoms.pbc).all():
        return np.zeros((1, 3, 3))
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
        return model._energy_from(
            scaled, charges, moved, model._matrix(scaled, moved)
        )

    stress = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            high = strained(i, j, step)
            low = strained(i, j, -step)
            stress[i, j] = (high - low) / (2.0 * step) / volume
    return stress.reshape(1, 3, 3)
