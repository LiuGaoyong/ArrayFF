"""Ewald summation for fully periodic cells.

Only the splitting parameter, the real-space cutoff and the *integer*
reciprocal lattice indices are chosen here (in numpy, from the current cell).
The real-space pairs come from a neighbour list; kernels rebuild the actual
vectors from the (possibly traced) cell, so position and strain derivatives
stay exact.
"""

from __future__ import annotations

import dataclasses as dc
from math import log, pi, sqrt
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.models.electrostatics.solvers.base import (
    CoulombSolver,
    ReciprocalLattice,
)

__all__ = ["EwaldSetup", "EwaldSolver", "ewald_setup", "reciprocal_indices"]

_SQRT_PI = sqrt(pi)


@dc.dataclass(frozen=True)
class EwaldSetup:
    """Splitting parameter, cutoffs and reciprocal indices of an Ewald sum.

    Attributes
    ----------
    alpha:
        Ewald splitting parameter in 1/Angstrom.
    cutoff:
        Real-space cutoff in Angstrom (the neighbour-list radius).
    kcut:
        Reciprocal-space cutoff in 1/Angstrom.
    kvectors:
        ``(K, 3)`` integer reciprocal lattice indices, origin excluded.
    """

    alpha: float
    cutoff: float
    kcut: float
    kvectors: np.ndarray


def reciprocal_indices(cell: np.ndarray, kcut: float) -> np.ndarray:
    """Half-space integer ``m`` with ``0 < |2 pi m @ inv(cell).T| <= kcut``.

    Only one vector from each ``(m, -m)`` inversion pair is kept (the
    lexicographically positive half-space); the reciprocal weight is doubled
    in :meth:`EwaldSolver._reciprocal` accordingly.
    """
    cell = np.asarray(cell, dtype=float)
    extent = np.ceil(kcut * np.linalg.norm(cell, axis=1) / (2.0 * pi))
    axes = [np.arange(-int(n), int(n) + 1) for n in extent]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    half = (
        (grid[:, 0] > 0)
        | ((grid[:, 0] == 0) & (grid[:, 1] > 0))
        | ((grid[:, 0] == 0) & (grid[:, 1] == 0) & (grid[:, 2] > 0))
    )
    grid = grid[half]
    k = 2.0 * pi * grid @ np.linalg.inv(cell).T
    norm = np.linalg.norm(k, axis=1)
    return grid[norm <= kcut]


def ewald_setup(
    cell: np.ndarray,
    *,
    accuracy: float = 1e-6,
    real_cutoff: float = 10.0,
    extra_cutoff: float = 0.0,
) -> EwaldSetup:
    """Choose ``alpha`` and the k-space indices for a target accuracy.

    ``erfc(alpha * r_c)`` and ``exp(-k_c^2 / 4 alpha^2)`` are both about
    ``accuracy``.  ``extra_cutoff`` widens the real-space radius for
    additional short-range terms (e.g. the shielding correction).
    """
    if not 0.0 < accuracy < 1.0:
        raise ValueError("accuracy must be in (0, 1)")
    if real_cutoff <= 0.0:
        raise ValueError("real_cutoff must be positive")
    s = sqrt(-log(accuracy))
    alpha = s / real_cutoff
    kcut = 2.0 * alpha * s
    return EwaldSetup(
        alpha=alpha,
        cutoff=max(real_cutoff, extra_cutoff),
        kcut=kcut,
        kvectors=reciprocal_indices(cell, kcut),
    )


def _numpy_sym_gram(
    cos: np.ndarray, sin: np.ndarray, weight: np.ndarray, volume: float
) -> np.ndarray:
    """``(cos * weight @ cos.T + sin * weight @ sin.T) / volume`` via DSYRK."""
    if cos.shape[0] == 0 or cos.shape[1] == 0:
        return np.zeros((cos.shape[0], cos.shape[0]), dtype=np.float64)
    from scipy.linalg import blas

    blas_any: Any = blas
    dsyrk = blas_any.dsyrk

    sw = np.sqrt(weight)
    out = dsyrk(1.0 / volume, cos * sw, lower=1)
    out = dsyrk(1.0 / volume, sin * sw, beta=1.0, c=out, lower=1, overwrite_c=1)
    # Mirror lower triangle to upper triangle.
    i, j = np.triu_indices(out.shape[0], k=1)
    out[i, j] = out[j, i]
    return out


class EwaldSolver(CoulombSolver):
    """Ewald sum of the ``1/r`` tail plus the kernel remainder.

    Parameters
    ----------
    accuracy:
        Target relative accuracy of the real and reciprocal sums.
    real_cutoff:
        Real-space cutoff of the ``erfc`` term in Angstrom.
    """

    name = "ewald"

    def __init__(self, accuracy: float = 1e-6, real_cutoff: float = 10.0):
        if not 0.0 < accuracy < 1.0:
            raise ValueError("accuracy must be in (0, 1)")
        if real_cutoff <= 0.0:
            raise ValueError("real_cutoff must be positive")
        self.accuracy = float(accuracy)
        self.real_cutoff = float(real_cutoff)

    def _setup(self, atoms: Atoms, kernel: Any) -> EwaldSetup:
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if not pbc.all():
            raise ScopeError("an Ewald sum needs a fully periodic cell")
        if atoms.cell.rank != 3:
            raise ValueError("a periodic system needs a full 3D cell")
        return ewald_setup(
            np.asarray(atoms.cell.array, dtype=float),
            accuracy=self.accuracy,
            real_cutoff=self.real_cutoff,
            extra_cutoff=kernel.remainder_cutoff(self.accuracy),
        )

    def pair_cutoff(self, atoms: Atoms, kernel: Any) -> float | None:
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if not pbc.all():
            raise ScopeError("an Ewald sum needs a fully periodic cell")
        if atoms.cell.rank != 3:
            raise ValueError("a periodic system needs a full 3D cell")
        return max(self.real_cutoff, kernel.remainder_cutoff(self.accuracy))

    def prepare(self, atoms: Atoms, kernel: Any) -> ReciprocalLattice:
        setup = self._setup(atoms, kernel)
        return ReciprocalLattice(
            kvectors=setup.kvectors.astype(float),
            alpha=setup.alpha,
            cutoff=setup.cutoff,
        )

    # -- kernels ---------------------------------------------------------------
    def pair_terms(
        self, r, si, sj, kernel, params, nbrs, *, with_derivative: bool = True
    ):
        alpha = nbrs.reciprocal.alpha
        erfc = do("scipy.special.erfc", alpha * r)
        phi = erfc / r
        rest, d_rest = kernel.remainder(
            r, si, sj, params, with_derivative=with_derivative
        )
        val = phi + rest
        rc = getattr(nbrs.reciprocal, "cutoff", None)
        inside = r <= rc if rc is not None else None
        if inside is not None:
            val = do("where", inside, val, 0.0)
        if not with_derivative:
            return val, None
        dphi = -2.0 * alpha / _SQRT_PI * do(
            "exp", -((alpha * r) ** 2)
        ) / r - erfc / (r * r)
        dval = dphi + d_rest
        if inside is not None:
            dval = do("where", inside, dval, 0.0)
        return val, dval

    @staticmethod
    def _reciprocal(
        cell: Any, kvectors: Any, alpha: float
    ) -> tuple[Any, Any, Any]:
        """Return ``k (K, 3)``, ``|k|^2`` and half-space weight ``2 A(k)``."""
        reciprocal = 2.0 * pi * do("transpose", do("linalg.inv", cell))
        k = do("matmul", kvectors, reciprocal)
        k2 = do("sum", k * k, axis=-1)
        weight = 8.0 * pi * do("exp", -k2 / (4.0 * alpha * alpha)) / k2
        return k, k2, weight

    def _structure(self, system: System, nbrs: Any):
        if system.n_graphs != 1:
            raise ScopeError("Ewald sums are evaluated one structure at a time")
        cell = system.cell[0]
        alpha = nbrs.reciprocal.alpha
        k, k2, weight = self._reciprocal(cell, nbrs.reciprocal.kvectors, alpha)
        phase = do("matmul", system.positions, do("transpose", k))
        volume = do("abs", do("linalg.det", cell))
        return alpha, k, k2, weight, do("cos", phase), do("sin", phase), volume

    def _lattice_from_structure(
        self, structure: Any, system: System
    ) -> Any:
        alpha, _, _, weight, cos, sin, volume = structure
        if (
            type(cos) is np.ndarray
            and type(sin) is np.ndarray
            and type(weight) is np.ndarray
            and cos.dtype == np.float64
        ):
            matrix = _numpy_sym_gram(cos, sin, weight, float(volume))
            matrix -= pi / (float(volume) * alpha * alpha)
            matrix[np.diag_indices(system.n_atoms)] -= (
                2.0 * alpha / _SQRT_PI
            )
            return matrix
        reciprocal = do("matmul", cos * weight, do("transpose", cos)) + do(
            "matmul", sin * weight, do("transpose", sin)
        )
        matrix = reciprocal / volume
        # Neutralising background (a constant once sum(q) is fixed).
        matrix = matrix - pi / (volume * alpha * alpha)
        n = system.n_atoms
        self_term = do("ones", (n,), like=system.positions) * (
            2.0 * alpha / _SQRT_PI
        )
        return matrix - do("diag", self_term)

    def lattice_matrix(self, system: System, nbrs: Any) -> Any:
        return self._lattice_from_structure(
            self._structure(system, nbrs), system
        )

    def lattice_matrix_and_structure(
        self, system: System, nbrs: Any
    ) -> tuple[Any, Any]:
        structure = self._structure(system, nbrs)
        return self._lattice_from_structure(structure, system), structure

    def lattice_operator(
        self, system: System, nbrs: Any
    ) -> tuple[Any, Any, Any]:
        """Matrix-free ``(matvec, diag_scalar, structure)`` lattice sum."""
        structure = self._structure(system, nbrs)
        alpha, _, _, weight, cos, sin, volume = structure
        inv_vol = 1.0 / volume
        w_vol = weight * inv_vol
        bg_coeff = pi / (volume * alpha * alpha)
        self_coeff = 2.0 * alpha / _SQRT_PI
        diag_scalar = do("sum", w_vol) - bg_coeff - self_coeff

        def matvec(v: Any) -> Any:
            cos_v = do("matmul", v, cos)
            sin_v = do("matmul", v, sin)
            recip = do("matmul", cos, cos_v * w_vol) + do(
                "matmul", sin, sin_v * w_vol
            )
            return recip - bg_coeff * do("sum", v) - self_coeff * v

        return matvec, diag_scalar, structure

    def lattice_derivatives(
        self,
        q: Any,
        system: System,
        nbrs: Any,
        *,
        want_forces: bool,
        want_stress: bool,
        structure: Any = None,
    ) -> tuple[Any, Any]:
        if structure is None:
            structure = self._structure(system, nbrs)
        alpha, k, k2, weight, cos, sin, volume = structure
        cos_q = do("matmul", q, cos)
        sin_q = do("matmul", q, sin)
        forces = None
        if want_forces:
            wk_cos = (weight * cos_q)[:, None] * k
            wk_sin = (weight * sin_q)[:, None] * k
            forces = (q[:, None] / volume) * (
                do("matmul", sin, wk_cos) - do("matmul", cos, wk_sin)
            )
        virial = None
        if want_stress:
            e_k = 0.5 * weight * (cos_q**2 + sin_q**2) / volume
            eye = do("eye", 3, like=system.positions)
            factor = 2.0 * e_k * (1.0 / k2 + 1.0 / (4.0 * alpha**2))
            virial = do("einsum", "k,ki,kj->ij", factor, k, k)
            virial = virial - do("sum", e_k) * eye
            total = do("sum", q)
            background = -0.5 * pi * total**2 / (volume * alpha**2)
            virial = virial - background * eye
        return forces, virial
