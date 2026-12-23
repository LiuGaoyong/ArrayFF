"""Smooth Particle Mesh Ewald (SPME) solver for periodic cells.

Implements the Essmann et al. (JCP 103, 8577, 1995) cardinal cubic B-spline
SPME reciprocal sum using 3D real FFTs (``fft.rfftn`` / ``fft.irfftn``)
dispatched through :func:`arrayff.core.dispatch.do`.  Complexity is
``O(N log N)`` per matrix-vector product, pairing with matrix-free iterative
charge solvers (``solver_method="minres"`` or ``"cg"``) for large periodic
systems.
"""

from __future__ import annotations

import dataclasses as dc
import warnings
from math import ceil, log, pi, sqrt
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.exceptions import AccuracyWarning, ScopeError
from arrayff.core.system import System
from arrayff.core.tree import static_field
from arrayff.models.electrostatics.solvers.base import (
    CoulombSolver,
    ReciprocalLattice,
)

__all__ = ["PMESetup", "PMESolver", "pme_setup"]

_SQRT_PI = sqrt(pi)
#: Maximum total FFT grid points before capping with an AccuracyWarning.
_PME_MAX_GRID_POINTS = 256**3


def _prev_smooth_even(n: int) -> int:
    """Largest even 5-smooth integer ``<= n`` (at least 8)."""
    candidate = max(int(n), 8)
    if candidate % 2 != 0:
        candidate -= 1
    while candidate > 8:
        m = candidate
        for prime in (2, 3, 5):
            while m % prime == 0:
                m //= prime
        if m == 1:
            return candidate
        candidate -= 2
    return 8


def _next_smooth_even(n: int) -> int:
    """Smallest even 5-smooth integer ``>= n`` (factors 2, 3, 5 only)."""
    candidate = max(int(n), 8)
    if candidate % 2 != 0:
        candidate += 1
    while True:
        m = candidate
        for prime in (2, 3, 5):
            while m % prime == 0:
                m //= prime
        if m == 1:
            return candidate
        candidate += 2


@dc.dataclass(frozen=True)
class PMELattice(ReciprocalLattice):
    """Reciprocal mesh metadata for one SPME evaluation.

    ``kvectors`` holds the integer frequency grid ``(Mx, My, Mz, 3)`` (as
    floats) for ``rfftn``; ``b_mod`` holds ``|b_x|^2 |b_y|^2 |b_z|^2``
    and ``rfft_mult`` holds the Hermitian multiplicity (1 or 2) along ``Mz``.
    """

    mesh: tuple[int, int, int] = static_field(default=(8, 8, 8))
    b_mod: Any = None
    rfft_mult: Any = None


@dc.dataclass(frozen=True)
class PMESetup:
    """Splitting parameter, real-space cutoff and FFT mesh of a PME sum."""

    alpha: float
    cutoff: float
    mesh: tuple[int, int, int]


def pme_setup(
    cell: np.ndarray,
    *,
    accuracy: float = 1e-6,
    real_cutoff: float = 10.0,
    extra_cutoff: float = 0.0,
    grid_spacing: float | None = None,
) -> PMESetup:
    """Choose ``alpha`` and a 5-smooth FFT mesh for ``cell``."""
    if not 0.0 < accuracy < 1.0:
        raise ValueError("accuracy must be in (0, 1)")
    if real_cutoff <= 0.0:
        raise ValueError("real_cutoff must be positive")
    s = sqrt(-log(accuracy))
    alpha = s / real_cutoff
    if grid_spacing is None:
        # Monotonic 4th-order SPME dimensionless grid spacing h * alpha.
        h_alpha = min(0.5, 4.5 * (accuracy**0.25))
        spacing = h_alpha / alpha
    else:
        if grid_spacing <= 0.0:
            raise ValueError("grid_spacing must be positive")
        spacing = float(grid_spacing)
    lengths = np.linalg.norm(np.asarray(cell, dtype=float), axis=1)
    mesh = [
        _next_smooth_even(ceil(float(L) / spacing)) for L in lengths
    ]
    total_pts = mesh[0] * mesh[1] * mesh[2]
    if total_pts > _PME_MAX_GRID_POINTS:
        shrink = (_PME_MAX_GRID_POINTS / float(total_pts)) ** (1.0 / 3.0)
        capped = [_prev_smooth_even(int(m * shrink)) for m in mesh]
        warnings.warn(
            f"PME mesh {tuple(mesh)} ({total_pts:,} grid points) exceeds "
            f"the {_PME_MAX_GRID_POINTS:,} point limit; capping to "
            f"{tuple(capped)} (pass grid_spacing explicitly to override).",
            AccuracyWarning,
            stacklevel=2,
        )
        mesh = capped
    return PMESetup(
        alpha=alpha,
        cutoff=max(real_cutoff, extra_cutoff),
        mesh=(mesh[0], mesh[1], mesh[2]),
    )


def _cubic_cardinal_bspline(w: Any) -> tuple[Any, Any]:
    """Cardinal cubic B-spline ``M_4(w + a)`` and ``M_4'(w + a)`` for a=0..3."""
    w2 = w * w
    w3 = w2 * w
    om = 1.0 - w
    om2 = om * om
    m0 = w3 / 6.0
    m1 = (-3.0 * w3 + 3.0 * w2 + 3.0 * w + 1.0) / 6.0
    m2 = (3.0 * w3 - 6.0 * w2 + 4.0) / 6.0
    m3 = (om2 * om) / 6.0
    dm0 = 0.5 * w2
    dm1 = -1.5 * w2 + w + 0.5
    dm2 = 1.5 * w2 - 2.0 * w
    dm3 = -0.5 * om2
    return (
        do("stack", [m0, m1, m2, m3], axis=-1),
        do("stack", [dm0, dm1, dm2, dm3], axis=-1),
    )


def _b_mod_1d(n: int, rfft: bool = False) -> np.ndarray:
    """``1 / |b_4(m)|^2`` for cubic cardinal B-spline on grid size ``n``."""
    m = np.fft.rfftfreq(n) * n if rfft else np.fft.fftfreq(n) * n
    denom = (2.0 + np.cos(2.0 * pi * m / n)) / 3.0
    return 1.0 / (denom * denom)


def _mesh_tables(
    mesh: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build integer frequency grid, B-spline modulus and RFFT multiplicity."""
    nx, ny, nz = mesh
    mx = np.fft.fftfreq(nx) * nx
    my = np.fft.fftfreq(ny) * ny
    mz = np.fft.rfftfreq(nz) * nz
    gx, gy, gz = np.meshgrid(mx, my, mz, indexing="ij")
    kvectors = np.stack([gx, gy, gz], axis=-1).astype(float)
    b_mod = (
        _b_mod_1d(nx)[:, None, None]
        * _b_mod_1d(ny)[None, :, None]
        * _b_mod_1d(nz, rfft=True)[None, None, :]
    )
    mult = np.full(len(mz), 2.0, dtype=float)
    mult[0] = 1.0
    if nz % 2 == 0:
        mult[-1] = 1.0
    return kvectors, b_mod, mult


class PMESolver(CoulombSolver):
    """Smooth Particle Mesh Ewald (SPME) solver with cubic B-splines."""

    name = "pme"

    def __init__(
        self,
        accuracy: float = 1e-6,
        real_cutoff: float = 10.0,
        grid_spacing: float | None = None,
    ) -> None:
        if not 0.0 < accuracy < 1.0:
            raise ValueError("accuracy must be in (0, 1)")
        if real_cutoff <= 0.0:
            raise ValueError("real_cutoff must be positive")
        self.accuracy = float(accuracy)
        self.real_cutoff = float(real_cutoff)
        self.grid_spacing = grid_spacing

    def _setup(self, atoms: Atoms, kernel: Any) -> PMESetup:
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if not pbc.all():
            raise ScopeError("a PME sum needs a fully periodic cell")
        if atoms.cell.rank != 3:
            raise ValueError("a periodic system needs a full 3D cell")
        return pme_setup(
            np.asarray(atoms.cell.array, dtype=float),
            accuracy=self.accuracy,
            real_cutoff=self.real_cutoff,
            extra_cutoff=kernel.remainder_cutoff(self.accuracy),
            grid_spacing=self.grid_spacing,
        )

    def pair_cutoff(self, atoms: Atoms, kernel: Any) -> float | None:
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if not pbc.all():
            raise ScopeError("a PME sum needs a fully periodic cell")
        if atoms.cell.rank != 3:
            raise ValueError("a periodic system needs a full 3D cell")
        return max(self.real_cutoff, kernel.remainder_cutoff(self.accuracy))

    def prepare(self, atoms: Atoms, kernel: Any) -> PMELattice:
        setup = self._setup(atoms, kernel)
        kvectors, b_mod, mult = _mesh_tables(setup.mesh)
        return PMELattice(
            kvectors=kvectors,
            alpha=setup.alpha,
            cutoff=setup.cutoff,
            mesh=setup.mesh,
            b_mod=b_mod,
            rfft_mult=mult,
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

    def _structure(self, system: System, nbrs: Any) -> tuple[Any, ...]:
        if system.n_graphs != 1:
            raise ScopeError("PME sums are evaluated one structure at a time")
        lat = nbrs.reciprocal
        cell = system.cell[0]
        inv_cell = do("linalg.inv", cell)
        volume = do("abs", do("linalg.det", cell))
        alpha = lat.alpha
        nx, ny, nz = lat.mesh

        # Reciprocal k-vectors and influence function G(m) on the rfftn grid.
        recip = 2.0 * pi * do("transpose", inv_cell)
        k = do("matmul", lat.kvectors, recip)  # (Nx, Ny, Mz, 3)
        k2 = do("sum", k * k, axis=-1)
        nonzero = k2 > 0.0
        k2_safe = do("where", nonzero, k2, 1.0)
        influence = (
            (4.0 * pi / volume)
            * do("exp", -k2_safe / (4.0 * alpha * alpha))
            / k2_safe
            * lat.b_mod
        )
        influence = do("where", nonzero, influence, 0.0)

        # Fractional grid coordinates u = (r @ inv_cell mod 1) * N.
        frac = do("matmul", system.positions, inv_cell)
        frac = frac - do("floor", frac)
        ux = frac[:, 0] * float(nx)
        uy = frac[:, 1] * float(ny)
        uz = frac[:, 2] * float(nz)

        fx0 = do("floor", ux)
        fy0 = do("floor", uy)
        fz0 = do("floor", uz)
        ix0 = do("astype", fx0, "int64")
        iy0 = do("astype", fy0, "int64")
        iz0 = do("astype", fz0, "int64")
        wx, dwx = _cubic_cardinal_bspline(ux - fx0)
        wy, dwy = _cubic_cardinal_bspline(uy - fy0)
        wz, dwz = _cubic_cardinal_bspline(uz - fz0)

        # Grid indices g_a = (i0 - a) mod N for a = 0..3.
        gx = do(
            "stack", [(ix0 - a) % nx for a in range(4)], axis=-1
        )  # (N, 4)
        gy = do("stack", [(iy0 - a) % ny for a in range(4)], axis=-1)
        gz = do("stack", [(iz0 - a) % nz for a in range(4)], axis=-1)

        # 64-point 3D stencil indices and weights per atom: shape (N, 64).
        flat_idx = do(
            "reshape",
            (gx[:, :, None, None] * ny + gy[:, None, :, None]) * nz
            + gz[:, None, None, :],
            (-1,),
        )
        w3 = do(
            "reshape",
            wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :],
            (-1, 64),
        )
        return (
            alpha,
            inv_cell,
            volume,
            lat.mesh,
            k,
            k2_safe,
            influence,
            lat.rfft_mult,
            flat_idx,
            w3,
            wx,
            wy,
            wz,
            dwx,
            dwy,
            dwz,
        )

    @staticmethod
    def _build_numpy_csr(
        w3: np.ndarray,
        flat_idx: np.ndarray,
        n_atoms: int,
        n_grid: int,
    ) -> tuple[Any, Any]:
        """Build ``(W, W^T)`` CSR matrices for fast C++ spreading/gathering."""
        from scipy.sparse import csr_matrix

        indptr = np.arange(0, (n_atoms + 1) * 64, 64, dtype=np.int32)
        weights = np.ascontiguousarray(w3, dtype=w3.dtype).reshape(-1)
        indices = np.ascontiguousarray(flat_idx, dtype=np.int32)
        w_mat = csr_matrix((weights, indices, indptr), shape=(n_atoms, n_grid))
        return w_mat, w_mat.T.tocsr()

    @staticmethod
    def _spread_and_convolve(
        v: Any,
        flat_idx: Any,
        w3: Any,
        influence: Any,
        mesh: tuple[int, int, int],
        csr_pair: tuple[Any, Any] | None = None,
    ) -> tuple[Any, Any]:
        nx, ny, nz = mesh
        n_grid = nx * ny * nz
        if (
            type(v) is np.ndarray
            and type(influence) is np.ndarray
            and type(w3) is np.ndarray
        ):
            from scipy import fft as sp_fft

            if csr_pair is not None:
                q_grid = csr_pair[1].dot(v).reshape(mesh)
            else:
                q_weighted = (v[:, None] * w3).reshape(-1)
                q_grid = np.bincount(
                    flat_idx, weights=q_weighted, minlength=n_grid
                ).reshape(mesh)
            q_k = sp_fft.rfftn(q_grid)
            phi_grid = sp_fft.irfftn(
                q_k * influence,
                s=mesh,
                axes=(0, 1, 2),
                norm="forward",
                overwrite_x=True,
            )
            return q_k, phi_grid
        q_weighted = do("reshape", v[:, None] * w3, (-1,))
        q_grid = do("reshape", segment_sum(q_weighted, flat_idx, n_grid), mesh)
        q_k = do("fft.rfftn", q_grid)
        if nz % 2 == 0:
            phi_grid = do("fft.irfftn", q_k * influence) * float(n_grid)
        else:
            phi_grid = (
                do("fft.irfftn", q_k * influence, s=mesh) * float(n_grid)
            )
        return q_k, phi_grid

    def lattice_operator(
        self, system: System, nbrs: Any
    ) -> tuple[Any, Any, Any]:
        """Matrix-free ``O(N log N)`` ``(matvec, diag, structure)``."""
        structure = self._structure(system, nbrs)
        (
            alpha,
            _,
            volume,
            mesh,
            _,
            _,
            influence,
            rfft_mult,
            flat_idx,
            w3,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = structure
        bg_coeff = pi / (volume * alpha * alpha)
        self_coeff = 2.0 * alpha / _SQRT_PI
        # Approximate reciprocal diagonal: sum_k G(k) * sum_a w3_a^2.
        sum_g = do("sum", influence * rfft_mult[None, None, :])
        w2_atom = do("sum", w3 * w3, axis=-1)
        diag = sum_g * w2_atom - bg_coeff - self_coeff
        if (
            type(w3) is np.ndarray
            and type(flat_idx) is np.ndarray
            and type(influence) is np.ndarray
        ):
            from scipy import fft as sp_fft

            n_grid = mesh[0] * mesh[1] * mesh[2]
            w_mat, wt_mat = self._build_numpy_csr(
                w3, flat_idx, system.n_atoms, n_grid
            )
            bg_s = influence.dtype.type(bg_coeff)
            self_s = influence.dtype.type(self_coeff)

            def matvec_np(v: Any) -> Any:
                v_arr = np.asarray(v, dtype=influence.dtype)
                q_grid = wt_mat.dot(v_arr).reshape(mesh)
                q_k = sp_fft.rfftn(q_grid)
                phi_grid: Any = sp_fft.irfftn(
                    q_k * influence,
                    s=mesh,
                    axes=(0, 1, 2),
                    norm="forward",
                    overwrite_x=True,
                )
                recip = w_mat.dot(np.asarray(phi_grid).reshape(-1))
                out = recip - bg_s * np.sum(v_arr) - self_s * v_arr
                return out.astype(v.dtype, copy=False)

            return matvec_np, diag, structure + ((w_mat, wt_mat),)

        def matvec(v: Any) -> Any:
            _, phi_grid = self._spread_and_convolve(
                v, flat_idx, w3, influence, mesh
            )
            phi_flat = do("reshape", phi_grid, (-1,))
            gathered = do("reshape", phi_flat[flat_idx], (-1, 64))
            recip = do("sum", w3 * gathered, axis=-1)
            return recip - bg_coeff * do("sum", v) - self_coeff * v

        return matvec, diag, structure

    def lattice_matrix(self, system: System, nbrs: Any) -> Any:
        """Assemble dense lattice matrix (only for diagnostics/tests)."""
        n = system.n_atoms
        if n == 0:
            return do("zeros", (0, 0), like=system.positions)
        matvec, _, _ = self.lattice_operator(system, nbrs)
        eye = do("eye", n, like=system.positions)
        cols = [matvec(eye[i]) for i in range(n)]
        return do("stack", cols, axis=1)

    def fixed_charge_lattice(
        self,
        q: Any,
        system: System,
        nbrs: Any,
        *,
        want_energy: bool,
        want_forces: bool,
        want_stress: bool,
    ) -> tuple[Any, Any, Any]:
        """Single-FFT reciprocal ``(energy, forces, virial)`` for fixed ``q``.

        Skips CSR matrix construction (which only pays off over multiple
        iterative matvecs) and shares one 3D RFFT/IRFFT across energy,
        forces and stress.
        """
        structure = self._structure(system, nbrs)
        (
            alpha,
            inv_cell,
            volume,
            mesh,
            k,
            k2_safe,
            influence,
            rfft_mult,
            flat_idx,
            w3,
            wx,
            wy,
            wz,
            dwx,
            dwy,
            dwz,
        ) = structure
        nx, ny, nz = mesh
        q_k, phi_grid = self._spread_and_convolve(
            q, flat_idx, w3, influence, mesh, csr_pair=None
        )
        energy = None
        sq = None
        e_k = None
        if want_energy or want_stress:
            sq = do("real", q_k * do("conj", q_k))
            e_k = 0.5 * rfft_mult[None, None, :] * influence * sq
        if want_energy:
            assert e_k is not None
            total_q = do("sum", q)
            bg_e = -0.5 * pi * total_q * total_q / (volume * alpha * alpha)
            self_e = -(alpha / _SQRT_PI) * do("sum", q * q)
            energy = do("sum", e_k) + bg_e + self_e
        forces = None
        if want_forces:
            phi_flat = do("reshape", phi_grid, (-1,))
            phi_64 = do("reshape", phi_flat[flat_idx], (-1, 4, 4, 4))
            p_xy = do("einsum", "nijk,nk->nij", phi_64, wz)
            p_x = do("einsum", "nij,nj->ni", p_xy, wy)
            fx_u = -q * float(nx) * do("sum", p_x * dwx, axis=-1)
            p_y = do("einsum", "nij,ni->nj", p_xy, wx)
            fy_u = -q * float(ny) * do("sum", p_y * dwy, axis=-1)
            p_yz = do("einsum", "nijk,ni->njk", phi_64, wx)
            p_z = do("einsum", "njk,nj->nk", p_yz, wy)
            fz_u = -q * float(nz) * do("sum", p_z * dwz, axis=-1)
            f_frac = do("stack", [fx_u, fy_u, fz_u], axis=-1)
            forces = do("matmul", f_frac, do("transpose", inv_cell))
        virial = None
        if want_stress:
            assert e_k is not None
            eye = do("eye", 3, like=system.positions)
            factor = 2.0 * e_k * (1.0 / k2_safe + 1.0 / (4.0 * alpha * alpha))
            virial = do("einsum", "xyz,xyzi,xyzj->ij", factor, k, k)
            virial = virial - do("sum", e_k) * eye
            total = do("sum", q)
            background = -0.5 * pi * total * total / (volume * alpha * alpha)
            virial = virial - background * eye
        return energy, forces, virial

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
        csr_pair = structure[16] if len(structure) > 16 else None
        (
            alpha,
            inv_cell,
            volume,
            mesh,
            k,
            k2_safe,
            influence,
            rfft_mult,
            flat_idx,
            w3,
            wx,
            wy,
            wz,
            dwx,
            dwy,
            dwz,
        ) = structure[:16]
        nx, ny, nz = mesh
        q_k, phi_grid = self._spread_and_convolve(
            q, flat_idx, w3, influence, mesh, csr_pair=csr_pair
        )
        forces = None
        if want_forces:
            phi_flat = do("reshape", phi_grid, (-1,))
            phi_64 = do("reshape", phi_flat[flat_idx], (-1, 4, 4, 4))
            # Separable contractions avoid materializing three (N, 4, 4, 4)
            # derivative weight tensors.
            p_xy = do("einsum", "nijk,nk->nij", phi_64, wz)
            p_x = do("einsum", "nij,nj->ni", p_xy, wy)
            fx_u = -q * float(nx) * do("sum", p_x * dwx, axis=-1)
            p_y = do("einsum", "nij,ni->nj", p_xy, wx)
            fy_u = -q * float(ny) * do("sum", p_y * dwy, axis=-1)
            p_yz = do("einsum", "nijk,ni->njk", phi_64, wx)
            p_z = do("einsum", "njk,nj->nk", p_yz, wy)
            fz_u = -q * float(nz) * do("sum", p_z * dwz, axis=-1)
            f_frac = do("stack", [fx_u, fy_u, fz_u], axis=-1)
            forces = do("matmul", f_frac, do("transpose", inv_cell))
        virial = None
        if want_stress:
            sq = do("real", q_k * do("conj", q_k))
            e_k = 0.5 * rfft_mult[None, None, :] * influence * sq
            eye = do("eye", 3, like=system.positions)
            factor = 2.0 * e_k * (1.0 / k2_safe + 1.0 / (4.0 * alpha * alpha))
            virial = do("einsum", "xyz,xyzi,xyzj->ij", factor, k, k)
            virial = virial - do("sum", e_k) * eye
            total = do("sum", q)
            background = -0.5 * pi * total * total / (volume * alpha * alpha)
            virial = virial - background * eye
        return forces, virial
