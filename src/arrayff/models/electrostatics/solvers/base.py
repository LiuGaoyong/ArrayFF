"""Interface shared by the Coulomb solvers.

A solver turns a :class:`~arrayff.models.electrostatics.kernels.CoulombKernel`
into the ``(N, N)`` Coulomb matrix ``J`` (without the on-site hardness), so
that the electrostatic energy of charges ``q`` is ``1/2 q^T J q`` and the
electrostatic potential is ``J q``.  Everything is expressed in units of the
Coulomb constant; the model multiplies by ``ke``.

The real-space part runs over the directed pair list of the
:class:`~arrayff.neighbors.container.Neighbors` bundle; lattice sums (Ewald)
add their reciprocal, self and background terms through the hooks
:meth:`CoulombSolver.lattice_matrix` and
:meth:`CoulombSolver.lattice_derivatives`.
"""

from __future__ import annotations

import abc
import dataclasses as dc
from typing import Any, ClassVar

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System
from arrayff.core.tree import static_field
from arrayff.neighbors.pairs import PairView, half_edge_table, pair_view

__all__ = ["CoulombSolver", "ReciprocalLattice"]


@dc.dataclass(frozen=True)
class ReciprocalLattice:
    """Reciprocal lattice data of an Ewald sum (one structure).

    ``kvectors`` holds the integer indices ``m`` (as floats); the actual
    vectors ``2 pi m @ inv(cell).T`` are rebuilt from the (possibly strained
    or traced) cell inside the kernel.
    """

    kvectors: Any
    alpha: float = static_field()
    cutoff: float | None = static_field(default=None)


def _build_sorted_csr_np(
    phi: np.ndarray, centre: np.ndarray, neighbour: np.ndarray, n: int
) -> Any:
    """Build CSR without sorting when ``centre`` is already non-decreasing."""
    from scipy.sparse import csr_matrix

    if centre.size == 0 or np.all(centre[:-1] <= centre[1:]):
        counts = np.bincount(centre, minlength=n)
        indptr = np.empty(n + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        return csr_matrix(
            (phi, neighbour.astype(np.int32, copy=False), indptr),
            shape=(n, n),
            copy=False,
        )
    return csr_matrix((phi, (centre, neighbour)), shape=(n, n))


def _numpy_real_matvec(
    phi: np.ndarray, centre: np.ndarray, neighbour: np.ndarray, n: int
) -> Any:
    """Build a CSR sparse matrix for fast C++ SpMV on eager NumPy."""
    return _build_sorted_csr_np(phi, centre, neighbour, n).dot


def _numpy_real_matvec_half(
    phi: np.ndarray, centre: np.ndarray, neighbour: np.ndarray, n: int
) -> tuple[Any, np.ndarray]:
    """Symmetric SpMV and diagonal from canonical half-edges (eager NumPy)."""
    csr_u = _build_sorted_csr_np(phi, centre, neighbour, n)
    csr_ut = csr_u.T
    same = centre == neighbour
    if np.any(same):
        diag = 2.0 * np.bincount(
            centre[same], weights=phi[same], minlength=n
        )
    else:
        diag = np.zeros(n, dtype=phi.dtype)

    def matvec(v: np.ndarray) -> np.ndarray:
        return csr_u.dot(v) + csr_ut.dot(v)

    return matvec, diag


def _numpy_assemble_half(
    phi: np.ndarray, centre: np.ndarray, neighbour: np.ndarray, n: int
) -> np.ndarray:
    """Assemble dense symmetric ``(N, N)`` matrix from canonical half-edges."""
    if centre.size == 0:
        return np.zeros((n, n), dtype=phi.dtype)
    flat = centre * n + neighbour
    half = np.bincount(flat, weights=phi, minlength=n * n).reshape(n, n)
    return half + half.T


def _is_numpy_f64_single(system: System) -> bool:
    return (
        system.n_graphs == 1
        and type(system.positions) is np.ndarray
        and system.positions.dtype == np.float64
    )


class CoulombSolver(abc.ABC):
    """Evaluates the lattice sum of a Coulomb kernel."""

    name: ClassVar[str] = "solver"

    # -- setup (numpy, geometry dependent) -------------------------------------
    @abc.abstractmethod
    def pair_cutoff(self, atoms: Atoms, kernel: Any) -> float | None:
        """Real-space pair radius; ``None`` means every pair (clusters)."""

    def prepare(self, atoms: Atoms, kernel: Any) -> ReciprocalLattice | None:
        """Reciprocal lattice data for ``atoms`` (``None`` if unused)."""
        return None

    # -- kernels ---------------------------------------------------------------
    @abc.abstractmethod
    def pair_terms(
        self,
        r: Any,
        si: Any,
        sj: Any,
        kernel: Any,
        params: Any,
        nbrs: Any,
        *,
        with_derivative: bool = True,
    ) -> tuple[Any, Any]:
        """Real-space pair interaction and optional radial derivative."""

    def lattice_matrix(self, system: System, nbrs: Any) -> Any | None:
        """Reciprocal/self/background contribution to ``J`` (or ``None``)."""
        return None

    def lattice_matrix_and_structure(
        self, system: System, nbrs: Any
    ) -> tuple[Any | None, Any]:
        """Return ``(lattice_matrix, structure)`` for reuse in derivatives."""
        return self.lattice_matrix(system, nbrs), None

    def lattice_operator(
        self, system: System, nbrs: Any
    ) -> tuple[Any, Any, Any] | None:
        """Matrix-free ``(matvec, diag, structure)`` of the lattice sum."""
        return None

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
        """``(forces, virial)`` of the lattice terms at fixed charges."""
        del structure
        return None, None

    def real_space(
        self,
        system: System,
        nbrs: Any,
        kernel: Any,
        params: Any,
        *,
        with_derivative: bool = True,
    ) -> tuple[PairView, Any, Any]:
        """Return the pair view and the per pair ``(phi, dphi/dr)``."""
        view = pair_view(system, nbrs.pairs)
        si = view.gather_i(system.species)
        sj = view.gather_j(system.species)
        phi, dphi = self.pair_terms(
            view.r,
            si,
            sj,
            kernel,
            params,
            nbrs,
            with_derivative=with_derivative,
        )
        return view, phi, dphi

    def real_space_half(
        self,
        system: System,
        nbrs: Any,
        kernel: Any,
        params: Any,
        *,
        with_derivative: bool = True,
    ) -> tuple[PairView, Any, Any, bool]:
        """Like :meth:`real_space`, using canonical half-edges on NumPy."""
        if _is_numpy_f64_single(system):
            half_table = half_edge_table(nbrs.pairs)
            if half_table is not None:
                view = pair_view(system, half_table)
                si = view.gather_i(system.species)
                sj = view.gather_j(system.species)
                phi, dphi = self.pair_terms(
                    view.r,
                    si,
                    sj,
                    kernel,
                    params,
                    nbrs,
                    with_derivative=with_derivative,
                )
                return view, phi, dphi, True
        view, phi, dphi = self.real_space(
            system, nbrs, kernel, params, with_derivative=with_derivative
        )
        return view, phi, dphi, False

    def assemble(
        self, view: PairView, phi: Any, system: System, nbrs: Any
    ) -> Any:
        """Dense ``J`` from the real-space pair terms ``phi``."""
        matrix, _ = self.assemble_with_structure(view, phi, system, nbrs)
        return matrix

    def assemble_with_structure(
        self,
        view: PairView,
        phi: Any,
        system: System,
        nbrs: Any,
        *,
        is_half: bool = False,
    ) -> tuple[Any, Any]:
        """Dense ``J`` plus cached lattice structure for derivatives."""
        n = system.n_atoms
        if (
            is_half
            and type(phi) is np.ndarray
            and type(view.centre) is np.ndarray
        ):
            matrix = _numpy_assemble_half(phi, view.centre, view.neighbour, n)
            lattice, structure = self.lattice_matrix_and_structure(
                system, nbrs
            )
            if lattice is not None:
                matrix += lattice
            return matrix, structure
        flat = view.centre * n + view.neighbour
        matrix = do("reshape", segment_sum(phi, flat, n * n), (n, n))
        lattice, structure = self.lattice_matrix_and_structure(system, nbrs)
        if lattice is not None:
            if type(matrix) is np.ndarray and type(lattice) is np.ndarray:
                matrix += lattice
            else:
                matrix = matrix + lattice
        return matrix, structure

    def operator(
        self,
        view: PairView,
        phi: Any,
        system: System,
        nbrs: Any,
        *,
        is_half: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Matrix-free ``(matvec, diag, structure)`` for ``J v``."""
        n = system.n_atoms
        if (
            is_half
            and type(phi) is np.ndarray
            and type(view.centre) is np.ndarray
        ):
            real_mv, diag = _numpy_real_matvec_half(
                phi, view.centre, view.neighbour, n
            )
        elif type(phi) is np.ndarray and type(view.centre) is np.ndarray:
            same = view.centre == view.neighbour
            diag = segment_sum(do("where", same, phi, 0.0), view.centre, n)
            real_mv = _numpy_real_matvec(phi, view.centre, view.neighbour, n)
        else:
            same = view.centre == view.neighbour
            diag = segment_sum(do("where", same, phi, 0.0), view.centre, n)

            def real_mv(v: Any) -> Any:
                return view.to_atoms(phi * view.gather_j(v))

        lattice = self.lattice_operator(system, nbrs)
        if lattice is None:
            return real_mv, diag, None

        lat_mv, lat_diag, structure = lattice
        diag = diag + lat_diag

        def matvec(v: Any) -> Any:
            return real_mv(v) + lat_mv(v)

        return matvec, diag, structure

    def matrix(
        self, system: System, nbrs: Any, kernel: Any, params: Any
    ) -> Any:
        """Dense Coulomb matrix ``J`` in units of the Coulomb constant."""
        view, phi, _ = self.real_space(
            system, nbrs, kernel, params, with_derivative=False
        )
        return self.assemble(view, phi, system, nbrs)

    def potential(
        self, q: Any, system: System, nbrs: Any, kernel: Any, params: Any
    ) -> Any:
        """Electrostatic potential ``J q`` (units of the Coulomb constant)."""
        return do("matmul", self.matrix(system, nbrs, kernel, params), q)
