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
from arrayff.neighbors.pairs import PairView, pair_view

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


def _numpy_real_matvec(
    phi: np.ndarray, centre: np.ndarray, neighbour: np.ndarray, n: int
) -> Any:
    """Build a CSR sparse matrix for fast C++ SpMV on eager NumPy."""
    from scipy.sparse import csr_matrix

    return csr_matrix((phi, (centre, neighbour)), shape=(n, n)).dot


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

    def assemble(
        self, view: PairView, phi: Any, system: System, nbrs: Any
    ) -> Any:
        """Dense ``J`` from the real-space pair terms ``phi``."""
        matrix, _ = self.assemble_with_structure(view, phi, system, nbrs)
        return matrix

    def assemble_with_structure(
        self, view: PairView, phi: Any, system: System, nbrs: Any
    ) -> tuple[Any, Any]:
        """Dense ``J`` plus cached lattice structure for derivatives."""
        n = system.n_atoms
        flat = view.centre * n + view.neighbour
        matrix = do("reshape", segment_sum(phi, flat, n * n), (n, n))
        lattice, structure = self.lattice_matrix_and_structure(system, nbrs)
        if lattice is not None:
            matrix = matrix + lattice
        return matrix, structure

    def operator(
        self, view: PairView, phi: Any, system: System, nbrs: Any
    ) -> tuple[Any, Any, Any]:
        """Matrix-free ``(matvec, diag, structure)`` for ``J v``."""
        n = system.n_atoms
        same = view.centre == view.neighbour
        diag = segment_sum(do("where", same, phi, 0.0), view.centre, n)
        if type(phi) is np.ndarray and type(view.centre) is np.ndarray:
            real_mv = _numpy_real_matvec(phi, view.centre, view.neighbour, n)
        else:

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
