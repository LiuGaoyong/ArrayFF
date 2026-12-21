"""Direct real-space summation of the Coulomb kernel."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.exceptions import ScopeError
from arrayff.models.electrostatics.solvers.base import CoulombSolver

__all__ = ["DirectSolver"]


class DirectSolver(CoulombSolver):
    """Sum the full kernel over pairs.

    Clusters use every pair.  Periodic cells need a kernel of finite range
    (a tapered kernel such as the ReaxFF one); the pairs within that range,
    periodic images included, are summed.
    """

    name = "direct"

    def pair_cutoff(self, atoms: Atoms, kernel: Any) -> float | None:
        if not np.asarray(atoms.pbc, dtype=bool).any():
            return None
        if kernel.range is None:
            raise ScopeError(
                f"{type(kernel).__name__} has a 1/r tail; periodic cells "
                "need an EwaldSolver (or a tapered kernel)"
            )
        return float(kernel.range)

    def pair_terms(
        self, r, si, sj, kernel, params, nbrs, *, with_derivative: bool = True
    ):
        return kernel.full(
            r, si, sj, params, with_derivative=with_derivative
        )
