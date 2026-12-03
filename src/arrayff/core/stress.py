"""Stress from strain derivatives, shared by potentials and charge models.

The stress is ``sigma = (1 / V) dE / d epsilon`` for a homogeneous strain
``epsilon`` applied to both the positions and the cell.  The six Voigt
components are obtained either by automatic differentiation or by central
finite differences.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.utils import ad
from arrayff.utils.dispatch import (
    device_of,
    do,
    dtype_of,
    to_backend,
    to_numpy,
)

__all__ = [
    "VOIGT_PAIRS",
    "strain_basis",
    "stress_autodiff",
    "stress_finite_difference",
    "voigt_derivative_to_stress",
]

#: Index pairs of the Voigt components ``xx, yy, zz, yz, xz, xy``.
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def strain_basis() -> np.ndarray:
    """Return the ``(6, 3, 3)`` symmetric unit strains in Voigt order."""
    basis = np.zeros((6, 3, 3))
    for index, (a, b) in enumerate(VOIGT_PAIRS):
        basis[index, a, b] = 1.0
        basis[index, b, a] = 1.0
    return basis


def voigt_derivative_to_stress(
    derivative: Any, volume: float
) -> np.ndarray:
    """Turn ``dE/ds_k`` along :func:`strain_basis` into a 3x3 stress.

    Off-diagonal unit strains move two tensor entries at once, hence the
    factor one half.
    """
    d = np.asarray(derivative, dtype=float) * np.array(
        [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]
    )
    sigma = np.array(
        [
            [d[0], d[5], d[4]],
            [d[5], d[1], d[3]],
            [d[4], d[3], d[2]],
        ]
    )
    return sigma / volume


def stress_autodiff(
    energy: Callable[[Any, Any], Any],
    positions: Any,
    cell: Any,
    volume: float,
    backend: str,
) -> np.ndarray:
    """Differentiate ``energy(positions, cell)`` with respect to strain."""
    basis = to_backend(
        strain_basis(),
        backend,
        dtype=dtype_of(positions),
        device=device_of(positions),
    )
    zero = do("zeros", (6,), like=positions)

    def strained(strain_params: Any) -> Any:
        strain = do("einsum", "k,kij->ij", strain_params, basis)
        deform = do("eye", 3, like=positions) + strain
        return energy(
            do("matmul", positions, deform), do("matmul", cell, deform)
        )

    derivative = to_numpy(ad.jacrev(strained)(zero))
    return voigt_derivative_to_stress(derivative, volume)


def stress_finite_difference(
    energy: Callable[[Atoms], float],
    atoms: Atoms,
    step: float = 1e-5,
) -> np.ndarray:
    """Central finite-difference stress of ``energy(atoms)``."""
    volume = float(atoms.get_volume())
    positions = np.asarray(atoms.positions, dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    derivative = np.zeros(6)
    for index, unit in enumerate(strain_basis()):
        for sign in (1.0, -1.0):
            deform = np.eye(3) + sign * step * unit
            moved = atoms.copy()
            moved.set_cell(cell @ deform, scale_atoms=False)
            moved.positions = positions @ deform
            derivative[index] += sign * energy(moved) / (2.0 * step)
    return voigt_derivative_to_stress(derivative, volume)
