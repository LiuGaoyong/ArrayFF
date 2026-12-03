"""Ewald summation bookkeeping for periodic charge models.

Only *integer* data is chosen here, from the current geometry and in numpy:
the lattice translations used by the real-space sum and the reciprocal
lattice indices of the k-space sum.  Kernels rebuild the actual vectors from
the (possibly traced) cell, so position and strain derivatives stay exact.
"""

from __future__ import annotations

import dataclasses as dc
from math import log, pi, sqrt

import numpy as np

__all__ = [
    "EwaldSetup",
    "ewald_setup",
    "lattice_images",
    "reciprocal_indices",
]


@dc.dataclass(frozen=True)
class EwaldSetup:
    """Splitting parameter and integer index sets of an Ewald sum.

    Attributes
    ----------
    alpha:
        Ewald splitting parameter in 1/Angstrom.
    cutoff:
        Real-space radius covered by ``images``.
    kcut:
        Reciprocal-space cutoff in 1/Angstrom.
    images:
        ``(M, 3)`` integer lattice translations (contains the origin).
    kvectors:
        ``(K, 3)`` integer reciprocal lattice indices, origin excluded.
    """

    alpha: float
    cutoff: float
    kcut: float
    images: np.ndarray
    kvectors: np.ndarray


def _grid(extent: np.ndarray) -> np.ndarray:
    axes = [np.arange(-int(n), int(n) + 1) for n in extent]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack(mesh, axis=-1).reshape(-1, 3)


def lattice_images(
    positions: np.ndarray, cell: np.ndarray, cutoff: float
) -> np.ndarray:
    """Translations ``n`` with any ``|r_j - r_i + n @ cell| < cutoff``.

    The bound accounts for atoms spread over (or outside) the cell: along
    each axis the plane spacing is ``1 / |b_axis|`` and the fractional
    extent of the positions widens the range.
    """
    cell = np.asarray(cell, dtype=float)
    inverse = np.linalg.inv(cell)
    fractional = np.asarray(positions, dtype=float) @ inverse
    span = (
        np.ptp(fractional, axis=0) if len(fractional) else np.zeros(3)
    )
    extent = np.ceil(cutoff * np.linalg.norm(inverse, axis=0) + span)
    return _grid(extent.astype(int))


def reciprocal_indices(cell: np.ndarray, kcut: float) -> np.ndarray:
    """Integer ``m`` with ``0 < |2 pi m @ inv(cell).T| <= kcut``."""
    cell = np.asarray(cell, dtype=float)
    extent = np.ceil(kcut * np.linalg.norm(cell, axis=1) / (2.0 * pi))
    grid = _grid(extent.astype(int))
    k = 2.0 * pi * grid @ np.linalg.inv(cell).T
    norm = np.linalg.norm(k, axis=1)
    return grid[(norm > 0.0) & (norm <= kcut)]


def ewald_setup(
    positions: np.ndarray,
    cell: np.ndarray,
    *,
    accuracy: float = 1e-6,
    real_cutoff: float = 10.0,
    extra_cutoff: float = 0.0,
) -> EwaldSetup:
    """Choose ``alpha`` and the index sets for a target relative accuracy.

    ``erfc(alpha * r_c)`` and ``exp(-k_c^2 / 4 alpha^2)`` are both about
    ``accuracy``.  ``extra_cutoff`` widens the real-space image set for
    additional short-range terms (e.g. the shielding correction).
    """
    if not 0.0 < accuracy < 1.0:
        raise ValueError("accuracy must be in (0, 1)")
    if real_cutoff <= 0.0:
        raise ValueError("real_cutoff must be positive")
    s = sqrt(-log(accuracy))
    alpha = s / real_cutoff
    kcut = 2.0 * alpha * s
    radius = max(real_cutoff, extra_cutoff)
    return EwaldSetup(
        alpha=alpha,
        cutoff=radius,
        kcut=kcut,
        images=lattice_images(positions, cell, radius),
        kvectors=reciprocal_indices(cell, kcut),
    )
