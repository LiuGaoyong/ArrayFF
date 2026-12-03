"""Ewald summation parameters for periodic charge models.

Only the splitting parameter, the real-space cutoff and the *integer*
reciprocal lattice indices are chosen here (in numpy, from the current cell).
The real-space pairs come from a neighbour list; kernels rebuild the actual
vectors from the (possibly traced) cell, so position and strain derivatives
stay exact.
"""

from __future__ import annotations

import dataclasses as dc
from math import log, pi, sqrt

import numpy as np

__all__ = ["EwaldSetup", "ewald_setup", "reciprocal_indices"]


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
    """Integer ``m`` with ``0 < |2 pi m @ inv(cell).T| <= kcut``."""
    cell = np.asarray(cell, dtype=float)
    extent = np.ceil(kcut * np.linalg.norm(cell, axis=1) / (2.0 * pi))
    axes = [np.arange(-int(n), int(n) + 1) for n in extent]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    k = 2.0 * pi * grid @ np.linalg.inv(cell).T
    norm = np.linalg.norm(k, axis=1)
    return grid[(norm > 0.0) & (norm <= kcut)]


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
