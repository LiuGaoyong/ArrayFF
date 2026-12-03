"""Verlet-skin cache of neighbour tables.

The cache key only depends on the geometry (cell, periodicity, number of
atoms) and the table options, not on the chemical species: Monte Carlo swaps
and alchemical moves keep their table.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, Generic, TypeVar

import numpy as np
from ase import Atoms

__all__ = ["NeighborCache"]

T = TypeVar("T")


class NeighborCache(Generic[T]):
    """Single-entry cache rebuilt when an atom moved more than ``skin / 2``.

    * ``skin == 0``: reuse only when the geometry is bitwise unchanged.
    * ``skin > 0``: tables are built with ``cutoff + skin`` and reused until
      the largest displacement exceeds ``skin / 2``.
    """

    def __init__(self, skin: float = 0.0) -> None:
        if skin < 0.0:
            raise ValueError("skin must be non-negative")
        self.skin = float(skin)
        self._key: tuple | None = None
        self._positions: np.ndarray | None = None
        self._value: T | None = None

    @staticmethod
    def geometry_key(atoms: Atoms) -> str:
        digest = hashlib.blake2b(digest_size=16)
        digest.update(np.asarray(atoms.cell.array, dtype=np.float64).tobytes())
        digest.update(np.asarray(atoms.pbc, dtype=bool).tobytes())
        digest.update(np.int64(len(atoms)).tobytes())
        return digest.hexdigest()

    def get(
        self,
        atoms: Atoms,
        cutoff: float,
        build: Callable[[float], T],
        options: tuple[Any, ...] = (),
    ) -> T:
        """Return the cached table or ``build(cutoff + skin)``."""
        key = (self.geometry_key(atoms), float(cutoff), self.skin, options)
        positions = np.asarray(atoms.positions, dtype=np.float64)
        if (
            self._value is not None
            and self._key == key
            and self._positions is not None
        ):
            displacement = float(
                np.linalg.norm(positions - self._positions, axis=1).max(
                    initial=0.0
                )
            )
            tolerance = self.skin / 2.0 if self.skin > 0.0 else 0.0
            if displacement <= tolerance:
                return self._value
        value = build(float(cutoff) + self.skin)
        self._key = key
        self._positions = positions.copy()
        self._value = value
        return value

    def clear(self) -> None:
        self._key = None
        self._positions = None
        self._value = None
