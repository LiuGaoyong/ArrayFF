"""Verlet-skin cache of neighbour tables.

The cache key only depends on the geometry (cell, periodicity, number of
atoms) and the table options, not on the chemical species: Monte Carlo swaps
and alchemical moves keep their table.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from ase import Atoms

__all__ = ["NeighborCache"]

T = TypeVar("T")


class NeighborCache[T]:
    """Single-entry cache rebuilt when an atom moved more than ``skin / 2``.

    * ``skin == 0``: reuse only when the geometry is bitwise unchanged.
    * ``skin > 0``: tables are built with ``cutoff + skin`` and reused until
      the largest displacement exceeds ``skin / 2``.
    """

    def __init__(self, skin: float = 0.0) -> None:
        if skin < 0.0:
            raise ValueError("skin must be non-negative")
        self.skin = float(skin)
        #: Exact-geometry LRU memo (see :meth:`memoize`); ``None`` = off.
        self._memo: OrderedDict[str, Any] | None = None
        self._memo_size = 0
        self._key: tuple | None = None
        self._positions: np.ndarray | None = None
        self._value: T | None = None
        # Physical motion already spent when a wrap moved the reference.
        self._drift = 0.0
        #: Bumped on every rebuild or in-place wrap fix; tables derived
        #: from the cached value are valid only for one version.
        self.version = 0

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
        if self._memo is not None:
            return self._memo_get(atoms, cutoff, build, options)
        key = (self.geometry_key(atoms), float(cutoff), self.skin, options)
        positions = np.asarray(atoms.positions, dtype=np.float64)
        if (
            self._value is not None
            and self._key == key
            and self._positions is not None
        ):
            tolerance = self.skin / 2.0 if self.skin > 0.0 else 0.0
            delta = positions - self._positions
            if len(delta) == 0:
                return self._value
            raw_disp = float(
                np.sqrt(np.einsum("ij,ij->i", delta, delta).max())
            )
            if self._drift + raw_disp <= tolerance:
                return self._value
            cell = np.asarray(atoms.cell.array, dtype=np.float64)
            periodic = np.asarray(atoms.pbc, dtype=bool)
            displacement, wrap = _displacement_and_wrap(
                self._positions, positions, cell, periodic
            )
            if self._drift + displacement <= tolerance and _absorb_wrap(
                self._value, wrap
            ):
                if np.any(wrap):
                    # Shifts now match ``positions``.  Keep the budget of
                    # real motion so the next steps still rebuild on time.
                    self._positions = positions.copy()
                    self._drift += displacement
                    self.version += 1
                return self._value
        value = build(float(cutoff) + self.skin)
        self._key = key
        self._positions = positions.copy()
        self._value = value
        self._drift = 0.0
        self.version += 1
        return value

    def memoize(self, size: int) -> None:
        """Keep up to ``size`` tables keyed on the exact geometry.

        Meant for training, where a fixed set of structures is visited
        every epoch: the single Verlet entry would be rebuilt for every
        structure.  In memo mode a table is reused only for bitwise
        identical positions, cell, periodicity and species, and it is
        never patched in place, so no entry can go stale.  ``size=0``
        returns to the single-entry Verlet cache.
        """
        if size < 0:
            raise ValueError("size must be non-negative")
        self._memo_size = int(size)
        self._memo = OrderedDict() if size > 0 else None
        self.clear()

    @property
    def memoizing(self) -> bool:
        return self._memo is not None

    def _memo_get(
        self,
        atoms: Atoms,
        cutoff: float,
        build: Callable[[float], T],
        options: tuple[Any, ...],
    ) -> T:
        assert self._memo is not None
        digest = hashlib.blake2b(digest_size=16)
        digest.update(self.geometry_key(atoms).encode())
        digest.update(np.asarray(atoms.positions, np.float64).tobytes())
        digest.update(np.asarray(atoms.numbers, np.int64).tobytes())
        digest.update(repr((float(cutoff), self.skin, options)).encode())
        key = digest.hexdigest()
        value = self._memo.get(key)
        if value is not None:
            self._memo.move_to_end(key)
            return value
        value = build(float(cutoff) + self.skin)
        self._memo[key] = value
        while len(self._memo) > self._memo_size:
            self._memo.popitem(last=False)
        self.version += 1
        return value

    def clear(self) -> None:
        self._key = None
        self._positions = None
        self._value = None
        self._drift = 0.0
        if self._memo is not None:
            self._memo.clear()


def _displacement_and_wrap(
    previous: np.ndarray,
    current: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Largest minimum-image move, and the integer cell wrap of each atom.

    Wrapping into the cell is not a real displacement.  The returned wrap
    ``n`` satisfies ``current ≈ previous + mic + n @ cell``, so a cached
    neighbour table can keep its pairs and only update image offsets.
    """
    delta = current - previous
    wrap = np.zeros(delta.shape, dtype=np.int64)
    if len(delta) == 0:
        return 0.0, wrap
    mic = delta
    if bool(pbc.any()) and float(np.abs(cell).sum()) > 0.0:
        from ase.geometry import find_mic

        mic, _ = find_mic(delta, cell, pbc)
        lattice = delta - mic
        if float(np.abs(lattice).max()) > 1e-8:
            solved = np.rint(lattice @ np.linalg.pinv(cell))
            if np.allclose(solved @ cell, lattice, atol=1e-6):
                wrap = solved.astype(np.int64)
    return float(np.linalg.norm(mic, axis=1).max()), wrap


def _absorb_wrap(value: Any, wrap: np.ndarray) -> bool:
    """Rewrite image offsets so ``value`` matches the wrapped coordinates.

    Returns ``False`` when the offsets are not plain numpy arrays; the caller
    then rebuilds the table.
    """
    if not np.any(wrap):
        return True
    pairs = getattr(value, "pairs", value)
    from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

    if isinstance(pairs, NeighborEdgeList):
        if not all(
            isinstance(array, np.ndarray)
            for array in (pairs.source, pairs.shift_x)
        ):
            return False
        if pairs.shift_x.dtype.kind not in "iu":
            return False
        source = np.asarray(pairs.source)
        target = np.asarray(pairs.target)
        delta = wrap[source] - wrap[target]
        np.add(pairs.shift_x, delta[:, 0], out=pairs.shift_x, casting="unsafe")
        np.add(pairs.shift_y, delta[:, 1], out=pairs.shift_y, casting="unsafe")
        np.add(pairs.shift_z, delta[:, 2], out=pairs.shift_z, casting="unsafe")
        cached: Any = pairs.__dict__
        cached.pop("shift", None)
        return True
    if isinstance(pairs, NeighborPaddedTable):
        if not isinstance(pairs.shift, np.ndarray):
            return False
        index = np.asarray(pairs.index)
        mask = np.asarray(pairs.mask, dtype=bool)
        safe = np.where(mask, index, 0)
        delta = wrap[:, None, :] - wrap[safe]
        delta = np.where(mask[..., None], delta, 0)
        np.add(pairs.shift, delta, out=pairs.shift, casting="unsafe")
        return True
    return False
