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
        self._last_memo_key: str | None = None
        self._key: tuple | None = None
        self._cell: np.ndarray | None = None
        self._pbc: np.ndarray | None = None
        self._n_atoms: int = -1
        self._meta: tuple[float, float, tuple[Any, ...]] | None = None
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
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        periodic = np.asarray(atoms.pbc, dtype=bool)
        n_atoms = len(atoms)
        meta = (float(cutoff), self.skin, options)
        positions = np.asarray(atoms.positions, dtype=np.float64)
        if (
            self._value is not None
            and self._positions is not None
            and self._n_atoms == n_atoms
            and self._meta == meta
            and self._pbc is not None
            and np.array_equal(periodic, self._pbc)
            and self._cell is not None
            and np.array_equal(cell, self._cell)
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
        self._cell = cell.copy()
        self._pbc = periodic.copy()
        self._n_atoms = n_atoms
        self._meta = meta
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
        for extra_key in ("mol-id", "mol_id", "layer", "sublayer"):
            if extra_key in atoms.arrays:
                digest.update(extra_key.encode())
                digest.update(np.asarray(atoms.arrays[extra_key]).tobytes())
        digest.update(repr((float(cutoff), self.skin, options)).encode())
        key = digest.hexdigest()
        value = self._memo.get(key)
        if value is not None:
            self._memo.move_to_end(key)
            if key != self._last_memo_key:
                self._last_memo_key = key
                self.version += 1
            return value
        value = build(float(cutoff) + self.skin)
        self._memo[key] = value
        while len(self._memo) > self._memo_size:
            self._memo.popitem(last=False)
        self._last_memo_key = key
        self.version += 1
        return value

    def clear(self) -> None:
        self._key = None
        self._cell = None
        self._pbc = None
        self._n_atoms = -1
        self._meta = None
        self._positions = None
        self._value = None
        self._drift = 0.0
        self._last_memo_key = None
        if self._memo is not None:
            self._memo.clear()

    def __deepcopy__(self, memo: dict[int, Any]) -> NeighborCache[T]:
        copy: NeighborCache[T] = NeighborCache(self.skin)
        if self._memo_size > 0:
            copy.memoize(self._memo_size)
        return copy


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
        from arrayff.neighbors._mic import displacements_mic

        try:
            mic = displacements_mic(delta, cell, pbc)
        except (ValueError, np.linalg.LinAlgError):
            return float(np.linalg.norm(delta, axis=1).max()), wrap
        lattice = delta - mic
        if float(np.abs(lattice).max()) > 1e-8:
            per = np.asarray(pbc, dtype=bool) & np.any(cell != 0.0, axis=1)
            cell_p = cell[per]
            if len(cell_p) > 0:
                solved_p = np.rint(lattice @ np.linalg.pinv(cell_p))
                if np.allclose(solved_p @ cell_p, lattice, atol=1e-6):
                    wrap[:, per] = solved_p.astype(np.int64)
                else:
                    return float(np.linalg.norm(delta, axis=1).max()), wrap
            else:
                return float(np.linalg.norm(delta, axis=1).max()), wrap
    return float(np.linalg.norm(mic, axis=1).max()), wrap


def _can_absorb_wrap_table(table: Any) -> bool:
    from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

    if isinstance(table, NeighborEdgeList):
        return (
            all(
                isinstance(array, np.ndarray)
                for array in (
                    table.source,
                    table.target,
                    table.shift_x,
                    table.shift_y,
                    table.shift_z,
                )
            )
            and table.shift_x.dtype.kind == "i"
            and table.shift_y.dtype.kind == "i"
            and table.shift_z.dtype.kind == "i"
        )
    if isinstance(table, NeighborPaddedTable):
        return (
            isinstance(table.index, np.ndarray)
            and isinstance(table.mask, np.ndarray)
            and isinstance(table.shift, np.ndarray)
            and table.shift.dtype.kind == "i"
        )
    return False


def _apply_wrap_table(table: Any, wrap: np.ndarray) -> None:
    from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

    if isinstance(table, NeighborEdgeList):
        source = np.asarray(table.source)
        target = np.asarray(table.target)
        delta = wrap[source] - wrap[target]
        np.add(table.shift_x, delta[:, 0], out=table.shift_x, casting="unsafe")
        np.add(table.shift_y, delta[:, 1], out=table.shift_y, casting="unsafe")
        np.add(table.shift_z, delta[:, 2], out=table.shift_z, casting="unsafe")
        cached: Any = table.__dict__
        cached.pop("shift", None)
        cached.pop("_nz_shift_cache", None)
        cached.pop("_half_edge_table", None)
    elif isinstance(table, NeighborPaddedTable):
        index = np.asarray(table.index)
        mask = np.asarray(table.mask, dtype=bool)
        safe = np.where(mask, index, 0)
        delta = wrap[:, None, :] - wrap[safe]
        delta = np.where(mask[..., None], delta, 0)
        np.add(table.shift, delta, out=table.shift, casting="unsafe")


def _absorb_wrap(value: Any, wrap: np.ndarray) -> bool:
    """Rewrite image offsets so ``value`` matches the wrapped coordinates.

    Returns ``False`` when the offsets are not plain numpy arrays; the caller
    then rebuilds the table.
    """
    if not np.any(wrap):
        return True
    from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable

    tables: list[Any] = []
    seen_ids: set[int] = set()

    def _add(tbl: Any) -> None:
        tid = id(tbl)
        if tid not in seen_ids:
            seen_ids.add(tid)
            tables.append(tbl)

    _add(getattr(value, "pairs", value))
    extras = getattr(value, "extras", None)
    if isinstance(extras, dict):
        for item in extras.values():
            if isinstance(item, (NeighborEdgeList, NeighborPaddedTable)):
                _add(item)
    if not all(_can_absorb_wrap_table(t) for t in tables):
        return False
    for table in tables:
        _apply_wrap_table(table, wrap)
    return True
