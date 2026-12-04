"""Single-atom energy updates for Monte Carlo.

When the potential exposes per-atom energies, a displacement or a species
swap only changes the atoms inside the cutoff of the moved site.  Those
energies are recomputed on the cluster of atoms within ``2 * cutoff`` (every
neighbour of an affected atom) and the rest of the system is left untouched.
Collective moves, volume moves, insertion/deletion, charge models and ReaxFF
fall back to a full evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

from arrayff.mc.moves import DisplacementMove, SwapMove

__all__ = ["LocalEnergy"]


def _within(atoms: Atoms, points: np.ndarray, radius: float) -> np.ndarray:
    """Indices within ``radius`` of any point (minimum image)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    periodic = np.asarray(atoms.pbc, dtype=bool)
    mask = np.zeros(len(atoms), dtype=bool)
    for point in points:
        delta = positions - point
        if bool(periodic.any()) and float(np.abs(cell).sum()) > 0.0:
            delta, _ = find_mic(delta, cell, periodic)
        mask |= np.linalg.norm(delta, axis=1) <= radius
    return np.flatnonzero(mask)


def _cutoff_of(potential: Any) -> float | None:
    cutoff = getattr(potential, "cutoff", None)
    if cutoff is not None:
        return float(cutoff)
    components = getattr(potential, "components", None)
    if not components:
        return None
    values = [_cutoff_of(component) for component in components]
    if any(value is None for value in values):
        return None
    return float(max(value for value in values if value is not None))


class LocalEnergy:
    """Incremental ``dE`` for one-atom displacement and swap moves."""

    def __init__(self, potential: Any) -> None:
        self.potential = potential
        self._cache: np.ndarray | None = None
        self._pending: tuple[np.ndarray, np.ndarray] | None = None

    def applies(self, move: Any) -> bool:
        """Whether this move can use the incremental path on this potential."""
        if not isinstance(move, (DisplacementMove, SwapMove)):
            return False
        if getattr(self.potential, "supports_charges", False):
            return False
        if not self.potential.supports("energies"):
            return False
        name = str(getattr(self.potential, "name", ""))
        blocked = {"reaxff", "qeq", "eem", "pqeq"}
        return not blocked.intersection(name.split("+"))

    def ensure(self, atoms: Atoms) -> None:
        """Cache per-atom energies of the current configuration."""
        if self._cache is not None and len(self._cache) == len(atoms):
            return
        self._cache = np.asarray(
            self.potential.energies(atoms), dtype=float
        ).copy()
        self._pending = None

    def invalidate(self) -> None:
        self._cache = None
        self._pending = None

    def discard(self) -> None:
        """Drop a trial update after the move was rejected."""
        self._pending = None

    def try_delta(self, atoms: Atoms, move: Any, trial: Any) -> float | None:
        """Return ``dE`` of an already-applied trial, or ``None`` to fall back.

        ``atoms`` is the trial configuration.  The cached energies still
        describe the configuration before :meth:`Move.propose`.
        """
        self._pending = None
        if not self.applies(move) or self._cache is None:
            return None
        if len(self._cache) != len(atoms):
            return None
        affected, region = self._regions(atoms, move, trial)
        if affected.size == 0:
            return None
        updated = self._energies_of(atoms, affected, region)
        self._pending = (affected, updated)
        return float(updated.sum() - self._cache[affected].sum())

    def commit(self) -> None:
        """Keep the trial energies after the move was accepted."""
        if self._pending is None or self._cache is None:
            self.invalidate()
            return
        affected, updated = self._pending
        self._cache[affected] = updated
        self._pending = None

    def _regions(
        self, atoms: Atoms, move: Any, trial: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        cutoff = _cutoff_of(self.potential)
        if cutoff is None:
            empty = np.zeros(0, dtype=int)
            return empty, empty
        points = self._points(atoms, move, trial)
        affected = _within(atoms, points, cutoff)
        region = _within(atoms, points, 2.0 * cutoff)
        return affected, region

    def _points(self, atoms: Atoms, move: Any, trial: Any) -> np.ndarray:
        if isinstance(move, DisplacementMove):
            index, previous = trial
            return np.vstack([previous, atoms.positions[index]])
        first, second = trial
        return atoms.positions[[first, second]]

    def _energies_of(
        self, atoms: Atoms, affected: np.ndarray, region: np.ndarray
    ) -> np.ndarray:
        """Energies of ``affected`` atoms, evaluated on ``region``."""
        cluster = atoms[region]
        energies = np.asarray(self.potential.energies(cluster), dtype=float)
        locate = {int(index): row for row, index in enumerate(region)}
        rows = [locate[int(index)] for index in affected]
        return energies[rows]
