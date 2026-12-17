"""Monte Carlo move types.

A move mutates an :class:`ase.Atoms` object in place via :meth:`Move.propose`
and is undone with :meth:`Move.revert`.  A move that cannot be applied (an
empty system, a volume step that would collapse the cell, ...) returns ``None``
from ``propose`` and leaves the system untouched; the sampler counts it as an
attempted but rejected move.  :meth:`Move.log_bias` contributes the
ensemble-dependent part of the acceptance ratio (pressure work,
chemical-potential work, ...); a symmetric move leaves it at zero.
"""

from __future__ import annotations

import abc
from typing import Any

import numpy as np
from ase import Atom, Atoms
from ase.data import chemical_symbols

__all__ = [
    "DisplacementMove",
    "InsertDeleteMove",
    "Move",
    "SwapMove",
    "VolumeMove",
]


class Move(abc.ABC):
    """Base class of a Metropolis move."""

    def __init__(self, *, weight: float = 1.0) -> None:
        if weight <= 0.0:
            raise ValueError("move weight must be positive")
        self.weight = float(weight)

    @property
    def name(self) -> str:
        return type(self).__name__

    @abc.abstractmethod
    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        """Mutate ``atoms`` in place and return a revert token (or ``None``).

        Returning ``None`` must leave ``atoms`` untouched.  ``ensemble`` is the
        sampler (forces, temperature, ...) and may be ignored.
        """

    @abc.abstractmethod
    def revert(self, atoms: Atoms, trial: Any) -> None:
        """Undo :meth:`propose`."""

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        """Ensemble-dependent acceptance correction (0 for symmetric moves)."""
        return 0.0


class DisplacementMove(Move):
    """Translate one randomly chosen atom by up to ``max_step`` per axis."""

    def __init__(self, max_step: float, *, weight: float = 1.0) -> None:
        super().__init__(weight=weight)
        if max_step <= 0.0:
            raise ValueError("max_step must be positive")
        self.max_step = float(max_step)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        if len(atoms) == 0:
            return None
        index = int(rng.integers(0, len(atoms)))
        previous = atoms.positions[index].copy()
        pos = previous + rng.uniform(-self.max_step, self.max_step, size=3)
        if atoms.pbc.any() and atoms.cell.rank > 0:
            pbc = np.asarray(atoms.pbc, dtype=bool)
            cell = np.asarray(atoms.cell.array, dtype=float)
            if atoms.cell.rank == 3:
                scaled = np.linalg.solve(cell.T, pos)
                pos = pos - np.floor(scaled[pbc]) @ cell[pbc]
            else:
                cell_p = cell[pbc]
                if np.linalg.matrix_rank(cell_p) == int(pbc.sum()):
                    scaled_p = np.linalg.lstsq(cell_p.T, pos, rcond=None)[0]
                    pos = pos - np.floor(scaled_p) @ cell_p
        atoms.positions[index] = pos
        return index, previous

    def revert(self, atoms: Atoms, trial: Any) -> None:
        index, previous = trial
        atoms.positions[index] = previous


class SwapMove(Move):
    """Swap the chemical identity of two atoms (alchemical / species swap).

    The geometry is unchanged, so a geometry-keyed neighbour cache (as used by
    :mod:`arrayff.neighbors`) is reused across the trial.
    """

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        n = len(atoms)
        if n < 2:
            return None
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        numbers = atoms.numbers
        numbers[i], numbers[j] = numbers[j], numbers[i]
        return i, j

    def revert(self, atoms: Atoms, trial: Any) -> None:
        i, j = trial
        numbers = atoms.numbers
        numbers[i], numbers[j] = numbers[j], numbers[i]


class VolumeMove(Move):
    """Isotropic cell scaling for isothermal-isobaric (NPT) sampling."""

    def __init__(
        self,
        max_dv: float,
        *,
        anisotropic: bool = False,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if max_dv <= 0.0:
            raise ValueError("max_dv must be positive")
        if anisotropic:
            raise NotImplementedError(
                "anisotropic volume moves are not implemented yet"
            )
        self.max_dv = float(max_dv)
        self.anisotropic = bool(anisotropic)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        volume_old = float(atoms.get_volume())
        volume_new = volume_old + rng.uniform(-self.max_dv, self.max_dv)
        if volume_new <= 0.0:
            return None
        cell_old = atoms.cell.array.copy()
        pos_old = atoms.positions.copy()
        scale = (volume_new / volume_old) ** (1.0 / 3.0)
        atoms.set_cell(atoms.cell * scale, scale_atoms=True)
        return volume_old, volume_new, cell_old, pos_old

    def revert(self, atoms: Atoms, trial: Any) -> None:
        if len(trial) >= 4:
            _, _, cell_old, pos_old = trial
            atoms.set_cell(cell_old, scale_atoms=False)
            atoms.set_positions(pos_old)
            return
        volume_old, volume_new = trial
        scale = (volume_old / volume_new) ** (1.0 / 3.0)
        atoms.set_cell(atoms.cell * scale, scale_atoms=True)

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        volume_old, volume_new = trial[0], trial[1]
        n = len(ensemble.atoms)
        return -ensemble.beta * ensemble.pressure * (
            volume_new - volume_old
        ) + n * np.log(volume_new / volume_old)


class InsertDeleteMove(Move):
    """Particle insertion / deletion for grand-canonical sampling.

    The cell (``rank == 3``) is used to sample the insertion position.  Inserted
    atoms are appended, and deletions are undone by re-appending the removed
    atom, so the atom order may change but the (order-invariant) energy is
    restored exactly.
    """

    def __init__(
        self,
        elements,
        *,
        min_n: int = 0,
        max_n: int | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.elements = tuple(dict.fromkeys(int(z) for z in elements))
        if not self.elements:
            raise ValueError("elements must not be empty")
        self.min_n = int(min_n)
        self.max_n = None if max_n is None else int(max_n)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        n = len(atoms)
        if rng.random() < 0.5:
            if self.max_n is not None and n >= self.max_n:
                return None
            return self._insert(atoms, rng)
        if n <= self.min_n:
            return None
        return self._delete(atoms, rng)

    def _insert(self, atoms: Atoms, rng: np.random.Generator) -> Any:
        z = int(rng.choice(self.elements))
        n_species = int(np.sum(atoms.numbers == z))
        position = rng.random(3) @ atoms.cell.array
        atoms.append(Atom(symbol=chemical_symbols[z], position=position))
        return (
            "insert",
            z,
            position,
            float(atoms.get_volume()),
            n_species,
        )

    def _delete(self, atoms: Atoms, rng: np.random.Generator) -> Any:
        z = int(rng.choice(self.elements))
        candidates = np.flatnonzero(atoms.numbers == z)
        if len(candidates) == 0:
            return None
        index = int(rng.choice(candidates))
        position = atoms.positions[index].copy()
        volume = float(atoms.get_volume())
        n_species = int(len(candidates))
        atoms.pop(index)
        return ("delete", z, position, volume, n_species)

    def revert(self, atoms: Atoms, trial: Any) -> None:
        kind = trial[0]
        if kind == "insert":
            atoms.pop()
        else:
            z, position = trial[1], trial[2]
            atoms.append(Atom(symbol=chemical_symbols[z], position=position))

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        kind, _, _, volume, n_old = trial
        beta = ensemble.beta
        mu = ensemble.chemical_potential
        lam = ensemble.de_broglie
        if kind == "insert":
            return (
                beta * mu
                + np.log(volume)
                - 3.0 * np.log(lam)
                - np.log(n_old + 1)
            )
        return -beta * mu + np.log(n_old) + 3.0 * np.log(lam) - np.log(volume)
