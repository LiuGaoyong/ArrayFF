"""Result container for a Monte Carlo run."""

from __future__ import annotations

import dataclasses as dc
from typing import Any

import numpy as np
from ase import Atoms

__all__ = ["MCRunResult"]


@dc.dataclass
class MCRunResult:
    """Summary of a Monte Carlo run (post-equilibration samples).

    Attributes
    ----------
    energies:
        Sampled total energies ``(S,)``.
    volumes:
        Sampled cell volumes ``(S,)`` (zero for systems without a cell).
    n_atoms:
        Sampled atom counts ``(S,)`` (constant outside grand-canonical runs).
    accepted / attempted:
        Per-move acceptance counters keyed by move name.
    current_atoms / current_energy:
        The final state of the Markov chain.
    atoms_history:
        Optional list of ``Atoms`` snapshots when ``record_atoms=True``.
    extra:
        Ensemble specific histories (``demon_energy`` for :class:`NVE`).
    """

    energies: np.ndarray
    volumes: np.ndarray
    n_atoms: np.ndarray
    accepted: dict[str, int]
    attempted: dict[str, int]
    current_atoms: Atoms
    current_energy: float
    atoms_history: list[Atoms] = dc.field(default_factory=list)
    extra: dict[str, Any] = dc.field(default_factory=dict)

    @property
    def acceptance(self) -> dict[str, float]:
        """Accepted fraction per move name."""
        return {
            name: self.accepted.get(name, 0) / max(1, self.attempted[name])
            for name in self.attempted
        }

    @property
    def mean_energy(self) -> float:
        if len(self.energies) == 0:
            return float("nan")
        return float(np.mean(self.energies))

    @property
    def mean_volume(self) -> float:
        if len(self.volumes) == 0:
            return float("nan")
        return float(np.mean(self.volumes))

    @property
    def mean_n_atoms(self) -> float:
        if len(self.n_atoms) == 0:
            return float("nan")
        return float(np.mean(self.n_atoms))

    def __len__(self) -> int:
        return len(self.energies)

    @property
    def time(self) -> np.ndarray:
        """Simulated time of each sample (tfMC); zeros for other moves."""
        stored = self.extra.get("time")
        if stored is None:
            return np.zeros(len(self.energies))
        return np.asarray(stored, dtype=float)
