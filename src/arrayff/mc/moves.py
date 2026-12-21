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
from ase import Atom, Atoms, units
from ase.constraints import FixAtoms
from ase.data import chemical_symbols, covalent_radii

__all__ = [
    "DisplacementMove",
    "InsertDeleteMove",
    "Move",
    "SwapMove",
    "VolumeMove",
    "thermal_de_broglie",
]


def thermal_de_broglie(mass: float, temperature: float) -> float:
    """Thermal de Broglie wavelength ``h / sqrt(2 pi m k_B T)`` in Angstrom.

    Parameters
    ----------
    mass:
        Atomic or molecular mass in unified atomic mass units (u / Da).
    temperature:
        Temperature in Kelvin.
    """
    if mass <= 0.0:
        raise ValueError("mass must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    m_kg = float(mass) * units._amu
    lam_m = units._hplanck / np.sqrt(
        2.0 * np.pi * m_kg * units._k * float(temperature)
    )
    return float(lam_m * 1e10)


def _fixed_mask(atoms: Atoms) -> np.ndarray | None:
    """Boolean mask of atoms pinned by ASE ``FixAtoms`` constraints."""
    mask: np.ndarray | None = None
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            if mask is None:
                mask = np.zeros(len(atoms), dtype=bool)
            mask[constraint.get_indices()] = True
    return mask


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
    """Translate one randomly chosen atom by up to ``max_step``.

    Parameters
    ----------
    max_step:
        Half-edge length (``shape="cube"``) or radius (``shape="sphere"``)
        of the trial displacement volume in Angstrom.
    shape:
        ``"cube"`` (default) draws uniformly in ``[-max_step, max_step]^3``;
        ``"sphere"`` draws uniformly by volume inside the ball of radius
        ``max_step``.  Both distributions are symmetric (``log_bias == 0``).
    weight:
        Relative move selection weight.
    """

    def __init__(
        self,
        max_step: float,
        *,
        shape: str = "cube",
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if max_step <= 0.0:
            raise ValueError("max_step must be positive")
        if shape not in ("cube", "sphere"):
            raise ValueError(
                f"shape must be 'cube' or 'sphere', got {shape!r}"
            )
        self.max_step = float(max_step)
        self.shape = shape

    def _draw_delta(self, rng: np.random.Generator) -> np.ndarray:
        if self.shape == "cube":
            return rng.uniform(-self.max_step, self.max_step, size=3)
        while True:
            direction = rng.standard_normal(3)
            norm = float(np.linalg.norm(direction))
            if norm > 1e-12:
                radius = self.max_step * float(rng.random() ** (1.0 / 3.0))
                return direction * (radius / norm)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        if len(atoms) == 0:
            return None
        fixed = _fixed_mask(atoms)
        if fixed is not None:
            free = np.flatnonzero(~fixed)
            if len(free) == 0:
                return None
            index = int(rng.choice(free))
        else:
            index = int(rng.integers(0, len(atoms)))
        previous = atoms.positions[index].copy()
        pos = previous + self._draw_delta(rng)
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
    :mod:`arrayff.neighbors`) is reused across the trial.  Atoms pinned by ASE
    ``FixAtoms`` constraints are never swapped.

    Parameters
    ----------
    distinct_species:
        When ``True``, propose only heteronuclear pairs (``Z_i != Z_j``).
    cutoff:
        Optional maximum minimum-image pair distance (Angstrom).
    bonded_only:
        When ``True``, restrict swaps to pairs within
        ``r_cov(Z_i) + r_cov(Z_j) + bond_skin`` (minimum-image distance).
    bond_skin:
        Additive tolerance (Angstrom) used when ``bonded_only=True``.
    weight:
        Relative move selection weight.
    """

    def __init__(
        self,
        *,
        distinct_species: bool = False,
        cutoff: float | None = None,
        bonded_only: bool = False,
        bond_skin: float = 0.3,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if cutoff is not None and float(cutoff) <= 0.0:
            raise ValueError("cutoff must be positive")
        if not np.isfinite(bond_skin):
            raise ValueError("bond_skin must be finite")
        self.distinct_species = bool(distinct_species)
        self.cutoff = None if cutoff is None else float(cutoff)
        self.bonded_only = bool(bonded_only)
        self.bond_skin = float(bond_skin)
        self._last_log_bias: float = 0.0

    def _free_indices(self, atoms: Atoms) -> np.ndarray:
        fixed = _fixed_mask(atoms)
        if fixed is None:
            return np.arange(len(atoms), dtype=int)
        return np.flatnonzero(~fixed)

    def _local_pairs(
        self, atoms: Atoms, free: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unordered candidate pairs ``(i, j)`` with ``i < j`` inside cutoff."""
        from arrayff.neighbors import mic_self_pairs_within

        numbers = np.asarray(atoms.numbers, dtype=int)
        radii = np.asarray(covalent_radii, dtype=float)
        max_r: float
        if self.bonded_only:
            max_cov = float(radii[numbers[free]].max())
            bonded_cap = 2.0 * max_cov + self.bond_skin
            max_r = (
                bonded_cap
                if self.cutoff is None
                else min(self.cutoff, bonded_cap)
            )
        else:
            assert self.cutoff is not None
            max_r = self.cutoff
        if max_r <= 0.0:
            empty = np.zeros(0, dtype=int)
            return empty, empty

        pos = np.asarray(atoms.positions, dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if not bool(pbc.any()) or float(np.abs(cell).sum()) == 0.0:
            cell = np.zeros((3, 3), dtype=float)
            pbc = np.zeros(3, dtype=bool)
        ii, jj, dd = mic_self_pairs_within(pos, cell, pbc, max_r)
        if ii.size == 0:
            return ii, jj

        mask = np.ones(ii.size, dtype=bool)
        if len(free) < len(atoms):
            is_free = np.zeros(len(atoms), dtype=bool)
            is_free[free] = True
            mask &= is_free[ii] & is_free[jj]
        if self.cutoff is not None:
            mask &= dd < self.cutoff
        if self.bonded_only:
            r_lim = radii[numbers[ii]] + radii[numbers[jj]] + self.bond_skin
            mask &= dd < r_lim
        if self.distinct_species:
            mask &= numbers[ii] != numbers[jj]
        return ii[mask], jj[mask]

    def _propose_distinct_global(
        self, numbers: np.ndarray, free: np.ndarray, rng: np.random.Generator
    ) -> tuple[int, int] | None:
        """Sample uniformly over all unordered free pairs with Z_i != Z_j."""
        free_z = numbers[free]
        uniq, inv, counts = np.unique(
            free_z, return_inverse=True, return_counts=True
        )
        if uniq.size < 2:
            return None
        n_free = int(free.size)
        weights = (n_free - counts[inv]).astype(float)
        probs = weights / weights.sum()
        pos_i = int(rng.choice(n_free, p=probs))
        i = int(free[pos_i])
        others = free[free_z != numbers[i]]
        j = int(rng.choice(others))
        return i, j

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        self._last_log_bias = 0.0
        n = len(atoms)
        if n < 2:
            return None
        free = self._free_indices(atoms)
        if free.size < 2:
            return None

        numbers = atoms.numbers
        if self.cutoff is None and not self.bonded_only:
            if not self.distinct_species:
                if free.size == n:
                    i = int(rng.integers(0, n))
                    j = int(rng.integers(0, n - 1))
                    if j >= i:
                        j += 1
                else:
                    a = int(rng.integers(0, free.size))
                    b = int(rng.integers(0, free.size - 1))
                    if b >= a:
                        b += 1
                    i, j = int(free[a]), int(free[b])
            else:
                pair = self._propose_distinct_global(
                    np.asarray(numbers, dtype=int), free, rng
                )
                if pair is None:
                    return None
                i, j = pair
            numbers[i], numbers[j] = numbers[j], numbers[i]
            return i, j

        ii, jj = self._local_pairs(atoms, free)
        n_old = int(ii.size)
        if n_old == 0:
            return None
        pick = int(rng.integers(0, n_old))
        i, j = int(ii[pick]), int(jj[pick])
        numbers[i], numbers[j] = numbers[j], numbers[i]
        if self.distinct_species or self.bonded_only:
            # Proposal cardinality can change when species-dependent filters
            # (Z_i != Z_j or covalent radii) are active; add Hastings bias.
            ii_new, _ = self._local_pairs(atoms, free)
            n_new = int(ii_new.size)
            if n_new > 0 and n_new != n_old:
                self._last_log_bias = float(np.log(n_old / n_new))
        return i, j

    def revert(self, atoms: Atoms, trial: Any) -> None:
        i, j = trial
        numbers = atoms.numbers
        numbers[i], numbers[j] = numbers[j], numbers[i]
        self._last_log_bias = 0.0

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        return self._last_log_bias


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
        z_bounds: tuple[float, float] | None = None,
        chemical_potential: float | None = None,
        de_broglie: float | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.elements = tuple(dict.fromkeys(int(z) for z in elements))
        if not self.elements:
            raise ValueError("elements must not be empty")
        self.min_n = int(min_n)
        self.max_n = None if max_n is None else int(max_n)
        if z_bounds is not None:
            z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
            if z_hi <= z_lo:
                raise ValueError("z_bounds must satisfy z_lo < z_hi")
            self.z_bounds: tuple[float, float] | None = (z_lo, z_hi)
        else:
            self.z_bounds = None
        self.chemical_potential = (
            None if chemical_potential is None else float(chemical_potential)
        )
        if de_broglie is not None and de_broglie <= 0.0:
            raise ValueError("de_broglie must be positive")
        self.de_broglie = None if de_broglie is None else float(de_broglie)

    def _exchange_volume(self, atoms: Atoms) -> float:
        if self.z_bounds is None:
            return float(atoms.get_volume())
        cell = np.asarray(atoms.cell.array, dtype=float)
        area_xy = float(np.linalg.norm(np.cross(cell[0], cell[1])))
        return area_xy * (self.z_bounds[1] - self.z_bounds[0])

    def _candidates(self, atoms: Atoms, z: int) -> np.ndarray:
        mask = atoms.numbers == z
        fixed = _fixed_mask(atoms)
        if fixed is not None:
            mask = mask & (~fixed)
        if self.z_bounds is not None:
            zs = atoms.positions[:, 2]
            mask = mask & (zs >= self.z_bounds[0]) & (zs <= self.z_bounds[1])
        return np.flatnonzero(mask)

    def _total_exchangeable(self, atoms: Atoms) -> int:
        return sum(len(self._candidates(atoms, z)) for z in self.elements)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        n = self._total_exchangeable(atoms)
        if rng.random() < 0.5:
            if self.max_n is not None and n >= self.max_n:
                return None
            return self._insert(atoms, rng)
        if n <= self.min_n:
            return None
        return self._delete(atoms, rng)

    def _insert(self, atoms: Atoms, rng: np.random.Generator) -> Any:
        z = int(rng.choice(self.elements))
        n_species = int(len(self._candidates(atoms, z)))
        if self.z_bounds is None:
            position = rng.random(3) @ atoms.cell.array
        else:
            cell = np.asarray(atoms.cell.array, dtype=float)
            uv = rng.random(2)
            xy = uv[0] * cell[0] + uv[1] * cell[1]
            z_pos = float(rng.uniform(self.z_bounds[0], self.z_bounds[1]))
            position = np.array([xy[0], xy[1], z_pos], dtype=float)
        atoms.append(Atom(symbol=chemical_symbols[z], position=position))
        return (
            "insert",
            z,
            position,
            self._exchange_volume(atoms),
            n_species,
        )

    def _delete(self, atoms: Atoms, rng: np.random.Generator) -> Any:
        z = int(rng.choice(self.elements))
        candidates = self._candidates(atoms, z)
        if len(candidates) == 0:
            return None
        index = int(rng.choice(candidates))
        position = atoms.positions[index].copy()
        volume = self._exchange_volume(atoms)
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
        mu = (
            ensemble.chemical_potential
            if self.chemical_potential is None
            else self.chemical_potential
        )
        lam = (
            ensemble.de_broglie if self.de_broglie is None else self.de_broglie
        )
        if kind == "insert":
            return (
                beta * mu
                + np.log(volume)
                - 3.0 * np.log(lam)
                - np.log(n_old + 1)
            )
        return -beta * mu + np.log(n_old) + 3.0 * np.log(lam) - np.log(volume)
