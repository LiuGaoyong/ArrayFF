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
from collections.abc import Mapping
from typing import Any

import numpy as np
from ase import Atom, Atoms, units
from ase.constraints import FixAtoms
from ase.data import atomic_masses, chemical_symbols, covalent_radii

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
        self._cell_cache: tuple[bytes, bytes, int, np.ndarray | None] | None = (
            None
        )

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
        if atoms.pbc.any():
            pbc = np.asarray(atoms.pbc, dtype=bool)
            cell = np.asarray(atoms.cell.array, dtype=float)
            c_key = cell.tobytes()
            p_key = pbc.tobytes()
            cached = self._cell_cache
            if (
                cached is None
                or cached[0] != c_key
                or cached[1] != p_key
            ):
                rank = int(np.linalg.matrix_rank(cell))
                inv_t: np.ndarray | None = None
                if rank == 3:
                    inv_t = np.linalg.inv(cell.T)
                elif rank > 0:
                    cell_p = cell[pbc]
                    if int(np.linalg.matrix_rank(cell_p)) == int(pbc.sum()):
                        inv_t = np.linalg.pinv(cell_p.T)
                cached = (c_key, p_key, rank, inv_t)
                self._cell_cache = cached
            _, _, rank, inv_t = cached
            if rank == 3 and inv_t is not None:
                scaled = inv_t @ pos
                pos = pos - np.floor(scaled[pbc]) @ cell[pbc]
            elif rank > 0 and inv_t is not None:
                cell_p = cell[pbc]
                scaled_p = inv_t @ pos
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
        self._geom_cache: tuple[
            tuple[bytes, bytes, bytes, float, bytes],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ] | None = None

    def _free_indices(self, atoms: Atoms) -> np.ndarray:
        fixed = _fixed_mask(atoms)
        if fixed is None:
            return np.arange(len(atoms), dtype=int)
        return np.flatnonzero(~fixed)

    def _max_radius(self, numbers: np.ndarray, free: np.ndarray) -> float:
        if self.bonded_only:
            radii = np.asarray(covalent_radii, dtype=float)
            max_cov = float(radii[numbers[free]].max())
            bonded_cap = 2.0 * max_cov + self.bond_skin
            return (
                bonded_cap
                if self.cutoff is None
                else min(self.cutoff, bonded_cap)
            )
        assert self.cutoff is not None
        return self.cutoff

    def _base_pairs(
        self, atoms: Atoms, free: np.ndarray, max_r: float
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Cached unique unordered minimum-image candidate pairs + adjacency."""
        n = len(atoms)
        empty_i = np.zeros(0, dtype=np.intp)
        empty_f = np.zeros(0, dtype=float)
        empty_ptr = np.zeros(n + 1, dtype=np.intp)
        if max_r <= 0.0:
            return empty_i, empty_i, empty_f, empty_ptr, empty_i, empty_f

        pos = np.asarray(atoms.positions, dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if not bool(pbc.any()) or float(np.abs(cell).sum()) == 0.0:
            cell = np.zeros((3, 3), dtype=float)
            pbc = np.zeros(3, dtype=bool)

        cache_key = (
            pos.tobytes(),
            cell.tobytes(),
            pbc.tobytes(),
            float(max_r),
            free.tobytes(),
        )
        cached = self._geom_cache
        if cached is not None and cached[0] == cache_key:
            return (
                cached[1],
                cached[2],
                cached[3],
                cached[4],
                cached[5],
                cached[6],
            )

        from arrayff.neighbors import mic_self_pairs_within

        ii, jj, dd = mic_self_pairs_within(pos, cell, pbc, max_r)
        if ii.size > 0:
            # Exclude periodic self-images (i == j) and restrict to free atoms.
            keep = ii != jj
            if len(free) < n:
                is_free = np.zeros(n, dtype=bool)
                is_free[free] = True
                keep &= is_free[ii] & is_free[jj]
            if self.cutoff is not None:
                keep &= dd < self.cutoff
            ii = ii[keep]
            jj = jj[keep]
            dd = dd[keep]
        if ii.size > 0:
            # Normalize to unordered (i < j) and collapse periodic duplicates
            # to the shortest minimum-image distance.
            lo = np.minimum(ii, jj)
            hi = np.maximum(ii, jj)
            key = lo.astype(np.int64) * n + hi.astype(np.int64)
            order = np.lexsort((dd, key))
            key_s = key[order]
            first = np.empty(len(order), dtype=bool)
            first[0] = True
            first[1:] = key_s[1:] != key_s[:-1]
            sel = order[first]
            ii = lo[sel]
            jj = hi[sel]
            dd = dd[sel]

        # Build CSR adjacency for O(deg(i) + deg(j)) incremental Hastings count.
        if ii.size > 0:
            src = np.concatenate([ii, jj])
            nbr = np.concatenate([jj, ii])
            dist = np.concatenate([dd, dd])
            perm = np.argsort(src, kind="stable")
            src = src[perm]
            adj_nbr = nbr[perm]
            adj_dist = dist[perm]
            counts = np.bincount(src, minlength=n)
            adj_ptr = np.empty(n + 1, dtype=np.intp)
            adj_ptr[0] = 0
            np.cumsum(counts, out=adj_ptr[1:])
        else:
            adj_ptr = empty_ptr
            adj_nbr = empty_i
            adj_dist = empty_f

        self._geom_cache = (
            cache_key,
            ii,
            jj,
            dd,
            adj_ptr,
            adj_nbr,
            adj_dist,
        )
        return ii, jj, dd, adj_ptr, adj_nbr, adj_dist

    def _pair_mask(
        self,
        ii: np.ndarray,
        jj: np.ndarray,
        dd: np.ndarray,
        numbers: np.ndarray,
        radii: np.ndarray,
    ) -> np.ndarray:
        mask = np.ones(ii.size, dtype=bool)
        if self.bonded_only:
            r_lim = radii[numbers[ii]] + radii[numbers[jj]] + self.bond_skin
            mask &= dd < r_lim
        if self.distinct_species:
            mask &= numbers[ii] != numbers[jj]
        return mask

    def _incident_valid_count(
        self,
        i: int,
        j: int,
        adj_ptr: np.ndarray,
        adj_nbr: np.ndarray,
        adj_dist: np.ndarray,
        numbers: np.ndarray,
        radii: np.ndarray,
    ) -> int:
        """Count valid unordered pairs incident to atom ``i`` or atom ``j``."""
        zi = int(numbers[i])
        zj = int(numbers[j])
        ri = float(radii[zi])
        rj = float(radii[zj])
        total = 0

        si, ei = int(adj_ptr[i]), int(adj_ptr[i + 1])
        if ei > si:
            ni = adj_nbr[si:ei]
            di = adj_dist[si:ei]
            m_i = np.ones(ei - si, dtype=bool)
            if self.bonded_only:
                m_i &= di < (ri + radii[numbers[ni]] + self.bond_skin)
            if self.distinct_species:
                m_i &= numbers[ni] != zi
            total += int(np.count_nonzero(m_i))

        sj, ej = int(adj_ptr[j]), int(adj_ptr[j + 1])
        if ej > sj:
            nj = adj_nbr[sj:ej]
            dj = adj_dist[sj:ej]
            # Exclude edge (j, i) so the shared pair (i, j) is counted once.
            m_j = nj != i
            if self.bonded_only:
                m_j &= dj < (rj + radii[numbers[nj]] + self.bond_skin)
            if self.distinct_species:
                m_j &= numbers[nj] != zj
            total += int(np.count_nonzero(m_j))
        return total

    def _local_pairs(
        self, atoms: Atoms, free: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unordered unique minimum-image candidate pairs ``(i < j)``."""
        numbers = np.asarray(atoms.numbers, dtype=int)
        radii = np.asarray(covalent_radii, dtype=float)
        max_r = self._max_radius(numbers, free)
        ii, jj, dd, _, _, _ = self._base_pairs(atoms, free, max_r)
        if ii.size == 0:
            return ii, jj
        mask = self._pair_mask(ii, jj, dd, numbers, radii)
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

    @staticmethod
    def _swap_species_arrays(atoms: Atoms, i: int, j: int) -> None:
        numbers = atoms.numbers
        numbers[i], numbers[j] = numbers[j], numbers[i]
        for key in ("masses", "initial_charges"):
            arr = atoms.arrays.get(key)
            if arr is not None:
                arr[i], arr[j] = arr[j], arr[i]

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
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
            self._swap_species_arrays(atoms, i, j)
            return i, j, 0.0

        num_arr = np.asarray(numbers, dtype=int)
        radii = np.asarray(covalent_radii, dtype=float)
        max_r = self._max_radius(num_arr, free)
        ii, jj, dd, adj_ptr, adj_nbr, adj_dist = self._base_pairs(
            atoms, free, max_r
        )
        if ii.size == 0:
            return None
        mask = self._pair_mask(ii, jj, dd, num_arr, radii)
        valid_idx = np.flatnonzero(mask)
        n_old = int(valid_idx.size)
        if n_old == 0:
            return None
        pick = int(valid_idx[int(rng.integers(0, n_old))])
        i, j = int(ii[pick]), int(jj[pick])

        bias = 0.0
        if self.distinct_species or self.bonded_only:
            c_old = self._incident_valid_count(
                i, j, adj_ptr, adj_nbr, adj_dist, num_arr, radii
            )
            self._swap_species_arrays(atoms, i, j)
            c_new = self._incident_valid_count(
                i, j, adj_ptr, adj_nbr, adj_dist, atoms.numbers, radii
            )
            n_new = n_old + (c_new - c_old)
            if n_new > 0 and n_new != n_old:
                bias = float(np.log(n_old / n_new))
        else:
            self._swap_species_arrays(atoms, i, j)
        return i, j, bias

    def revert(self, atoms: Atoms, trial: Any) -> None:
        i, j = int(trial[0]), int(trial[1])
        self._swap_species_arrays(atoms, i, j)

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        return float(trial[2]) if len(trial) >= 3 else 0.0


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
        if volume_old <= 0.0:
            return None
        volume_new = volume_old + rng.uniform(-self.max_dv, self.max_dv)
        if volume_new <= 0.0:
            return None
        cell_old = atoms.cell.array.copy()
        pos_old = atoms.positions.copy()
        scale = (volume_new / volume_old) ** (1.0 / 3.0)
        fixed = _fixed_mask(atoms)
        atoms.set_cell(atoms.cell * scale, scale_atoms=True)
        if fixed is not None:
            atoms.positions[fixed] = pos_old[fixed]
            n_scaled = int(np.count_nonzero(~fixed))
        else:
            n_scaled = len(atoms)
        return volume_old, volume_new, cell_old, pos_old, n_scaled

    def revert(self, atoms: Atoms, trial: Any) -> None:
        if len(trial) >= 4:
            cell_old, pos_old = trial[2], trial[3]
            atoms.set_cell(cell_old, scale_atoms=False)
            atoms.set_positions(pos_old, apply_constraint=False)
            return
        volume_old, volume_new = trial
        scale = (volume_old / volume_new) ** (1.0 / 3.0)
        atoms.set_cell(atoms.cell * scale, scale_atoms=True)

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        volume_old, volume_new = trial[0], trial[1]
        n = int(trial[4]) if len(trial) >= 5 else len(ensemble.atoms)
        return -ensemble.beta * ensemble.pressure * (
            volume_new - volume_old
        ) + n * np.log(volume_new / volume_old)


class InsertDeleteMove(Move):
    """Particle insertion / deletion for grand-canonical sampling.

    The cell (``rank == 3``) is used to sample the insertion position.
    Rejected deletions restore the removed atom at its exact original index
    together with all per-atom arrays and constraints, preserving atom
    ordering for :class:`~arrayff.mc.local.LocalEnergy` and cached forces.
    """

    def __init__(
        self,
        elements,
        *,
        min_n: int = 0,
        max_n: int | None = None,
        z_bounds: tuple[float, float] | None = None,
        chemical_potential: float | Mapping[int, float] | None = None,
        de_broglie: float | Mapping[int, float] | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.elements = tuple(dict.fromkeys(int(z) for z in elements))
        if not self.elements:
            raise ValueError("elements must not be empty")
        max_z = len(chemical_symbols) - 1
        for z in self.elements:
            if z < 1 or z > max_z:
                raise ValueError(
                    f"invalid atomic number {z}; expected 1..{max_z}"
                )
        self.min_n = int(min_n)
        if self.min_n < 0:
            raise ValueError("min_n must be non-negative")
        self.max_n = None if max_n is None else int(max_n)
        if self.max_n is not None and self.max_n < self.min_n:
            raise ValueError("max_n must be >= min_n")
        if z_bounds is not None:
            z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
            if z_hi <= z_lo:
                raise ValueError("z_bounds must satisfy z_lo < z_hi")
            self.z_bounds: tuple[float, float] | None = (z_lo, z_hi)
        else:
            self.z_bounds = None
        if isinstance(chemical_potential, Mapping):
            self.chemical_potential: float | dict[int, float] | None = {
                int(k): float(v) for k, v in chemical_potential.items()
            }
        else:
            self.chemical_potential = (
                None
                if chemical_potential is None
                else float(chemical_potential)
            )
        if isinstance(de_broglie, Mapping):
            parsed: dict[int, float] = {}
            for k, v in de_broglie.items():
                fv = float(v)
                if fv <= 0.0:
                    raise ValueError("de_broglie must be positive")
                parsed[int(k)] = fv
            self.de_broglie: float | dict[int, float] | None = parsed
        else:
            if de_broglie is not None and float(de_broglie) <= 0.0:
                raise ValueError("de_broglie must be positive")
            self.de_broglie = None if de_broglie is None else float(de_broglie)

    def _validate_z_bounds_cell(
        self, atoms: Atoms
    ) -> tuple[np.ndarray, float]:
        assert self.z_bounds is not None
        cell = np.asarray(atoms.cell.array, dtype=float)
        if abs(float(cell[0, 2])) > 1e-12 or abs(float(cell[1, 2])) > 1e-12:
            raise ValueError(
                "z_bounds requires cell[0] and cell[1] to lie in the xy plane "
                "(zero z components)"
            )
        # Exact 3D Jacobian |(a0 x a1)_z| * (z_hi - z_lo) for sampling
        # (u, v, z) -> (u*a0_x + v*a1_x, u*a0_y + v*a1_y, z).
        area_xy = abs(
            float(cell[0, 0] * cell[1, 1] - cell[0, 1] * cell[1, 0])
        )
        if area_xy <= 0.0:
            raise ValueError(
                "z_bounds requires cell[0] and cell[1] to have non-zero "
                "xy projection area"
            )
        dz = self.z_bounds[1] - self.z_bounds[0]
        if bool(atoms.pbc[2]):
            lz = abs(float(cell[2, 2]))
            if lz <= 0.0:
                raise ValueError(
                    "z_bounds with pbc[2]=True requires nonzero cell[2, 2]"
                )
            if dz > lz + 1e-12:
                raise ValueError(
                    "z_bounds span exceeds periodic cell z length"
                )
        return cell, area_xy

    def _exchange_volume(self, atoms: Atoms) -> float:
        if self.z_bounds is None:
            return float(atoms.get_volume())
        _, area_xy = self._validate_z_bounds_cell(atoms)
        dz = self.z_bounds[1] - self.z_bounds[0]
        return area_xy * dz

    def _candidates(self, atoms: Atoms, z: int) -> np.ndarray:
        mask = atoms.numbers == z
        fixed = _fixed_mask(atoms)
        if fixed is not None:
            mask = mask & (~fixed)
        if self.z_bounds is not None:
            cell, _ = self._validate_z_bounds_cell(atoms)
            pos_eff = np.asarray(atoms.positions, dtype=float)
            z_lo, z_hi = self.z_bounds
            if bool(atoms.pbc[2]) and len(pos_eff) > 0:
                cz = float(cell[2, 2])
                lz = abs(cz)
                k = np.floor((pos_eff[:, 2] - z_lo) / lz)
                sign_cz = 1.0 if cz > 0.0 else -1.0
                pos_eff = pos_eff - (k * sign_cz)[:, None] * cell[2][None, :]
            zs = pos_eff[:, 2]
            mask = mask & (zs >= z_lo) & (zs <= z_hi)
            if (not bool(atoms.pbc[0]) or not bool(atoms.pbc[1])) and np.any(
                mask
            ):
                mat_xy = np.array(
                    [[cell[0, 0], cell[1, 0]], [cell[0, 1], cell[1, 1]]],
                    dtype=float,
                )
                uv = np.linalg.solve(mat_xy, pos_eff[:, :2].T).T
                if not bool(atoms.pbc[0]):
                    mask = mask & (uv[:, 0] >= 0.0) & (uv[:, 0] < 1.0)
                if not bool(atoms.pbc[1]):
                    mask = mask & (uv[:, 1] >= 0.0) & (uv[:, 1] < 1.0)
        elif not bool(atoms.pbc.all()) and np.any(mask):
            # Restrict deletions to the insertion box along non-periodic axes
            # so every deletion has a nonzero reverse insertion probability.
            scaled = atoms.get_scaled_positions(wrap=False)
            for axis in range(3):
                if not bool(atoms.pbc[axis]):
                    mask = (
                        mask
                        & (scaled[:, axis] >= 0.0)
                        & (scaled[:, axis] < 1.0)
                    )
        return np.flatnonzero(mask)

    def _total_exchangeable(self, atoms: Atoms) -> int:
        # Count total non-fixed exchangeable species in the cell so min_n/max_n
        # stay invariant under DisplacementMove across z_bounds.
        mask = np.isin(atoms.numbers, self.elements)
        fixed = _fixed_mask(atoms)
        if fixed is not None:
            mask = mask & (~fixed)
        return int(np.count_nonzero(mask))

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
        volume = self._exchange_volume(atoms)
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
            volume,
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
        saved_arrays = {k: v[index].copy() for k, v in atoms.arrays.items()}
        saved_constraints = [c.copy() for c in atoms.constraints]
        atoms.pop(index)
        return (
            "delete",
            z,
            position,
            volume,
            n_species,
            index,
            saved_arrays,
            saved_constraints,
        )

    def revert(self, atoms: Atoms, trial: Any) -> None:
        kind = trial[0]
        if kind == "insert":
            atoms.pop()
        elif len(trial) >= 8:
            index = int(trial[5])
            saved_arrays = trial[6]
            saved_constraints = trial[7]
            new_arrays: dict[str, np.ndarray] = {}
            for k, arr in atoms.arrays.items():
                if k in saved_arrays:
                    new_arrays[k] = np.insert(
                        arr, index, saved_arrays[k], axis=0
                    )
                else:
                    new_arrays[k] = arr
            atoms.constraints = []
            atoms.arrays = new_arrays
            atoms.constraints = saved_constraints
        else:
            z, position = trial[1], trial[2]
            atoms.append(Atom(symbol=chemical_symbols[z], position=position))

    def _resolve_mu(self, z: int, ensemble: Any) -> float:
        src = (
            ensemble.chemical_potential
            if self.chemical_potential is None
            else self.chemical_potential
        )
        if isinstance(src, Mapping):
            if z not in src:
                raise KeyError(
                    f"chemical_potential mapping has no entry for Z={z}"
                )
            return float(src[z])
        return float(src)

    def _resolve_lam(self, z: int, ensemble: Any) -> float:
        src = (
            ensemble.de_broglie
            if self.de_broglie is None
            else self.de_broglie
        )
        if src is None:
            return thermal_de_broglie(
                float(atomic_masses[z]), ensemble.temperature
            )
        if isinstance(src, Mapping):
            if z not in src:
                return thermal_de_broglie(
                    float(atomic_masses[z]), ensemble.temperature
                )
            return float(src[z])
        return float(src)

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        kind, z, _, volume, n_old = trial[:5]
        beta = ensemble.beta
        mu = self._resolve_mu(int(z), ensemble)
        lam = self._resolve_lam(int(z), ensemble)
        if kind == "insert":
            return (
                beta * mu
                + np.log(volume)
                - 3.0 * np.log(lam)
                - np.log(n_old + 1)
            )
        return -beta * mu + np.log(n_old) + 3.0 * np.log(lam) - np.log(volume)
