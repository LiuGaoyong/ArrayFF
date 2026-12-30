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
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atom, Atoms, units
from ase.constraints import FixAtoms, FixCartesian
from ase.data import (
    atomic_masses,
    atomic_numbers,
    chemical_symbols,
    covalent_radii,
)

__all__ = [
    "DisplacementMove",
    "InsertDeleteMove",
    "MoleculeInsertDeleteMove",
    "Move",
    "RigidBodyMove",
    "SwapMove",
    "TransmutationMove",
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


def _any_fixed_mask(atoms: Atoms) -> np.ndarray | None:
    """Boolean mask of atoms pinned by ASE ``FixAtoms`` or ``FixCartesian``."""
    mask: np.ndarray | None = None
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            if mask is None:
                mask = np.zeros(len(atoms), dtype=bool)
            mask[constraint.get_indices()] = True
        elif isinstance(constraint, FixCartesian):
            c_idx = np.asarray(constraint.index, dtype=int).reshape(-1)
            c_mask = np.asarray(constraint.mask, dtype=bool).reshape(-1, 3)
            if c_mask.shape[0] == 1 and len(c_idx) > 1:
                any_fixed = np.full(len(c_idx), bool(np.any(c_mask[0])))
            else:
                any_fixed = np.any(c_mask, axis=1)
            pinned = c_idx[any_fixed]
            if pinned.size > 0:
                if mask is None:
                    mask = np.zeros(len(atoms), dtype=bool)
                mask[pinned] = True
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
        fixed = _any_fixed_mask(atoms)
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
        swap_arrays: Sequence[str] = (
            "masses",
            "initial_charges",
            "initial_magmoms",
        ),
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
        self.swap_arrays: tuple[str, ...] = tuple(str(k) for k in swap_arrays)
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
        fixed = _any_fixed_mask(atoms)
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

    def _swap_species_arrays(self, atoms: Atoms, i: int, j: int) -> None:
        numbers = atoms.numbers
        numbers[i], numbers[j] = numbers[j], numbers[i]
        for key in self.swap_arrays:
            arr = atoms.arrays.get(key)
            if arr is not None:
                val_i = arr[i]
                tmp = val_i.copy() if isinstance(val_i, np.ndarray) else val_i
                arr[i] = arr[j]
                arr[j] = tmp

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
        fixed = _any_fixed_mask(atoms)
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
        fixed = _any_fixed_mask(atoms)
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
        fixed = _any_fixed_mask(atoms)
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


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues 3x3 rotation matrix around unit ``axis`` by ``angle`` rad."""
    ux, uy, uz = float(axis[0]), float(axis[1]), float(axis[2])
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    omc = 1.0 - c
    return np.array(
        [
            [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
            [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
            [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
        ],
        dtype=float,
    )


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    while True:
        v = rng.standard_normal(3)
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            return v / n


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    """Haar-uniform 3x3 rotation matrix via unit quaternion."""
    q = rng.standard_normal(4)
    q = q / float(np.linalg.norm(q))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _unwrap_group_positions(
    atoms: Atoms, indices: np.ndarray
) -> np.ndarray:
    """Unwrap molecule positions under MIC via a minimum spanning tree."""
    pos = np.asarray(atoms.positions[indices], dtype=float).copy()
    n = len(pos)
    if n <= 1 or not atoms.pbc.any():
        return pos
    from arrayff.neighbors._mic import displacements_mic

    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if n == 2:
        delta = displacements_mic(pos[1:2] - pos[0:1], cell, pbc)
        pos[1] = pos[0] + delta[0]
        return pos
    unwrapped = np.empty_like(pos)
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    unwrapped[0] = pos[0]
    best_dist = np.full(n, np.inf, dtype=float)
    best_parent = np.zeros(n, dtype=int)
    best_vec = np.zeros((n, 3), dtype=float)
    vecs0 = displacements_mic(pos - pos[0], cell, pbc)
    dists0 = np.linalg.norm(vecs0, axis=1)
    best_dist[1:] = dists0[1:]
    best_vec[1:] = vecs0[1:]
    for _ in range(n - 1):
        cand = np.where(visited, np.inf, best_dist)
        nxt = int(np.argmin(cand))
        visited[nxt] = True
        unwrapped[nxt] = unwrapped[best_parent[nxt]] + best_vec[nxt]
        rem = np.flatnonzero(~visited)
        if rem.size == 0:
            break
        v_nxt = displacements_mic(pos[rem] - pos[nxt], cell, pbc)
        d_nxt = np.linalg.norm(v_nxt, axis=1)
        better = d_nxt < best_dist[rem]
        if np.any(better):
            upd = rem[better]
            best_dist[upd] = d_nxt[better]
            best_parent[upd] = nxt
            best_vec[upd] = v_nxt[better]
    return unwrapped


class RigidBodyMove(Move):
    """Symmetric rigid-body translation + rotation of a multi-atom molecule.

    Molecule membership is taken from ``groups`` (explicit sequences of atom
    indices) or dynamically from an integer per-atom array (``mol_id_key``,
    defaulting to ``"mol-id"`` / ``"mol_id"``, ignoring entries ``<= 0``).
    Any molecule containing a ``FixAtoms`` atom is skipped.
    """

    def __init__(
        self,
        *,
        max_trans: float = 0.2,
        max_angle: float = 0.25,
        groups: Sequence[Sequence[int]] | None = None,
        mol_id_key: str = "mol-id",
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if max_trans < 0.0 or max_angle < 0.0:
            raise ValueError("max_trans and max_angle must be non-negative")
        if max_trans == 0.0 and max_angle == 0.0:
            raise ValueError("At least one of max_trans or max_angle must > 0")
        self.max_trans = float(max_trans)
        self.max_angle = float(max_angle)
        self.groups = (
            None
            if groups is None
            else tuple(tuple(int(i) for i in g) for g in groups if len(g) > 0)
        )
        self.mol_id_key = str(mol_id_key)

    def _active_groups(self, atoms: Atoms) -> list[np.ndarray]:
        fixed = _any_fixed_mask(atoms)
        raw: list[np.ndarray] = []
        if self.groups is not None:
            for g in self.groups:
                idx = np.asarray(g, dtype=int)
                if idx.size > 0 and int(idx.max()) < len(atoms):
                    raw.append(idx)
        else:
            arr = atoms.arrays.get(self.mol_id_key)
            if arr is None and self.mol_id_key == "mol-id":
                arr = atoms.arrays.get("mol_id")
            if arr is not None:
                ids = np.asarray(arr, dtype=int)
                for mid in np.unique(ids):
                    if int(mid) <= 0:
                        continue
                    raw.append(np.flatnonzero(ids == mid))
        if fixed is None:
            return raw
        return [idx for idx in raw if not bool(np.any(fixed[idx]))]

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        del ensemble
        groups = self._active_groups(atoms)
        if not groups:
            return None
        idx = groups[int(rng.integers(0, len(groups)))]
        previous = atoms.positions[idx].copy()
        unwrapped = _unwrap_group_positions(atoms, idx)
        masses = np.asarray(atoms.get_masses(), dtype=float)[idx]
        com = (masses[:, None] * unwrapped).sum(axis=0) / float(masses.sum())
        rel = unwrapped - com
        if self.max_angle > 0.0 and len(idx) > 1:
            axis = _random_unit_vector(rng)
            angle = float(rng.uniform(-self.max_angle, self.max_angle))
            rot = _rotation_matrix(axis, angle)
            rel = rel @ rot.T
        delta = (
            rng.uniform(-self.max_trans, self.max_trans, size=3)
            if self.max_trans > 0.0
            else np.zeros(3, dtype=float)
        )
        new_pos = com + delta + rel
        if atoms.pbc.any():
            cell = np.asarray(atoms.cell.array, dtype=float)
            pbc = np.asarray(atoms.pbc, dtype=bool)
            if int(np.linalg.matrix_rank(cell)) == 3:
                inv_t = np.linalg.inv(cell.T)
                new_com = com + delta
                scaled = inv_t @ new_com
                shift = np.floor(scaled[pbc]) @ cell[pbc]
                new_pos = new_pos - shift
        atoms.positions[idx] = new_pos
        return idx, previous

    def revert(self, atoms: Atoms, trial: Any) -> None:
        idx, previous = trial
        atoms.positions[idx] = previous


class MoleculeInsertDeleteMove(Move):
    """Grand-canonical insertion/deletion of multi-atom rigid molecules.

    Inserted molecules receive a fresh positive integer tag in ``mol_id_key``
    (default ``"mol-id"``) so deletion selects whole molecules cleanly.

    Supports an optional ``proposal_sampler(atoms, rng) -> (mol_atoms, log_q)``
    (e.g. an :mod:`adsorption` pose generator) and optional
    ``reverse_log_q(host_atoms, mol_atoms) -> float`` to incorporate exact
    Rosenbluth / configurational-bias acceptance weights in :meth:`log_bias`.
    """

    def __init__(
        self,
        template: Atoms,
        *,
        min_n: int = 0,
        max_n: int | None = None,
        z_bounds: tuple[float, float] | None = None,
        chemical_potential: float | None = None,
        de_broglie: float | None = None,
        mol_id_key: str = "mol-id",
        proposal_sampler: Callable[
            [Atoms, np.random.Generator], tuple[Atoms, float] | None
        ]
        | None = None,
        reverse_log_q: Callable[[Atoms, Atoms], float] | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if len(template) == 0:
            raise ValueError("template molecule must contain at least 1 atom")
        self.template = template.copy()
        self.template.calc = None
        self.template_numbers = tuple(int(z) for z in self.template.numbers)
        self.template_mass = float(np.sum(self.template.get_masses()))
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
        self.chemical_potential = (
            None if chemical_potential is None else float(chemical_potential)
        )
        if de_broglie is not None and float(de_broglie) <= 0.0:
            raise ValueError("de_broglie must be positive")
        self.de_broglie = None if de_broglie is None else float(de_broglie)
        self.mol_id_key = str(mol_id_key)
        if (proposal_sampler is None) != (reverse_log_q is None):
            raise ValueError(
                "proposal_sampler and reverse_log_q must both be provided "
                "or both be None to preserve detailed balance."
            )
        self.proposal_sampler = proposal_sampler
        self.reverse_log_q = reverse_log_q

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
        return area_xy * (self.z_bounds[1] - self.z_bounds[0])

    def _all_molecule_groups(
        self, atoms: Atoms
    ) -> list[tuple[int, np.ndarray]]:
        arr = atoms.arrays.get(self.mol_id_key)
        if arr is None:
            return []
        ids = np.asarray(arr, dtype=int)
        fixed = _any_fixed_mask(atoms)
        out: list[tuple[int, np.ndarray]] = []
        for mid in np.unique(ids):
            if int(mid) <= 0:
                continue
            idx = np.flatnonzero(ids == mid)
            if fixed is not None and bool(np.any(fixed[idx])):
                continue
            nums = tuple(int(z) for z in atoms.numbers[idx])
            if nums == self.template_numbers:
                out.append((int(mid), idx))
        return out

    def _com_in_exchange_region(
        self,
        atoms: Atoms,
        com: np.ndarray,
        cell: np.ndarray | None,
    ) -> bool:
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if self.z_bounds is not None:
            assert cell is not None
            z_lo, z_hi = self.z_bounds
            com_eff = com.copy()
            if bool(pbc[2]):
                cz = float(cell[2, 2])
                lz = abs(cz)
                k = np.floor((com_eff[2] - z_lo) / lz)
                sign_cz = 1.0 if cz > 0.0 else -1.0
                com_eff = com_eff - (k * sign_cz) * cell[2]
            if not (z_lo <= float(com_eff[2]) <= z_hi):
                return False
            if not bool(pbc[0]) or not bool(pbc[1]):
                mat_xy = np.array(
                    [[cell[0, 0], cell[1, 0]], [cell[0, 1], cell[1, 1]]],
                    dtype=float,
                )
                uv = np.linalg.solve(mat_xy, com_eff[:2])
                if not bool(pbc[0]) and not (0.0 <= float(uv[0]) < 1.0):
                    return False
                if not bool(pbc[1]) and not (0.0 <= float(uv[1]) < 1.0):
                    return False
            return True
        if not bool(pbc.all()):
            cell_arr = np.asarray(atoms.cell.array, dtype=float)
            scaled = np.linalg.solve(cell_arr.T, com)
            for axis in range(3):
                if not bool(pbc[axis]) and not (
                    0.0 <= float(scaled[axis]) < 1.0
                ):
                    return False
        return True

    def _molecule_groups(self, atoms: Atoms) -> list[tuple[int, np.ndarray]]:
        all_groups = self._all_molecule_groups(atoms)
        if not all_groups:
            return []
        need_region = self.z_bounds is not None or not bool(atoms.pbc.all())
        if not need_region:
            return all_groups
        cell = (
            self._validate_z_bounds_cell(atoms)[0]
            if self.z_bounds is not None
            else None
        )
        masses_all = np.asarray(atoms.get_masses(), dtype=float)
        out: list[tuple[int, np.ndarray]] = []
        for mid, idx in all_groups:
            unwrapped = _unwrap_group_positions(atoms, idx)
            m = masses_all[idx]
            m_sum = float(m.sum())
            com = (
                (m[:, None] * unwrapped).sum(axis=0) / m_sum
                if m_sum > 0.0
                else unwrapped.mean(axis=0)
            )
            if self._com_in_exchange_region(atoms, com, cell):
                out.append((mid, idx))
        return out

    def _next_mol_id(self, atoms: Atoms) -> int:
        arr = atoms.arrays.get(self.mol_id_key)
        if arr is None or len(arr) == 0:
            return 1
        return int(np.max(arr)) + 1

    def _ensure_mol_id_array(self, atoms: Atoms) -> None:
        if self.mol_id_key not in atoms.arrays:
            atoms.new_array(
                self.mol_id_key, np.zeros(len(atoms), dtype=np.int64)
            )

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        del ensemble
        n_total = len(self._all_molecule_groups(atoms))
        groups = self._molecule_groups(atoms)
        n_region = len(groups)
        if rng.random() < 0.5:
            if self.max_n is not None and n_total >= self.max_n:
                return None
            return self._insert(atoms, rng, n_region)
        if n_total <= self.min_n or n_region == 0:
            return None
        return self._delete(atoms, rng, groups)

    def _insert(
        self, atoms: Atoms, rng: np.random.Generator, n_old: int
    ) -> Any:
        self._ensure_mol_id_array(atoms)
        volume = self._exchange_volume(atoms)
        log_q_extra = 0.0
        if self.proposal_sampler is not None:
            sampled = self.proposal_sampler(atoms, rng)
            if sampled is None:
                return None
            mol, log_q = sampled
            mol = mol.copy()
            if tuple(int(z) for z in mol.numbers) != self.template_numbers:
                raise ValueError(
                    "proposal_sampler returned atomic numbers "
                    f"{tuple(int(z) for z in mol.numbers)} matching neither "
                    f"order nor stoichiometry of template "
                    f"{self.template_numbers}."
                )
            # Proposal density q(pose) replaces uniform (1 / V):
            # acceptance ratio picks up -log(V * q(pose)) = -log(V) - log_q.
            log_q_extra = -float(np.log(max(volume, 1e-300))) - float(log_q)
        else:
            mol = self.template.copy()
            com = mol.get_center_of_mass()
            rel = mol.positions - com
            rot = _random_so3(rng)
            if self.z_bounds is None:
                origin = rng.random(3) @ atoms.cell.array
            else:
                cell, _ = self._validate_z_bounds_cell(atoms)
                uv = rng.random(2)
                xy = uv[0] * cell[0] + uv[1] * cell[1]
                z_pos = float(rng.uniform(self.z_bounds[0], self.z_bounds[1]))
                origin = np.array([xy[0], xy[1], z_pos], dtype=float)
            mol.positions = origin + rel @ rot.T

        new_id = self._next_mol_id(atoms)
        mol.new_array(
            self.mol_id_key, np.full(len(mol), new_id, dtype=np.int64)
        )
        n_before = len(atoms)
        atoms.extend(mol)
        return ("insert", n_before, len(mol), volume, n_old, log_q_extra)

    def _delete(
        self,
        atoms: Atoms,
        rng: np.random.Generator,
        groups: list[tuple[int, np.ndarray]],
    ) -> Any:
        pick = int(rng.integers(0, len(groups)))
        _, idx = groups[pick]
        volume = self._exchange_volume(atoms)
        n_old = len(groups)
        removed_mol = atoms[idx].copy()
        saved_arrays = {k: v.copy() for k, v in atoms.arrays.items()}
        saved_constraints = [c.copy() for c in atoms.constraints]
        keep = np.ones(len(atoms), dtype=bool)
        keep[idx] = False
        new_arrays = {k: v[keep] for k, v in atoms.arrays.items()}
        atoms.constraints = []
        atoms.arrays = new_arrays
        # Re-index FixAtoms and FixCartesian constraints if present.
        kept_indices = np.flatnonzero(keep)
        old_to_new = {int(o): i for i, o in enumerate(kept_indices)}
        rebuilt_c = []
        for c in saved_constraints:
            if isinstance(c, FixAtoms):
                new_fix = [
                    old_to_new[int(i)]
                    for i in c.get_indices()
                    if int(i) in old_to_new
                ]
                if new_fix:
                    rebuilt_c.append(FixAtoms(indices=new_fix))
            elif isinstance(c, FixCartesian):
                c_idx = np.asarray(c.index, dtype=int).reshape(-1)
                c_mask = np.asarray(c.mask, dtype=bool)
                if c_mask.ndim == 1:
                    new_fc = [
                        old_to_new[int(i)]
                        for i in c_idx
                        if int(i) in old_to_new
                    ]
                    if new_fc:
                        arg: Any = new_fc[0] if len(new_fc) == 1 else new_fc
                        rebuilt_c.append(
                            FixCartesian(arg, mask=c_mask.copy())
                        )
                else:
                    for old_i, m_row in zip(
                        c_idx, c_mask.reshape(-1, 3), strict=True
                    ):
                        if int(old_i) in old_to_new:
                            rebuilt_c.append(
                                FixCartesian(
                                    old_to_new[int(old_i)],
                                    mask=m_row.copy(),
                                )
                            )
            else:
                rebuilt_c.append(c.copy())
        atoms.constraints = rebuilt_c

        log_q_extra = 0.0
        if self.reverse_log_q is not None:
            log_q_rev = float(self.reverse_log_q(atoms, removed_mol))
            log_q_extra = float(np.log(max(volume, 1e-300))) + log_q_rev

        return (
            "delete",
            saved_arrays,
            saved_constraints,
            volume,
            n_old,
            log_q_extra,
        )

    def revert(self, atoms: Atoms, trial: Any) -> None:
        kind = trial[0]
        if kind == "insert":
            n_before = int(trial[1])
            del atoms[n_before:]
        else:
            saved_arrays = trial[1]
            saved_constraints = trial[2]
            atoms.constraints = []
            atoms.arrays = {k: v.copy() for k, v in saved_arrays.items()}
            atoms.constraints = [c.copy() for c in saved_constraints]

    def _resolve_mu(self, ensemble: Any) -> float:
        if self.chemical_potential is not None:
            return self.chemical_potential
        src = ensemble.chemical_potential
        if isinstance(src, Mapping):
            raise ValueError(
                "Pass chemical_potential directly to MoleculeInsertDeleteMove "
                "when ensemble.chemical_potential is an element mapping."
            )
        return float(src)

    def _resolve_lam(self, ensemble: Any) -> float:
        if self.de_broglie is not None:
            return self.de_broglie
        src = getattr(ensemble, "de_broglie", None)
        explicit = getattr(ensemble, "_de_broglie_explicit", True)
        if explicit and isinstance(src, (int, float)):
            return float(src)
        return thermal_de_broglie(self.template_mass, ensemble.temperature)

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        kind = trial[0]
        volume = float(trial[3])
        n_old = int(trial[4])
        log_q_extra = float(trial[5])
        beta = float(ensemble.beta)
        mu = self._resolve_mu(ensemble)
        lam = self._resolve_lam(ensemble)
        if kind == "insert":
            return (
                beta * mu
                + float(np.log(volume))
                - 3.0 * float(np.log(lam))
                - float(np.log(n_old + 1))
                + log_q_extra
            )
        return (
            -beta * mu
            + float(np.log(n_old))
            + 3.0 * float(np.log(lam))
            - float(np.log(volume))
            + log_q_extra
        )


def _parse_z(item: int | str) -> int:
    if isinstance(item, str):
        if item not in atomic_numbers:
            raise ValueError(f"Unknown chemical symbol {item!r}")
        return int(atomic_numbers[item])
    return int(item)


class TransmutationMove(Move):
    """Semi-grand-canonical identity mutation (fixed total atom count N).

    Picks an eligible non-fixed atom uniformly and mutates its atomic number
    ``z_old -> z_new`` uniformly among the remaining species in ``elements``.
    The proposal is strictly symmetric so detailed balance contributes
    ``log_bias = beta * (mu[z_new] - mu[z_old])``.
    """

    def __init__(
        self,
        elements: Sequence[int | str],
        *,
        chemical_potentials: Mapping[int | str, float] | None = None,
        allowed_indices: Sequence[int] | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        parsed = tuple(dict.fromkeys(_parse_z(e) for e in elements))
        if len(parsed) < 2:
            raise ValueError(
                "TransmutationMove requires at least two distinct elements"
            )
        self.elements = parsed
        self.chemical_potentials: dict[int, float] | None = (
            None
            if chemical_potentials is None
            else {_parse_z(k): float(v) for k, v in chemical_potentials.items()}
        )
        self.allowed_indices = (
            None
            if allowed_indices is None
            else tuple(sorted({int(i) for i in allowed_indices}))
        )

    def _eligible(self, atoms: Atoms) -> np.ndarray:
        mask = np.isin(atoms.numbers, self.elements)
        fixed = _any_fixed_mask(atoms)
        if fixed is not None:
            mask &= ~fixed
        if self.allowed_indices is not None:
            allow = np.zeros(len(atoms), dtype=bool)
            for idx in self.allowed_indices:
                if 0 <= idx < len(atoms):
                    allow[idx] = True
            mask &= allow
        return np.flatnonzero(mask)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        del ensemble
        eligible = self._eligible(atoms)
        if eligible.size == 0:
            return None
        index = int(rng.choice(eligible))
        z_old = int(atoms.numbers[index])
        others = [z for z in self.elements if z != z_old]
        z_new = int(others[int(rng.integers(0, len(others)))])

        saved_mass = (
            float(atoms.arrays["masses"][index])
            if "masses" in atoms.arrays
            else None
        )
        atoms.numbers[index] = z_new
        if "masses" in atoms.arrays:
            atoms.arrays["masses"][index] = float(atomic_masses[z_new])
        return index, z_old, z_new, saved_mass

    def revert(self, atoms: Atoms, trial: Any) -> None:
        index, z_old, _, saved_mass = trial
        atoms.numbers[int(index)] = int(z_old)
        if saved_mass is not None and "masses" in atoms.arrays:
            atoms.arrays["masses"][int(index)] = float(saved_mass)

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        _, z_old, z_new, _ = trial
        mu_map = (
            self.chemical_potentials
            if self.chemical_potentials is not None
            else getattr(ensemble, "chemical_potentials", None)
        )
        if mu_map is None:
            raise ValueError(
                "TransmutationMove requires chemical_potentials on the move "
                "or SemiGrandCanonical sampler."
            )
        return float(ensemble.beta) * (
            float(mu_map[int(z_new)]) - float(mu_map[int(z_old)])
        )
