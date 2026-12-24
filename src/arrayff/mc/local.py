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

from arrayff.core.dispatch import to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.mc.moves import DisplacementMove, SwapMove, TransmutationMove
from arrayff.models.base import Potential
from arrayff.neighbors._mic import displacements_mic
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable
from arrayff.neighbors.container import Neighbors

__all__ = ["LocalEnergy"]


def _within(atoms: Atoms, points: np.ndarray, radius: float) -> np.ndarray:
    """Indices within ``radius`` of any point (minimum image)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    periodic = np.asarray(atoms.pbc, dtype=bool)
    mask = np.zeros(len(atoms), dtype=bool)
    has_cell = bool(periodic.any()) and float(np.abs(cell).sum()) > 0.0
    for point in points:
        delta = positions - point
        if has_cell:
            delta = displacements_mic(delta, cell, periodic)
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


def _table_driven(potential: Any) -> bool:
    """Whether ``potential`` runs kernels on a cached neighbour table.

    Compiled kernels are excluded: every sub-system has a new shape and
    would trigger a recompilation.
    """
    return isinstance(potential, Potential) and not potential._compiles


class LocalEnergy:
    """Incremental ``dE`` for one-atom displacement and swap moves.

    ``max_fraction``: above this share of the system the update falls back
    to a full evaluation, which is then cheaper.
    """

    def __init__(self, potential: Any, *, max_fraction: float = 0.5) -> None:
        self.potential = potential
        self.max_fraction = float(max_fraction)
        self._cache: np.ndarray | None = None
        self._pending: tuple[np.ndarray, np.ndarray] | None = None
        # Flat, source-sorted numpy edges of the last accepted state's table.
        self._edges_of: Any = None
        self._edges: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any] | None
        ) = None
        self._saved_edges: tuple[Any, Any] | None = None
        self._table_dirty: bool = False

    def applies(self, move: Any) -> bool:
        """Whether this move can use the incremental path on this potential."""
        if not isinstance(
            move, (DisplacementMove, SwapMove, TransmutationMove)
        ):
            return False
        if getattr(self.potential, "_compiles", False):
            return False
        if getattr(self.potential, "asap_cutoff", False):
            # EMT(asap_cutoff=True) derives cutoff/gamma from the species
            # present in the evaluated Atoms, so a sub-cluster omitting a
            # heavy element yields a different cutoff than the full cell.
            return False
        components = getattr(self.potential, "components", None)
        if components and any(
            getattr(c, "_compiles", False)
            or getattr(c, "asap_cutoff", False)
            for c in components
        ):
            return False
        if getattr(self.potential, "supports_charges", False):
            return False
        if not self.potential.supports("energies"):
            return False
        name = str(getattr(self.potential, "name", ""))
        blocked = {
            "reaxff",
            "dftd3",
            "qeq",
            "eem",
            "pqeq",
            "kc",
            "ilp",
            "nequip",
            "deepmd",
            "committee",
            "external_ase",
        }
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
        self._edges_of = None
        self._edges = None
        self._saved_edges = None
        self._table_dirty = False

    def discard(self) -> None:
        """Drop a trial update after the move was rejected."""
        self._pending = None
        if self._saved_edges is not None:
            self._edges_of, self._edges = self._saved_edges
            self._saved_edges = None
            self._table_dirty = True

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
        update = None
        if _table_driven(self.potential):
            try:
                update = self._from_table(atoms, move, trial)
            except ScopeError:
                # No array-level per-atom kernel (e.g. MEAM evaluates
                # per-atom energies only through ``evaluate``).
                update = None
        if update is None:
            affected, region = self._regions(atoms, move, trial)
            if affected.size == 0:
                return None
            updated = self._energies_of(atoms, affected, region)
            update = None if updated is None else (affected, updated)
        if update is None:
            # The neighbourhood covers most of the system: one full pass of
            # per-atom energies costs the same as the total energy and keeps
            # the cache valid, so the next step needs no rebuild.
            update = self._full(atoms)
        affected, updated = update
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
        self._saved_edges = None
        self._table_dirty = False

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
        if isinstance(move, TransmutationMove):
            return atoms.positions[[int(trial[0])]]
        first, second = int(trial[0]), int(trial[1])
        return atoms.positions[[first, second]]

    def _energies_of(
        self, atoms: Atoms, affected: np.ndarray, region: np.ndarray
    ) -> np.ndarray | None:
        """Energies of ``affected`` atoms, or ``None`` to use a full pass."""
        if len(region) > self.max_fraction * len(atoms):
            return None
        cluster = atoms[region]
        energies = np.asarray(self.potential.energies(cluster), dtype=float)
        locate = {int(index): row for row, index in enumerate(region)}
        rows = [locate[int(index)] for index in affected]
        return energies[rows]

    def _flat_edges(
        self, table: Neighbors, n_atoms: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        """``(source, target, shift, start)`` of ``table``, cached per table.

        The potential's cache hands back the same object until it rebuilds
        (and updates shifts in place after a wrap), so flattening runs once
        per rebuild instead of once per step.
        """
        if self._edges_of is not table or self._edges is None:
            pairs = table.pairs.to_backend("numpy")
            if isinstance(pairs, NeighborPaddedTable):
                edges = pairs.to_edgelist()
            else:
                edges = pairs
            source = np.asarray(edges.source, dtype=np.int64)
            target = np.asarray(edges.target, dtype=np.int64)
            order = np.argsort(source, kind="stable")
            start = np.searchsorted(source[order], np.arange(n_atoms + 1))
            self._edges_of = table
            cached = (source[order], target[order], order, start, pairs)
            self._edges = cached
        else:
            cached = self._edges
            pairs = cached[4]
            if table.pairs is not pairs:
                pairs = table.pairs.to_backend("numpy")
        source, target, order, start, _ = cached
        return source, target, order, start, pairs

    def _from_table(
        self, atoms: Atoms, move: Any, trial: Any
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Exact per-atom update from the potential's cached Verlet table.

        Pair, EAM, EMT and UF3 energies of atom ``i`` only use the edges
        centred on ``i`` (triplets are built from those edges).  The atoms
        whose energy changes are the moved ones and their table neighbours
        (the table holds every pair within ``cutoff + skin``, before and
        after the move).  Keeping their edges and remapping indices onto the
        atoms they touch reproduces their energies.  No neighbour search
        runs unless the potential's own cache rebuilds.
        """
        potential = self.potential
        prev_ver = potential._neighbors.version
        prev_table = potential._neighbors._value
        prev_edges = (
            self._edges
            if self._edges is not None
            and (self._edges_of is prev_table or self._table_dirty)
            else None
        )
        saved_state = (self._edges_of, self._edges)
        # Only the pairs are read here: skip whole-system many-body tables
        # when the potential can build them lazily (MEAM).
        pairs_only = getattr(potential, "_verlet_pairs", None)
        table = (
            pairs_only(atoms)
            if pairs_only is not None
            else potential._table(atoms)
        )
        rebuilt = potential._neighbors.version != prev_ver
        need_prev = rebuilt or self._table_dirty
        if (
            need_prev
            and isinstance(move, DisplacementMove)
            and prev_edges is None
        ):
            # Table rebuilt with no pre-move edge list cached: fall back to
            # _regions so atoms left behind by a large jump are included.
            return None
        source, target, order, start, pairs = self._flat_edges(
            table, len(atoms)
        )
        if rebuilt or self._table_dirty:
            self._saved_edges = saved_state
        else:
            self._saved_edges = None
        moved = np.unique(self._moved(move, trial))
        spans = [np.arange(int(start[m]), int(start[m + 1])) for m in moved]
        around_parts = [target[s] for s in spans] + [moved]
        if need_prev and prev_edges is not None:
            old_target, old_start = prev_edges[1], prev_edges[3]
            if len(old_start) == len(atoms) + 1:
                for m in moved:
                    around_parts.append(
                        old_target[int(old_start[m]) : int(old_start[m + 1])]
                    )
        around = np.concatenate(around_parts)
        affected = np.unique(around)
        rows = np.concatenate(
            [np.arange(int(start[a]), int(start[a + 1])) for a in affected]
        )
        nodes = np.union1d(affected, target[rows])
        if len(nodes) > self.max_fraction * len(atoms):
            # Signal "too large": try_delta takes the full per-atom pass.
            return self._full(atoms)
        remap = np.full(len(atoms), -1, dtype=np.int64)
        remap[nodes] = np.arange(len(nodes))
        cluster = atoms[nodes]
        if isinstance(pairs, NeighborPaddedTable) and (
            potential.layout == "padded"
        ):
            sub = self._padded_rows(pairs, affected, nodes, remap, start)
            return self._cluster_energies(cluster, sub, affected, remap)
        # Shifts are read now: they may be rewritten in place after a wrap.
        original = order[rows]
        if isinstance(pairs, NeighborPaddedTable):
            # to_edgelist keeps the row-major order of the masked entries.
            flat = np.flatnonzero(np.asarray(pairs.mask, dtype=bool))
            shift = np.asarray(pairs.shift).reshape(-1, 3)[flat[original]]
        else:
            shift = np.stack(
                [
                    np.asarray(pairs.shift_x)[original],
                    np.asarray(pairs.shift_y)[original],
                    np.asarray(pairs.shift_z)[original],
                ],
                axis=1,
            )
        shift = shift.astype(np.int64)
        sub: NeighborEdgeList | NeighborPaddedTable = NeighborEdgeList(
            source=remap[source[rows]],
            target=remap[target[rows]],
            shift_x=shift[:, 0].copy(),
            shift_y=shift[:, 1].copy(),
            shift_z=shift[:, 2].copy(),
        )
        if potential.layout == "padded":
            sub = sub.to_padded(len(nodes), max_neighbors=None)
        return self._cluster_energies(cluster, sub, affected, remap)

    @staticmethod
    def _padded_rows(
        pairs: NeighborPaddedTable,
        affected: np.ndarray,
        nodes: np.ndarray,
        remap: np.ndarray,
        start: np.ndarray,
    ) -> NeighborPaddedTable:
        """Cluster padded table copied straight from the affected rows.

        Equal, entry for entry, to ``to_padded`` of the cluster edge list:
        a padded row keeps its real entries left-packed in edge order, and
        only affected atoms own edges, so every other row stays empty.
        """
        counts = start[affected + 1] - start[affected]
        width = int(counts.max(initial=0))
        size = len(nodes)
        index = np.zeros((size, width), dtype=np.int64)
        shift = np.zeros((size, width, 3), dtype=np.int64)
        mask = np.zeros((size, width), dtype=bool)
        if width == 0:
            return NeighborPaddedTable(index=index, shift=shift, mask=mask)
        keep = np.asarray(pairs.mask, dtype=bool)[affected, :width]
        local = remap[affected]
        index[local] = np.where(
            keep, remap[np.asarray(pairs.index)[affected, :width]], 0
        )
        # Shifts are read now: they may be rewritten in place after a wrap.
        shift[local] = np.where(
            keep[..., None], np.asarray(pairs.shift)[affected, :width], 0
        )
        mask[local] = keep
        return NeighborPaddedTable(index=index, shift=shift, mask=mask)

    def _cluster_energies(
        self,
        cluster: Atoms,
        sub: NeighborEdgeList | NeighborPaddedTable,
        affected: np.ndarray,
        remap: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Energies of ``affected`` from the cluster table ``sub``."""
        potential = self.potential
        sub = sub.to_backend(potential.backend, device=potential.device)
        # The cluster table is evaluated once, so many-body tables may drop
        # the Verlet margin when the potential supports it (MEAM).
        extend = getattr(potential, "_extend_once", None)
        if extend is None:
            extend = potential._extend_neighbors
        nbrs = extend(System.from_atoms(cluster), Neighbors(pairs=sub))
        system = System.from_atoms(
            cluster,
            potential.backend,
            dtype=potential.dtype,
            device=potential.device,
        )
        params = potential.element_parameters(system.elements)
        result = potential._evaluator.compute(
            system,
            nbrs,
            params,
            ("energies",),
            potential._resolve_method(None),
        )
        energies = np.asarray(to_numpy(result["energies"]), dtype=float)
        return affected, energies[remap[affected]]

    def _full(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        everything = np.arange(len(atoms))
        return everything, np.asarray(
            self.potential.energies(atoms), dtype=float
        )

    @staticmethod
    def _moved(move: Any, trial: Any) -> np.ndarray:
        if isinstance(move, (DisplacementMove, TransmutationMove)):
            return np.array([int(trial[0])])
        return np.array([int(trial[0]), int(trial[1])])
