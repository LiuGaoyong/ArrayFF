"""Array representation of one structure or a batch of structures.

:class:`System` is what kernels see instead of :class:`ase.Atoms`.  A batch
concatenates the atoms of ``n_graphs`` structures; ``batch[i]`` is the
structure of atom ``i`` and ``cell[b]`` the cell of structure ``b``.  A single
structure has ``n_graphs == 1`` and ``batch is None``, which keeps the
single-structure kernels free of gathers.
"""

from __future__ import annotations

import dataclasses as dc
import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do, dtype_of, segment_sum, to_backend
from arrayff.core.tree import static_field

#: Bounded cache ``(numbers_bytes, backend, device) -> (elements, species)``.
#: During MD, optimisation and MC atomic numbers rarely change across steps,
#: so caching skips ``np.unique`` sorting and repeated host-to-backend uploads.
_SPECIES_CACHE: OrderedDict[
    tuple[bytes, str, Any], tuple[np.ndarray, Any]
] = OrderedDict()
_SPECIES_LOCK = threading.Lock()
_SPECIES_CACHE_MAX = 16

__all__ = [
    "System",
    "graph_sum",
    "graph_volume",
    "lattice_shift",
]


@dc.dataclass(frozen=True)
class System:
    """Backend arrays of ``n_graphs`` structures.

    Attributes
    ----------
    positions:
        ``(N, 3)`` float positions.
    species:
        ``(N,)`` int index into ``elements``.
    cell:
        ``(B, 3, 3)`` float cells (zeros for structures without a cell).
    elements:
        ``(S,)`` sorted atomic numbers present (static).
    pbc:
        ``(B, 3)`` periodic flags (static, numpy).
    batch:
        ``(N,)`` int structure index, ``None`` for a single structure.
    n_graphs:
        Number of structures ``B`` (static).
    charges:
        Optional ``(N,)`` atomic charges.
    """

    positions: Any
    species: Any
    cell: Any
    elements: np.ndarray = dc.field(metadata={"static": True})
    pbc: np.ndarray = dc.field(metadata={"static": True})
    batch: Any = None
    n_graphs: int = static_field(default=1)
    charges: Any = None
    has_pbc: bool | None = static_field(default=None)

    def __post_init__(self) -> None:
        if self.has_pbc is None:
            object.__setattr__(self, "has_pbc", bool(np.any(self.pbc)))

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])

    def replace(self, **changes: Any) -> System:
        if "pbc" in changes and "has_pbc" not in changes:
            changes["has_pbc"] = bool(np.any(changes["pbc"]))
        return dc.replace(self, **changes)

    @classmethod
    def from_atoms(
        cls,
        atoms: Atoms,
        backend: str = "numpy",
        *,
        dtype: Any = None,
        device: Any = None,
    ) -> System:
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        key = (numbers.tobytes(), backend, device)
        with _SPECIES_LOCK:
            cached = _SPECIES_CACHE.get(key)
            if cached is not None:
                _SPECIES_CACHE.move_to_end(key)
        if cached is not None:
            elements, species_b = cached
        else:
            elements, species = np.unique(numbers, return_inverse=True)
            elements.flags.writeable = False
            species_b = to_backend(
                species.astype(np.int64), backend, device=device
            )
            if type(species_b) is np.ndarray:
                species_b.flags.writeable = False
            with _SPECIES_LOCK:
                _SPECIES_CACHE[key] = (elements, species_b)
                if len(_SPECIES_CACHE) > _SPECIES_CACHE_MAX:
                    _SPECIES_CACHE.popitem(last=False)
        options = dict(dtype=dtype, device=device)
        positions = to_backend(
            np.asarray(atoms.positions, dtype=np.float64), backend, **options
        )
        cell = to_backend(
            np.asarray(atoms.cell.array, dtype=np.float64).reshape(1, 3, 3),
            backend,
            **options,
        )
        pbc = np.asarray(atoms.pbc, dtype=bool).reshape(1, 3)
        return cls(
            positions=positions,
            species=species_b,
            cell=cell,
            elements=elements,
            pbc=pbc,
            has_pbc=bool(pbc.any()),
        )

    @classmethod
    def collate(
        cls,
        atoms_list: Sequence[Atoms],
        backend: str = "numpy",
        *,
        dtype: Any = None,
        device: Any = None,
    ) -> System:
        """Concatenate ``atoms_list`` into one batched system."""
        if not atoms_list:
            raise ValueError("collate needs at least one structure")
        for atoms in atoms_list:
            if not isinstance(atoms, Atoms):
                raise TypeError(
                    f"Expected ase.Atoms, got {type(atoms).__name__}"
                )
        numbers = np.concatenate(
            [np.asarray(a.numbers, dtype=np.int64) for a in atoms_list]
        )
        elements, species = np.unique(numbers, return_inverse=True)
        counts = [len(a) for a in atoms_list]
        options = dict(dtype=dtype, device=device)
        positions = np.concatenate(
            [np.asarray(a.positions, dtype=np.float64) for a in atoms_list]
        )
        cell = np.stack(
            [np.asarray(a.cell.array, dtype=np.float64) for a in atoms_list]
        )
        batch = np.repeat(np.arange(len(atoms_list)), counts)
        pbc = np.stack([np.asarray(a.pbc, dtype=bool) for a in atoms_list])
        return cls(
            positions=to_backend(positions, backend, **options),
            species=to_backend(species.astype(np.int64), backend, **options),
            cell=to_backend(cell, backend, **options),
            elements=elements,
            pbc=pbc,
            batch=to_backend(batch.astype(np.int64), backend, **options),
            n_graphs=len(atoms_list),
            has_pbc=bool(pbc.any()),
        )

    def atom_offsets(self) -> np.ndarray:
        """Index of the first atom of every structure (numpy)."""
        if self.batch is None:
            return np.zeros(1, dtype=np.int64)
        from arrayff.core.dispatch import to_numpy

        counts = np.bincount(
            np.asarray(to_numpy(self.batch)), minlength=self.n_graphs
        )
        return np.concatenate(([0], np.cumsum(counts)[:-1]))


def graph_sum(values: Any, system: System) -> Any:
    """Sum per-atom ``values`` (leading axis ``N``) into ``(B, ...)``."""
    if system.n_graphs == 1:
        total = do("sum", values, axis=0)
        return do("reshape", total, (1,) + tuple(values.shape[1:]))
    return segment_sum(values, system.batch, system.n_graphs)


def graph_volume(system: System) -> Any:
    """``(B,)`` cell volumes."""
    return do("abs", do("linalg.det", system.cell))


def lattice_shift(shift: Any, system: System, atom_index: Any) -> Any:
    """Cartesian lattice translation ``S @ cell`` of integer shifts.

    ``shift`` is ``(E, 3)`` (edge list, ``atom_index`` the ``(E,)`` source
    atoms) or ``(N, M, 3)`` (padded table, ``atom_index`` the ``(N,)``
    centre atoms); ``atom_index`` selects the structure, and thus the cell.
    """
    shift = do("astype", shift, dtype_of(system.positions))
    padded = len(shift.shape) == 3
    if system.n_graphs == 1:
        return do("matmul", shift, system.cell[0])
    cells = system.cell[system.batch[atom_index]]
    if padded:
        return do("matmul", shift, cells)
    return do("matmul", shift[:, None, :], cells)[:, 0, :]
