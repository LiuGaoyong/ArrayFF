"""Neighbour tables in a backend friendly, statically shaped form.

Kernels need fixed shape neighbour arrays so that JAX can trace them, while
:mod:`arrayff.neighbors` (scipy ``KDTree`` by default) returns the usual
flat ``(i, j, S)`` edge list. This module converts one into the other with
vectorised numpy operations only: no Python loop over atoms or pairs.
"""

from __future__ import annotations

import dataclasses as dc
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Any, Literal, Self, override

import numpy as np
from ase import Atoms
from numpy.typing import DTypeLike

from arrayff.neighbors._list import NeighborListBackendType, neighbor_list
from arrayff.core.backend import infer_backend
from arrayff.core.dispatch import device_of, do, to_backend, to_numpy

__all__ = [
    "NeighborPaddedTable",
    "NeighborEdgeList",
    "NeighborMaskedEdgeList",
]


@dc.dataclass(frozen=True)
class NeighborListABC(ABC):
    """Base class for neighbour tables."""

    def _first_array(self) -> Any:
        """Return the first stored array (used for backend detection)."""
        return getattr(self, next(iter(self.__dataclass_fields__)))

    def astype(self, dtype: DTypeLike = int) -> Self:
        """Return a copy whose arrays have the specified dtype.

        Only defined for numpy backed tables; convert to a backend *after*
        fixing the dtype (:meth:`to_backend` does this for you).
        """
        if infer_backend(self._first_array()) != "numpy":
            raise TypeError(
                "astype() is only defined for numpy backed tables; "
                "call it before to_backend()."
            )
        values: dict[str, np.ndarray] = {}
        for name in self.__dataclass_fields__:
            array = np.asarray(getattr(self, name))
            values[name] = array.astype(
                bool if name == "mask" else dtype, copy=False
            )
        return self.__class__(**values)

    def to_backend(
        self, backend: str, dtype: DTypeLike = int, device: Any = None
    ) -> Self:
        """Return a copy whose arrays live on `backend` (and `device`)."""
        first = self._first_array()
        current = infer_backend(first)
        if (
            current == backend
            and (device is None or str(device_of(first)) == str(device))
            and (current != "numpy" or first.dtype == np.dtype(dtype))
        ):
            return self
        if current != "numpy":
            # Detach from the current backend first (torch/jax -> numpy).
            detached = self.__class__(
                **{
                    name: to_numpy(getattr(self, name))
                    for name in self.__dataclass_fields__
                }
            )
            if backend == "numpy":
                return detached
            return detached.to_backend(backend, dtype=dtype, device=device)
        obj = self.astype(dtype=dtype)
        if backend == "numpy":
            return obj
        return self.__class__(
            **{
                name: to_backend(getattr(obj, name), backend, device=device)
                for name in self.__dataclass_fields__
            }
        )

    @classmethod
    @abstractmethod
    def empty(cls, *args, **kwargs) -> Self:
        pass

    @classmethod
    @abstractmethod
    def from_ase(
        cls,
        atoms: Atoms,
        cutoff: float,
        *,
        backend: str | Literal["numpy", "jax", "torch"] = "numpy",
        builder: NeighborListBackendType = "auto",
        device: Any = None,
    ) -> Self:
        pass


@dc.dataclass(frozen=True)
class NeighborEdgeList(NeighborListABC):
    source: Any
    target: Any
    shift_x: Any
    shift_y: Any
    shift_z: Any

    @cached_property
    def shift(self) -> Any:
        """Return the combined ``(E, 3)`` shift array.

        Stays on the table backend: ``np.column_stack`` would silently detach
        (or fail on) torch/jax tensors.
        """
        parts = [self.shift_x, self.shift_y, self.shift_z]
        if type(self.shift_x) is np.ndarray:
            out = np.column_stack(parts)
            return (
                out
                if out.dtype == np.int64
                else out.astype(np.int64, copy=False)
            )
        return do("stack", parts, axis=-1)

    def __post_init__(self) -> None:
        msg = r"The shape of {} must be {}, but got {}."
        for v, shape, name in [
            (self.source, (len(self),), "source"),
            (self.target, (len(self),), "target"),
            (self.shift_x, (len(self),), "shift_x"),
            (self.shift_y, (len(self),), "shift_y"),
            (self.shift_z, (len(self),), "shift_z"),
        ]:
            assert v.shape == shape, msg.format(name, shape, v.shape)

    def __len__(self) -> int:
        return int(self.source.shape[0])

    @classmethod
    @override
    def empty(cls) -> Self:
        return cls(
            source=np.empty((0,), dtype=int),
            target=np.empty((0,), dtype=int),
            shift_x=np.empty((0,), dtype=int),
            shift_y=np.empty((0,), dtype=int),
            shift_z=np.empty((0,), dtype=int),
        )

    @classmethod
    @override
    def from_ase(
        cls,
        atoms: Atoms,
        cutoff: float,
        *,
        backend: str | Literal["numpy", "jax", "torch"] = "numpy",
        builder: NeighborListBackendType = "auto",
        device: Any = None,
    ) -> Self:
        """Build a flat neighbour edge list for ``atoms``.

        Parameters
        ----------
        cutoff:
            Global cutoff radius in Angstrom.
        backend:
            Backend to use for the table. Defaults to ``"numpy"``.
        builder:
            Neighbour list implementation, ``"scipy"`` (default) or any other
            backend supported by :func:`arrayff.neighbors.neighbor_list`.
        device:
            Device of the torch/JAX arrays.
        """
        if not isinstance(atoms, Atoms):
            raise TypeError(
                f"Expected an ase.Atoms instance,"  #
                f" but got {type(atoms).__name__}."
            )
        n_atoms = len(atoms)
        if n_atoms == 0 or cutoff <= 0.0:
            return cls.empty().to_backend(backend, device=device)
        i, j, shift = neighbor_list(
            "ijS",
            a=atoms,
            backend=builder,
            cutoff=float(cutoff),
            self_interaction=False,
            bothways=True,
            sorted=False,
        )
        x, y, z = shift.T
        return cls(
            source=i,
            target=j,
            shift_x=x,
            shift_y=y,
            shift_z=z,
        ).to_backend(backend, dtype=int, device=device)

    def to_padded(
        self,
        n_atoms: int,
        *,
        max_neighbors: int | None = None,
    ) -> NeighborPaddedTable:
        """Return a padded view of this edge list.

        The conversion is a pure table operation (integer indices only);
        values are copied to the current backend and device afterwards.
        """
        backend = infer_backend(self.source)
        device = device_of(self.source)
        source = np.asarray(to_numpy(self.source), dtype=np.int64)
        target = np.asarray(to_numpy(self.target), dtype=np.int64)
        shift = np.asarray(to_numpy(self.shift), dtype=np.int64)
        if len(source) == 0:
            width = 0 if max_neighbors is None else int(max_neighbors)
            if width < 0:
                raise ValueError(
                    f"max_neighbors must be non-negative, got {max_neighbors}"
                )
            table = NeighborPaddedTable(
                index=np.zeros((n_atoms, width), dtype=np.int64),
                shift=np.zeros((n_atoms, width, 3), dtype=np.int64),
                mask=np.zeros((n_atoms, width), dtype=bool),
            )
            return table.to_backend(backend, device=device)

        counts = np.bincount(source, minlength=n_atoms)
        width = int(np.max(counts, initial=0))
        if max_neighbors is not None:
            if int(max_neighbors) < width:
                raise ValueError(
                    f"max_neighbors={max_neighbors} is smaller than the "
                    f"largest neighbour count ({width})."
                )
            width = int(max_neighbors)

        n_e = len(source)
        probe = min(n_e, 32)
        if (
            n_e < 2
            or (
                source[0] <= source[-1]
                and bool(np.all(source[: probe - 1] <= source[1:probe]))
                and bool(np.all(source[:-1] <= source[1:]))
            )
        ):
            rows = source
            ordered_target = target
            ordered_shift = shift
        else:
            order = np.argsort(source, kind="stable")
            rows = source[order]
            ordered_target = target[order]
            ordered_shift = shift[order]
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
        cols = np.arange(n_e, dtype=np.int64) - offsets[rows]

        index = np.zeros((n_atoms, width), dtype=np.int64)
        table_shift = np.zeros((n_atoms, width, 3), dtype=np.int64)
        mask = np.zeros((n_atoms, width), dtype=bool)
        index[rows, cols] = ordered_target
        table_shift[rows, cols] = ordered_shift
        mask[rows, cols] = True
        table = NeighborPaddedTable(index=index, shift=table_shift, mask=mask)
        return table.to_backend(backend, device=device)


@dc.dataclass(frozen=True)
class NeighborMaskedEdgeList(NeighborEdgeList):
    """Edge list padded to a fixed length; ``mask`` marks the real edges.

    Compiled kernels are specialised on array shapes, so the evaluator pads
    the edge list of a jit call to a bucketed length: a Verlet rebuild then
    keeps the shapes and reuses the compiled kernel.  Padding edges join
    atom 0 to itself with a zero shift and are ignored through ``mask``.
    """

    mask: Any

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.mask.shape == (len(self),), (
            f"The shape of mask must be {(len(self),)}, "
            f"but got {self.mask.shape}."
        )


@dc.dataclass(frozen=True)
class NeighborPaddedTable(NeighborListABC):
    """Padded neighbour table for each atom.

    Attributes
    ----------
    index:
        ``(N, M)`` int array of neighbour indices; padding entries point at
        atom 0 and must be ignored via ``mask``.
    shift:
        ``(N, M, 3)`` int array of periodic image shifts ``S`` such that
        ``d_ij = r_j - r_i + S @ cell``.
    mask:
        ``(N, M)`` bool array, ``True`` for real neighbours.
    """

    index: Any
    shift: Any
    mask: Any

    def __post_init__(self) -> None:
        msg = r"The shape of `{}` must be {}, but got {}."
        assert self.index.ndim == 2, "The `index` must be 2D array."
        for v, shape, name in [
            (self.shift, self.index.shape + (3,), "shift"),
            (self.mask, self.index.shape, "mask"),
        ]:
            assert v.shape == shape, msg.format(name, shape, v.shape)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    @property
    def n_atoms(self) -> int:
        return self.__len__()

    @property
    def max_neighbors(self) -> int:
        return int(self.index.shape[1])

    @property
    def n_neighbors_total(self) -> int:
        return int(np.asarray(to_numpy(self.mask)).sum())

    @classmethod
    @override
    def empty(cls, n_atoms: int) -> Self:
        return cls(
            index=np.empty((n_atoms, 0), dtype=int),
            shift=np.empty((n_atoms, 0, 3), dtype=int),
            mask=np.zeros((n_atoms, 0), dtype=bool),
        )

    @classmethod
    @override
    def from_ase(
        cls,
        atoms: Atoms,
        cutoff: float,
        *,
        backend: str | Literal["numpy", "jax", "torch"] = "numpy",
        builder: NeighborListBackendType = "auto",
        max_neighbors: int | None = None,
        device: Any = None,
    ) -> Self:
        """Build a padded neighbour table for ``atoms``.

        Parameters
        ----------
        cutoff:
            Global cutoff radius in Angstrom.
        backend:
            Backend to use for the table. Defaults to ``"numpy"``.
        builder:
            Neighbour list implementation, ``"scipy"`` (default) or any other
            backend supported by :func:`arrayff.neighbors.neighbor_list`.
        max_neighbors:
            Fixed second dimension of the table. Required for JAX when the shape
            must stay constant between calls; defaults to the largest neighbour
            count found.
        """
        edges = NeighborEdgeList.from_ase(atoms, cutoff, builder=builder)
        table = edges.to_padded(len(atoms), max_neighbors=max_neighbors)
        return table.to_backend(  # type: ignore[return-value]
            backend, device=device
        )

    def to_edgelist(self) -> NeighborEdgeList:
        """Flatten the padded table into an edge list (numpy tables only)."""
        if infer_backend(self.index) != "numpy":
            raise TypeError(
                "to_edgelist() requires a numpy backed table; convert the "
                "result afterwards."
            )
        n_atoms, width = self.index.shape
        mask = np.asarray(self.mask, dtype=bool)
        rows = np.broadcast_to(np.arange(n_atoms)[:, None], (n_atoms, width))
        source = rows[mask].astype(np.int64)
        target = np.asarray(self.index)[mask].astype(np.int64)
        shift = np.asarray(self.shift)[mask].astype(np.int64)
        return NeighborEdgeList(
            source=source,
            target=target,
            shift_x=shift[:, 0],
            shift_y=shift[:, 1],
            shift_z=shift[:, 2],
        )
