"""Base classes shared by all potentials.

:class:`PotentialBase` is the user facing protocol (``ase.Atoms`` in, numpy
out) shared by table driven potentials, QEq and composites.

:class:`Potential` is the base of the table driven models.  Subclasses only
write array level kernels on a :class:`~arrayff.core.system.System` and a
:class:`~arrayff.neighbors.container.Neighbors` bundle::

    element_parameters(elements) -> params
    per_atom_energy(system, nbrs, params) -> (N,)
    analytic(system, nbrs, params, want) -> dict      # optional

Neighbour caching lives in :class:`~arrayff.neighbors.cache.NeighborCache`
and derivatives, compilation and stress in
:class:`~arrayff.engine.evaluator.Evaluator`.
"""

from __future__ import annotations

import abc
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, TypeVar

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols

from arrayff.core.backend import resolve_backend
from arrayff.core.dispatch import to_backend, to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.stress import stress_finite_difference
from arrayff.core.system import System, graph_sum
from arrayff.engine.evaluator import Capabilities, Evaluator
from arrayff.neighbors._table import NeighborEdgeList, NeighborPaddedTable
from arrayff.neighbors.cache import NeighborCache
from arrayff.neighbors.container import Neighbors, concatenate_tables

__all__ = ["Capabilities", "ParamsT", "Potential", "PotentialBase"]

#: Kernel parameter bundle (tables, splines, charge coefficients).
ParamsT = TypeVar("ParamsT")

_METHODS = ("auto", "analytic", "autodiff", "finite-difference")


def _resolve_atomic_number(value: int | str) -> int:
    """Convert an atomic number or chemical symbol to a positive integer Z."""
    if isinstance(value, bool):
        raise TypeError(f"element must be an int or symbol, got {value!r}")
    if isinstance(value, (int, np.integer)):
        z = int(value)
        if z <= 0:
            raise ValueError(f"atomic number must be positive, got {z}")
        return z
    if isinstance(value, str):
        if value not in atomic_numbers:
            raise ValueError(f"unknown chemical symbol {value!r}")
        return int(atomic_numbers[value])
    raise TypeError(f"element must be an int or symbol, got {value!r}")


def _parse_element_map(
    element_map: Mapping[int | str, int | str] | None,
) -> tuple[dict[int, int], dict[int, str]]:
    """Invert ``{potential_key: atom_element}`` into lookup dicts by atom Z."""
    if not element_map:
        return {}, {}
    z_lookup: dict[int, int] = {}
    symbol_lookup: dict[int, str] = {}
    seen: set[int] = set()
    for source, target in element_map.items():
        atom_z = _resolve_atomic_number(target)
        if atom_z in seen:
            raise ValueError(
                f"duplicate element_map target for atomic number Z={atom_z}"
            )
        seen.add(atom_z)
        if isinstance(source, bool):
            raise TypeError(
                f"element_map key must be an int or str, got {source!r}"
            )
        if isinstance(source, (int, np.integer)):
            z_lookup[atom_z] = int(source)
        elif isinstance(source, str):
            symbol_lookup[atom_z] = source
            if source in atomic_numbers:
                z_lookup[atom_z] = int(atomic_numbers[source])
        else:
            raise TypeError(
                f"element_map key must be an int or str, got {source!r}"
            )
    return z_lookup, symbol_lookup


class PotentialBase(abc.ABC):
    """Minimal protocol for anything that can be added to a potential."""

    backend: str
    dtype: Any
    supports_charges: bool = False
    capabilities: Capabilities = Capabilities()
    _auto_jit: ClassVar[bool] = True
    _backend_agnostic: ClassVar[bool] = False

    def __init__(
        self,
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        jit: bool | None = None,
        method: str = "auto",
    ) -> None:
        resolved_backend, resolved_jit = resolve_backend(
            backend,
            device=device,
            jit=jit,
            auto_jit=self._auto_jit,
        )
        if resolved_backend == "numpy" and device not in (None, "cpu"):
            raise ValueError(
                f"the numpy backend runs on the CPU only, got device={device!r}"
            )
        self.backend = resolved_backend
        self.dtype = dtype
        self.device = device
        self.jit = resolved_jit
        if method not in _METHODS:
            raise ValueError(
                f"method must be one of {_METHODS}, got {method!r}"
            )
        self.method = method

    @property
    def _compiles(self) -> bool:
        """Whether ``jit`` takes effect: only torch and JAX compile kernels.

        autoray's NumPy "compiler" cannot trace these kernels, so
        ``jit=True`` on the NumPy backend runs eagerly, without a warning.
        """
        return self.jit and self.backend in ("torch", "jax")

    def _to_backend(self, value: Any) -> Any:
        """Place ``value`` on this potential's backend, dtype and device."""
        return to_backend(
            value, self.backend, dtype=self.dtype, device=self.device
        )

    def supports(self, prop: str) -> bool:
        """Whether :meth:`evaluate` can return ``prop``."""
        if prop in ("energy", "forces", "stress"):
            return True
        if prop == "charges":
            return bool(self.supports_charges)
        if prop == "energies":
            return bool(self.capabilities.per_atom_energy)
        return False

    # -- evaluation ----------------------------------------------------------
    @abc.abstractmethod
    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        """Return the requested properties as a dictionary."""

    def _resolve_method(self, method: str | None) -> str:
        """Return ``"analytic"``, ``"autodiff"`` or ``"finite-difference"``.

        ``"auto"`` picks analytic derivatives when the model has them.
        """
        resolved = self.method if method is None else method
        if resolved not in _METHODS:
            raise ValueError(
                f"method must be one of {_METHODS}, got {resolved!r}"
            )
        if resolved == "auto":
            return (
                "analytic" if self.capabilities.analytic_forces else "autodiff"
            )
        return resolved

    def energy(self, atoms: Atoms, *, method: str | None = None) -> float:
        result = self.evaluate(atoms, properties=("energy",), method=method)
        return float(result["energy"])

    def energy_and_forces(
        self, atoms: Atoms, *, method: str | None = None
    ) -> tuple[float, np.ndarray]:
        result = self.evaluate(
            atoms, properties=("energy", "forces"), method=method
        )
        return float(result["energy"]), np.asarray(result["forces"])

    def stress(self, atoms: Atoms, *, method: str | None = None) -> np.ndarray:
        result = self.evaluate(atoms, properties=("stress",), method=method)
        return np.asarray(result["stress"])

    def energies(
        self, atoms: Atoms, *, method: str | None = None
    ) -> np.ndarray:
        """Per-atom energies (they sum to the total energy)."""
        result = self.evaluate(atoms, properties=("energies",), method=method)
        return np.asarray(result["energies"])

    def charges(self, atoms: Atoms) -> np.ndarray:
        raise ScopeError(
            f"{type(self).__name__} does not provide atomic charges"
        )

    def clear_neighbor_cache(self) -> None:
        """Drop only cached neighbour tables while keeping compiled kernels."""

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        """Drop cached neighbour tables and (unless ``keep_compiled``) JIT."""
        del keep_compiled
        self.clear_neighbor_cache()

    # -- composition ---------------------------------------------------------
    def __add__(self, other: Any) -> Any:
        if not isinstance(other, PotentialBase):
            return NotImplemented
        from arrayff.models.composite import CompositePotential

        return CompositePotential((self, other))

    def __radd__(self, other: Any) -> Any:
        if isinstance(other, (int, float)) and other == 0:
            return self
        return NotImplemented


class Potential[ParamsT](PotentialBase):
    """Energy/force evaluator bound to one array backend.

    Parameters
    ----------
    cutoff:
        Global cutoff radius in Angstrom used to build the neighbour table.
    backend:
        ``"numpy"`` (default), ``"torch"``, ``"jax"`` or ``"autograd"``.
    dtype:
        Floating point dtype of positions, cell and parameters.
    device:
        Device for torch/JAX arrays (e.g. ``"cuda"``); ``None`` keeps the
        backend default.
    max_neighbors:
        Fixed neighbour-table width; required to keep shapes static for JAX.
    builder:
        Neighbour list implementation: ``"scipy"`` (default), ``"sklearn"``,
        ``"vesin"``, ``"matscipy"``, ``"pymatgen"`` or ``"ase_kdtree"``.
    skin:
        Verlet skin in Angstrom. The table is built with ``cutoff + skin`` and
        reused until some atom moved more than ``skin / 2``. ``0`` rebuilds
        whenever the positions change.
    jit:
        Compile the array level kernels with :func:`arrayff.core.jit`.
    method:
        Default derivative method: ``"auto"`` (analytic when available),
        ``"analytic"``, ``"autodiff"`` or ``"finite-difference"`` (diagnostic,
        stress only).
    layout:
        Neighbour layout, ``"edges"`` (memory proportional to the number of
        pairs) or ``"padded"`` (static shapes for JAX); defaults to the
        model's :attr:`default_layout`.
    """

    name: str = "potential"
    default_layout: ClassVar[str] = "padded"
    #: The kernels read pairs only through ``PairView`` and drop masked
    #: ones, so compiled calls may pad the pair table to a bucketed size
    #: (fewer recompiles when the Verlet table is rebuilt).
    pads_pairs: ClassVar[bool] = False
    capabilities: Capabilities = Capabilities(
        analytic_forces=True, analytic_stress=True, per_atom_energy=True
    )

    def __init__(
        self,
        cutoff: float,
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        super().__init__(
            backend=backend,
            dtype=dtype,
            device=device,
            jit=jit,
            method=method,
        )
        self.cutoff = float(cutoff)
        self.max_neighbors = max_neighbors
        self.builder = builder
        layout = self.default_layout if layout is None else layout
        if layout not in ("edges", "padded"):
            raise ValueError("layout must be 'edges' or 'padded'")
        self.layout = layout
        self.skin = float(skin)
        self._element_map: dict[int | str, int | str] | None = (
            None if element_map is None else dict(element_map)
        )
        self._z_lookup, self._symbol_lookup = _parse_element_map(element_map)
        self._neighbors = NeighborCache(self.skin)
        self._batch_nbrs_cache: OrderedDict[
            tuple[int, ...], tuple[tuple[Any, ...], Neighbors]
        ] = OrderedDict()
        self._evaluator = Evaluator(
            self,
            backend=self.backend,
            jit=self.jit,
            to_backend=self._to_backend,
        )

    def _map_elements(self, elements: np.ndarray) -> np.ndarray:
        """Map ``Atoms`` atomic numbers to potential table atomic numbers."""
        if not self._z_lookup:
            return elements
        return np.array(
            [self._z_lookup.get(int(z), int(z)) for z in elements],
            dtype=elements.dtype,
        )

    def _map_symbols(self, elements: np.ndarray) -> list[str]:
        """Map ``Atoms`` atomic numbers to potential element symbol keys."""
        out: list[str] = []
        for raw in elements:
            z = int(raw)
            if z in self._symbol_lookup:
                out.append(self._symbol_lookup[z])
            else:
                out.append(chemical_symbols[self._z_lookup.get(z, z)])
        return out

    # -- kernels (implemented by subclasses) ----------------------------------
    @abc.abstractmethod
    def element_parameters(self, elements: np.ndarray) -> Any:
        """Return backend arrays of the parameters for ``elements``."""

    @abc.abstractmethod
    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: ParamsT
    ) -> Any:
        """Return the ``(N,)`` per-atom energies."""

    def total_energy(
        self, system: System, nbrs: Neighbors, params: ParamsT
    ) -> Any:
        """Return the ``(B,)`` energy of every structure."""
        return graph_sum(self.per_atom_energy(system, nbrs, params), system)

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: ParamsT,
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        """Analytic ``energy``/``forces``/``stress``/``energies``."""
        raise ScopeError(
            f"{type(self).__name__} does not implement analytic derivatives"
        )

    # -- neighbour tables ----------------------------------------------------
    def _cutoff_for(self, atoms: Atoms) -> float:
        """Return the neighbour table cutoff for ``atoms``."""
        return self.cutoff

    def _build_table(
        self, atoms: Atoms, cutoff: float
    ) -> NeighborPaddedTable | NeighborEdgeList:
        options = dict(
            backend=self.backend, builder=self.builder, device=self.device
        )
        if self.layout == "padded":
            return NeighborPaddedTable.from_ase(
                atoms,
                cutoff,
                max_neighbors=self.max_neighbors,
                **options,  # type: ignore
            )
        return NeighborEdgeList.from_ase(atoms, cutoff, **options)  # type: ignore

    def _table_options(self) -> tuple[Any, ...]:
        return (
            self.layout,
            self.max_neighbors,
            self.builder,
            self.backend,
            str(self.device),
        )

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        """Add many-body tables to ``nbrs`` (hook; identity by default).

        ``system`` is a numpy :class:`System` of the same structure(s);
        ``nbrs.pairs`` lives on the potential's backend.
        """
        return nbrs

    def _table(self, atoms: Atoms) -> Neighbors:
        """Return the neighbour tables, cached according to ``skin``."""
        needs_extend = (
            type(self)._extend_neighbors is not Potential._extend_neighbors
        )

        def build(cutoff: float) -> Neighbors:
            nbrs = Neighbors(pairs=self._build_table(atoms, cutoff))
            if not needs_extend:
                return nbrs
            return self._extend_neighbors(System.from_atoms(atoms), nbrs)

        return self._neighbors.get(
            atoms, self._cutoff_for(atoms), build, self._table_options()
        )

    def _pair_table(self, atoms: Atoms) -> Any:
        """Plain pair table at ``cutoff + skin`` for batching.

        Memoised per structure when the cache is in memo mode (training);
        otherwise built afresh, as a batch has no single Verlet reference.
        """
        cutoff = self._cutoff_for(atoms)
        if not self._neighbors.memoizing:
            return self._build_table(atoms, cutoff + self.skin)
        return self._neighbors.get(
            atoms,
            cutoff,
            lambda radius: self._build_table(atoms, radius),
            self._table_options() + ("pairs",),
        )

    def clear_neighbor_cache(self) -> None:
        """Drop cached neighbour tables while preserving compiled kernels."""
        self._neighbors.clear()
        self._batch_nbrs_cache.clear()

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        """Drop the cached neighbour table and optionally compiled kernels."""
        self.clear_neighbor_cache()
        if not keep_compiled:
            self._evaluator.clear()

    # -- pipeline -----------------------------------------------------------
    def _context(self, atoms: Atoms) -> tuple[System, Neighbors, Any]:
        system = System.from_atoms(
            atoms, self.backend, dtype=self.dtype, device=self.device
        )
        return (
            system,
            self._table(atoms),
            self.element_parameters(system.elements),
        )

    def _batch_context(
        self, atoms_list: Sequence[Atoms]
    ) -> tuple[System, Neighbors, Any]:
        system = System.collate(
            atoms_list, self.backend, dtype=self.dtype, device=self.device
        )
        n_atoms = [len(atoms) for atoms in atoms_list]
        offsets = [0]
        for count in n_atoms[:-1]:
            offsets.append(offsets[-1] + count)
        tables = tuple(self._pair_table(atoms) for atoms in atoms_list)
        needs_extend = (
            type(self)._extend_neighbors is not Potential._extend_neighbors
        )
        if self._neighbors.memoizing and needs_extend:
            key = tuple(id(t) for t in tables)
            cached = self._batch_nbrs_cache.get(key)
            if cached is not None and cached[0] == tables:
                self._batch_nbrs_cache.move_to_end(key)
                return (
                    system,
                    cached[1],
                    self.element_parameters(system.elements),
                )
            pairs = concatenate_tables(tables, offsets, n_atoms=n_atoms)
            nbrs = self._extend_neighbors(
                System.collate(atoms_list), Neighbors(pairs=pairs)
            )
            self._batch_nbrs_cache[key] = (tables, nbrs)
            if len(self._batch_nbrs_cache) > 64:
                self._batch_nbrs_cache.popitem(last=False)
            return system, nbrs, self.element_parameters(system.elements)
        pairs = concatenate_tables(tables, offsets, n_atoms=n_atoms)
        nbrs = Neighbors(pairs=pairs)
        if needs_extend:
            nbrs = self._extend_neighbors(System.collate(atoms_list), nbrs)
        return system, nbrs, self.element_parameters(system.elements)

    @staticmethod
    def _check_properties(
        atoms_list: Sequence[Atoms], props: tuple[str, ...]
    ) -> None:
        if "stress" in props and any(a.cell.rank != 3 for a in atoms_list):
            raise ValueError("stress requires a fully periodic cell")

    def compute(
        self,
        system: System,
        nbrs: Neighbors,
        params: Any,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        """Array level evaluation: backend arrays, graph attached."""
        resolved = self.method if method is None else method
        if resolved == "finite-difference":
            raise ScopeError("finite differences need ase.Atoms input")
        return self._evaluator.compute(
            system, nbrs, params, tuple(properties), resolved
        )

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        props = tuple(properties)
        self._check_properties([atoms], props)
        resolved = self.method if method is None else method
        if resolved not in _METHODS:
            raise ValueError(
                f"method must be one of {_METHODS}, got {resolved!r}"
            )
        if resolved == "finite-difference":
            return self._evaluate_finite_difference(atoms, props)
        plan = self._evaluator.split(props, resolved)
        system, nbrs, params = self._context(atoms)
        result = self._evaluator.compute(
            system, nbrs, params, props, resolved, _split=plan
        )
        return _to_numpy_result(result, single=True)

    def evaluate_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate several structures in one batched kernel call.

        Returns ``energy (B,)``, ``forces (N_total, 3)``, ``stress
        (B, 3, 3)`` and ``energies (N_total,)`` as requested.
        """
        props = tuple(properties)
        self._check_properties(atoms_list, props)
        resolved = self.method if method is None else method
        if resolved == "finite-difference":
            raise ScopeError("finite differences are not batched")
        self._evaluator.split(props, resolved)
        system, nbrs, params = self._batch_context(atoms_list)
        result = self._evaluator.compute(system, nbrs, params, props, resolved)
        return _to_numpy_result(result, single=False)

    def _evaluate_finite_difference(
        self, atoms: Atoms, properties: tuple[str, ...]
    ) -> dict[str, Any]:
        """Diagnostic finite-difference stress, analytic other properties."""
        out: dict[str, Any] = {}
        other = tuple(p for p in properties if p != "stress")
        if other:
            out.update(self.evaluate(atoms, properties=other, method="auto"))
        if "stress" in properties:
            out["stress"] = self._stress_finite_difference(atoms)
        return out

    def _stress_finite_difference(
        self, atoms: Atoms, step: float = 1e-5
    ) -> np.ndarray:
        def energy(moved: Atoms) -> float:
            self._neighbors.clear()
            return self.energy(moved, method="auto")

        try:
            return stress_finite_difference(energy, atoms, step)
        finally:
            self._neighbors.clear()


def _to_numpy_result(result: dict[str, Any], *, single: bool) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for name, value in result.items():
        array = np.asarray(to_numpy(value))
        if not array.flags.writeable:
            array = array.copy()
        if single and name == "energy":
            converted[name] = float(array.reshape(-1)[0])
        elif single and name == "stress":
            converted[name] = array.reshape(3, 3)
        else:
            converted[name] = array
    return converted
