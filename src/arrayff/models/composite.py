"""Additive composite potentials.

``LJ(...) + QEq(...)`` returns a :class:`CompositePotential` whose energy,
forces and stress are the sum of its components.  Each component keeps its
own neighbour table, backend and evaluation method; a composite is never
compiled as a whole (set ``jit=True`` on the components instead).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

import dataclasses as dc

from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.models.base import Capabilities, PotentialBase
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.cache import NeighborCache
from arrayff.neighbors.container import Neighbors

__all__ = ["CompositePotential"]


class CompositePotential(PotentialBase):
    """Sum of two or more potentials / charge models."""

    def __init__(
        self,
        components: tuple[PotentialBase, ...] | list[PotentialBase],
    ) -> None:
        flattened: list[PotentialBase] = []
        for component in components:
            if isinstance(component, CompositePotential):
                flattened.extend(component.components)
            else:
                flattened.append(component)
        if not flattened:
            raise ValueError(
                "CompositePotential requires at least one component"
            )
        for component in flattened:
            if not isinstance(component, PotentialBase):
                raise TypeError(
                    "CompositePotential components must be PotentialBase "
                    f"instances, got {type(component).__name__}"
                )
        native_backends = {
            component.backend
            for component in flattened
            if not getattr(component, "_backend_agnostic", False)
        }
        backends = native_backends or {
            component.backend for component in flattened
        }
        if len(backends) != 1:
            raise TypeError(
                "All composite components must use the same backend, got "
                f"{sorted(backends)}"
            )
        dtypes = {
            component.dtype
            for component in flattened
            if component.dtype is not None
        }
        if len(dtypes) > 1:
            raise TypeError(
                "All composite components must use the same dtype, got "
                f"{dtypes}"
            )
        devices = {
            str(component.device)
            for component in flattened
            if getattr(component, "device", None) is not None
        }
        if len(devices) > 1:
            raise TypeError(
                "All composite components must use the same device, got "
                f"{sorted(devices)}"
            )
        charge_components = [
            component
            for component in flattened
            if getattr(component, "supports_charges", False)
        ]
        if len(charge_components) > 1:
            raise ValueError(
                "A composite may contain at most one charge model "
                f"({[type(c).__name__ for c in charge_components]})"
            )
        super().__init__(
            backend=next(iter(backends)),
            dtype=next(iter(dtypes), None),
            device=next(
                (c.device for c in flattened if c.device is not None), None
            ),
            jit=False,
            method="auto",
        )
        self.components = tuple(flattened)
        self.supports_charges = bool(charge_components)
        self._charge_component = (
            charge_components[0] if charge_components else None
        )
        self.capabilities = Capabilities(
            analytic_forces=all(
                c.capabilities.analytic_forces for c in self.components
            ),
            analytic_stress=all(
                c.capabilities.analytic_stress for c in self.components
            ),
            per_atom_energy=all(
                c.capabilities.per_atom_energy for c in self.components
            ),
            produces_charges=self.supports_charges,
            consumes_charges=any(
                c.capabilities.consumes_charges for c in self.components
            ),
            static_shapes=all(
                c.capabilities.static_shapes for c in self.components
            ),
            batched=all(c.capabilities.batched for c in self.components),
        )
        self.name = "+".join(
            getattr(component, "name", type(component).__name__)
            for component in self.components
        )
        self._shared: NeighborCache | None = None
        self._views: dict[int, Neighbors] = {}
        self._views_reach: dict[int, float] = {}
        self._views_version = -1

    def __len__(self) -> int:
        return len(self.components)

    def __iter__(self):
        return iter(self.components)

    def __repr__(self) -> str:
        return f"CompositePotential({self.name})"

    def supports(self, prop: str) -> bool:
        if prop == "charges":
            return self.supports_charges
        return all(component.supports(prop) for component in self.components)

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        props = tuple(properties)
        unsupported = [p for p in props if not self.supports(p)]
        if unsupported:
            raise ScopeError(
                f"Unsupported properties for composite: {sorted(unsupported)}"
            )
        component_props = tuple(
            dict.fromkeys(p for p in props if p != "charges")
        )
        results: list[dict[str, Any]] = []
        shared = [c for c in self.components if _shares_neighbor_table(c)]
        use_shared = len(shared) >= 2 and bool(component_props)
        table = self._shared_table(atoms, shared) if use_shared else None
        for component in self.components:
            wanted = component_props
            if "charges" in props and component is self._charge_component:
                wanted = component_props + ("charges",)
            if not wanted:
                results.append({})
                continue
            if table is not None and component in shared:
                view = self._component_view(component, atoms, table)
                results.append(
                    _evaluate_with_table(
                        component, atoms, view, wanted, method
                    )
                )
            else:
                results.append(
                    component.evaluate(
                        atoms, properties=wanted, method=method
                    )
                )
        out: dict[str, Any] = {}
        if "energy" in props:
            out["energy"] = float(sum(result["energy"] for result in results))
        if "forces" in props:
            out["forces"] = np.sum(
                [result["forces"] for result in results], axis=0
            )
        for name in ("stress", "energies"):
            if name in props:
                out[name] = np.sum([result[name] for result in results], axis=0)
        if "charges" in props:
            if self._charge_component is None:
                raise ScopeError("This composite has no charge model")
            index = self.components.index(self._charge_component)
            out["charges"] = results[index]["charges"]
        return out

    def evaluate_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate several structures by summing batched component outputs."""
        structures = list(atoms_list)
        if not structures:
            raise ValueError("evaluate_batch requires at least one structure")
        props = tuple(properties)
        unsupported = [p for p in props if not self.supports(p)]
        if unsupported:
            raise ScopeError(
                f"Unsupported properties for composite: {sorted(unsupported)}"
            )
        component_props = tuple(
            dict.fromkeys(p for p in props if p != "charges")
        )
        results: list[dict[str, Any]] = []
        for component in self.components:
            wanted = component_props
            if "charges" in props and component is self._charge_component:
                wanted = component_props + ("charges",)
            if not wanted:
                results.append({})
                continue
            eval_batch = getattr(component, "evaluate_batch", None)
            if callable(eval_batch) and component.capabilities.batched:
                results.append(
                    eval_batch(structures, properties=wanted, method=method)
                )
            else:
                per_frame = [
                    component.evaluate(a, properties=wanted, method=method)
                    for a in structures
                ]
                merged: dict[str, Any] = {}
                if "energy" in wanted:
                    merged["energy"] = np.array(
                        [float(r["energy"]) for r in per_frame], dtype=float
                    )
                if "forces" in wanted:
                    merged["forces"] = np.concatenate(
                        [
                            np.asarray(r["forces"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                if "stress" in wanted:
                    merged["stress"] = np.stack(
                        [
                            np.asarray(r["stress"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                if "energies" in wanted:
                    merged["energies"] = np.concatenate(
                        [
                            np.asarray(r["energies"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                if "charges" in wanted:
                    merged["charges"] = np.concatenate(
                        [
                            np.asarray(r["charges"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                results.append(merged)

        out: dict[str, np.ndarray] = {}
        for name in ("energy", "forces", "stress", "energies"):
            if name in props:
                out[name] = np.sum(
                    [np.asarray(r[name], dtype=float) for r in results],
                    axis=0,
                )
        if "charges" in props:
            if self._charge_component is None:
                raise ScopeError("This composite has no charge model")
            index = self.components.index(self._charge_component)
            out["charges"] = np.asarray(results[index]["charges"], dtype=float)
        return out

    def charges(self, atoms: Atoms) -> np.ndarray:
        if self._charge_component is None:
            raise ScopeError("This composite has no charge model")
        return self._charge_component.charges(atoms)

    def _shared_table(self, atoms: Atoms, components: list) -> Neighbors:
        """One numpy pair list at the largest cutoff plus the smallest skin.

        The table is reused while atoms move less than half the smallest
        skin: every component view (and the many-body tables a component
        builds from it with its own skin as margin) stays valid only that
        long.  A rebuild also drops the per-component views derived from it.
        """
        cutoff = max(
            float(component._cutoff_for(atoms)) for component in components
        )
        skin = min(float(component.skin) for component in components)
        builder = components[0].builder
        if self._shared is None or self._shared.skin != skin:
            self._shared = NeighborCache(skin)

        def build(radius: float) -> Neighbors:
            pairs = NeighborEdgeList.from_ase(
                atoms, radius, backend="numpy", builder=builder
            )
            return Neighbors(pairs=pairs)

        table = self._shared.get(atoms, cutoff, build, (builder,))
        self._shared_reach = float(cutoff) + float(skin)
        if self._views_version != self._shared.version:
            # Rebuilt, or image shifts were fixed in place after a wrap.
            self._views.clear()
            self._views_reach.clear()
            self._views_version = self._shared.version
        return table

    def _component_view(
        self, component: Any, atoms: Atoms, table: Neighbors
    ) -> Neighbors:
        """The component's filtered table on its backend, cached.

        The filter keeps every pair within ``cutoff + skin`` of the
        component, the same Verlet margin its own cache would use, so a
        view stays valid for as long as the shared table is reused.
        """
        reach = float(component._cutoff_for(atoms)) + float(component.skin)
        key = id(component)
        cached = self._views.get(key)
        if cached is not None and self._views_reach.get(key) == reach:
            return cached
        sys_np = System.from_atoms(atoms)
        shared_reach = getattr(self, "_shared_reach", -1.0)
        if reach >= shared_reach - 1e-12:
            view = table
        else:
            view = table.within(reach, sys_np)
        pairs = view.pairs
        if (
            getattr(component, "layout", "edges") == "padded"
            and isinstance(pairs, NeighborEdgeList)
        ):
            pairs = pairs.to_padded(
                len(atoms), max_neighbors=component.max_neighbors
            )
        pairs = pairs.to_backend(
            component.backend, device=getattr(component, "device", None)
        )
        view = dc.replace(view, pairs=pairs)
        view = component._extend_neighbors(sys_np, view)
        self._views[key] = view
        self._views_reach[key] = reach
        return view

    def clear_neighbor_cache(self) -> None:
        if self._shared is not None:
            self._shared.clear()
        self._views.clear()
        self._views_reach.clear()
        for component in self.components:
            component.clear_neighbor_cache()

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        if self._shared is not None:
            self._shared.clear()
        self._views.clear()
        self._views_reach.clear()
        for component in self.components:
            try:
                component.clear_cache(keep_compiled=keep_compiled)
            except TypeError:
                component.clear_cache()


def _shares_neighbor_table(component: PotentialBase) -> bool:
    """Short-ranged models can share one Verlet list.

    Charge models and ReaxFF keep the neighbour table they build themselves.
    """
    if getattr(component, "supports_charges", False):
        return False
    name = str(getattr(component, "name", ""))
    if name in {"reaxff", "qeq", "eem", "pqeq", "electrostatics", "kc", "ilp"}:
        return False
    return hasattr(component, "cutoff") and hasattr(component, "skin")


def _evaluate_with_table(component, atoms, view, properties, method):
    """Run ``component`` on its (already filtered) view of the shared table."""
    props = tuple(properties)
    component._check_properties([atoms], props)
    resolved = component.method if method is None else method
    if resolved == "finite-difference":
        return component.evaluate(atoms, properties=props, method=resolved)
    system = System.from_atoms(
        atoms,
        component.backend,
        dtype=component.dtype,
        device=getattr(component, "device", None),
    )
    params = component.element_parameters(system.elements)
    result = component._evaluator.compute(system, view, params, props, resolved)
    from arrayff.models.base import _to_numpy_result

    return _to_numpy_result(result, single=True)
