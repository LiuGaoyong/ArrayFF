"""Derivatives, compilation and stress for array level models.

An :class:`Evaluator` drives any object implementing the kernel protocol::

    capabilities: Capabilities
    total_energy(system, nbrs, params) -> (B,)
    per_atom_energy(system, nbrs, params) -> (N,)          # optional
    analytic(system, nbrs, params, want) -> dict            # optional

and returns backend arrays (``energy (B,)``, ``forces (N, 3)``, ``stress
(B, 3, 3)``, ``energies (N,)``) so results stay differentiable with respect
to the parameters.  Converting to numpy is left to the caller.
"""

from __future__ import annotations

import dataclasses as dc
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from arrayff.core import ad
from arrayff.core.backend import is_available
from arrayff.core.dispatch import device_of, do, dtype_of, to_backend
from arrayff.core.exceptions import MissingBackendError, ScopeError
from arrayff.core.jit import FAILED, KernelCache, autojit
from arrayff.core.stress import strain_basis
from arrayff.core.system import System, graph_volume
from arrayff.core.tree import flatten, signature
from arrayff.neighbors._table import (
    NeighborEdgeList,
    NeighborMaskedEdgeList,
    NeighborPaddedTable,
)

__all__ = ["Capabilities", "Evaluator", "PROPERTIES", "edge_capacity"]

#: Properties an :class:`Evaluator` can compute.
PROPERTIES = ("energy", "forces", "stress", "energies", "charges")

#: Derivative methods; ``"auto"`` prefers analytic derivatives when present.
METHODS = ("auto", "analytic", "autodiff")


@dc.dataclass(frozen=True)
class Capabilities:
    """What a model provides beyond its (differentiable) total energy."""

    analytic_forces: bool = False
    analytic_stress: bool = False
    per_atom_energy: bool = False
    produces_charges: bool = False
    consumes_charges: bool = False
    static_shapes: bool = True
    #: Whether several structures can be evaluated in one kernel call.
    batched: bool = True
    #: Whether second derivatives of ``total_energy`` match the relaxed PES.
    exact_second_derivatives: bool = True

    def analytic_properties(self) -> set[str]:
        props = {"energy"}
        if self.analytic_forces:
            props.add("forces")
        if self.analytic_stress:
            props.add("stress")
        if self.per_atom_energy:
            props.add("energies")
        return props


#: Smallest padded edge-list length / padded-table width of a jit call.
_MIN_EDGES = 64
_MIN_WIDTH = 8


def edge_capacity(
    count: int, previous: int = 0, minimum: int = _MIN_EDGES
) -> int:
    """Bucketed edge-list length (or padded-table width) for ``count``.

    Lengths are multiples of 1/8 of the power of two below ``count`` (at
    most 25% padding, at least ``minimum``).  ``previous`` is kept while
    it still holds ``count`` and wastes at most 25% over the bucket, so a
    count that jitters around a bucket edge does not recompile.
    """
    count = int(count)
    if count <= minimum:
        bucket = minimum
    else:
        step = max(1, (1 << (count.bit_length() - 1)) // 8)
        bucket = -(-count // step) * step
    if count <= previous <= bucket + bucket // 4:
        return previous
    return bucket


def _pads_edges(model: Any) -> bool:
    """Whether the model's kernels ignore masked pairs (``pads_pairs``).

    Models with many-body tables indexed into the pair list (MEAM, ReaxFF)
    and charge models leave it ``False``.
    """
    return bool(getattr(model, "pads_pairs", False))


def _torch_grad(
    total: Any, inputs: tuple[Any, ...], *, create_graph: bool
) -> tuple[Any, ...]:
    """Differentiate ``total`` wrt ``inputs``, returning zeros when unused."""
    import torch

    if not getattr(total, "requires_grad", False):
        return tuple(torch.zeros_like(inp) for inp in inputs)
    grads = torch.autograd.grad(
        total,
        inputs,
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    return tuple(
        torch.zeros_like(inp) if g is None else g
        for inp, g in zip(inputs, grads, strict=True)
    )


class Evaluator:
    """Evaluate a model with analytic or automatic derivatives.

    Parameters
    ----------
    model:
        Object implementing the kernel protocol (see module docstring).
    backend:
        Array backend of the inputs.
    jit:
        Compile the kernels (torch / JAX only; NumPy runs eagerly).
    to_backend:
        Converts Python scalars handed to compiled kernels.
    """

    def __init__(
        self,
        model: Any,
        *,
        backend: str,
        jit: bool = False,
        to_backend: Callable[[Any], Any] | None = None,
    ) -> None:
        self.model = model
        self.backend = backend
        self.jit = bool(jit)
        self._to_backend = to_backend or (lambda v: v)
        self._cache = KernelCache()
        self._pad_edges: bool | None = None
        #: ``(table, padded table)`` of the last compiled call.
        self._padded: tuple[Any, Any] | None = None
        self._edge_capacity = 0
        self._strain_basis_cache: dict[tuple[Any, str], Any] = {}
        self._weighted_basis_cache: dict[tuple[Any, str], Any] = {}

    @property
    def compiles(self) -> bool:
        """Whether ``jit`` takes effect: only torch and JAX compile kernels."""
        return self.jit and self.backend in ("torch", "jax")

    def clear(self) -> None:
        self._cache.clear()
        self._padded = None
        self._edge_capacity = 0

    # -- static shapes for compiled calls -----------------------------------
    def _jit_nbrs(self, nbrs: Any, n_atoms: int | None = None) -> Any:
        """``nbrs`` with its edge list padded to a bucketed length.

        Only pair-type models (see :func:`_pads_edges`) with no many-body
        tables are padded; anything else is returned unchanged.  The
        caller's ``nbrs`` is never modified.
        """
        if n_atoms == 0:
            return nbrs
        if self._pad_edges is None:
            self._pad_edges = _pads_edges(self.model)
        if not self._pad_edges or not dc.is_dataclass(nbrs):
            return nbrs
        pairs = getattr(nbrs, "pairs", None)
        if type(pairs) not in (NeighborEdgeList, NeighborPaddedTable):
            return nbrs
        if pairs is None or any(
            getattr(nbrs, name, None) is not None
            for name in ("triplets", "quadruplets", "reciprocal", "extras")
        ):
            return nbrs
        # numpy tables may have their shifts fixed in place after a wrap
        # (NeighborCache), so only device tables are memoised by identity.
        reuse = not isinstance(pairs._first_array(), np.ndarray)
        if reuse and self._padded is not None and self._padded[0] is pairs:
            return dc.replace(nbrs, pairs=self._padded[1])  # type: ignore
        padded = self._pad_table(pairs)
        self._padded = (pairs, padded) if reuse else None
        return dc.replace(nbrs, pairs=padded)  # type: ignore

    def _pad_table(self, pairs: Any) -> Any:
        if isinstance(pairs, NeighborPaddedTable):
            return self._pad_width(pairs)
        count = len(pairs)
        capacity = edge_capacity(count, self._edge_capacity)
        self._edge_capacity = capacity
        extra = capacity - count
        host = pairs.to_backend("numpy")
        fields: dict[str, np.ndarray] = {}
        for name in ("source", "target", "shift_x", "shift_y", "shift_z"):
            array = np.asarray(getattr(host, name))
            fields[name] = np.concatenate(
                [array, np.zeros(extra, dtype=array.dtype)]
            )
        mask = np.concatenate([np.ones(count, bool), np.zeros(extra, bool)])
        table = NeighborMaskedEdgeList(mask=mask, **fields)
        return table.to_backend(self.backend, device=device_of(pairs.source))

    def _pad_width(self, pairs: NeighborPaddedTable) -> NeighborPaddedTable:
        """Widen a padded table to a bucketed width (masked columns)."""
        if getattr(self.model, "max_neighbors", None) is not None:
            return pairs  # the user fixed the width already
        width = pairs.max_neighbors
        capacity = edge_capacity(width, self._edge_capacity, _MIN_WIDTH)
        self._edge_capacity = capacity
        extra = capacity - width
        if extra == 0:
            return pairs
        host = pairs.to_backend("numpy")
        pad2 = np.array([[0, 0], [0, extra]], dtype=np.intp)
        pad3 = np.array([[0, 0], [0, extra], [0, 0]], dtype=np.intp)
        table = NeighborPaddedTable(
            index=np.pad(np.asarray(host.index), pad2),
            shift=np.pad(np.asarray(host.shift), pad3),
            mask=np.pad(np.asarray(host.mask, dtype=bool), pad2),
        )
        return table.to_backend(self.backend, device=device_of(pairs.index))

    # -- planning -------------------------------------------------------------
    def split(
        self, properties: tuple[str, ...], method: str
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return ``(analytic, autodiff)`` property tuples for ``method``.

        Charges are not a derivative: a charge model always returns them
        from its analytic kernel, whatever the method.
        """
        unknown = set(properties) - set(PROPERTIES)
        if unknown:
            raise ScopeError(f"Unsupported properties: {sorted(unknown)}")
        caps: Capabilities = self.model.capabilities
        if "energies" in properties and not caps.per_atom_energy:
            raise ScopeError(
                f"{type(self.model).__name__} does not provide per-atom "
                "energies"
            )
        charges: tuple[str, ...] = ()
        if "charges" in properties:
            if not caps.produces_charges:
                raise ScopeError(
                    f"{type(self.model).__name__} does not provide charges"
                )
            charges = ("charges",)
        properties = tuple(p for p in properties if p != "charges")
        analytic, autodiff = self._split_derivatives(properties, method, caps)
        return analytic + charges, autodiff

    def _split_derivatives(
        self, properties: tuple[str, ...], method: str, caps: Capabilities
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        available = caps.analytic_properties()
        if method == "analytic":
            missing = [p for p in properties if p not in available]
            if missing:
                raise ScopeError(
                    f"{type(self.model).__name__} has no analytic "
                    f"{', '.join(missing)}; use method='autodiff' or 'auto'"
                )
            return tuple(properties), ()
        if method == "autodiff":
            return (), tuple(properties)
        if method == "auto":
            analytic = tuple(p for p in properties if p in available)
            rest = tuple(p for p in properties if p not in available)
            # Energy comes for free with the derivative path.
            if rest and analytic == ("energy",):
                return (), tuple(properties)
            return analytic, rest
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    def _require_autodiff(self) -> None:
        if self.backend == "numpy" and not is_available("autograd"):
            raise MissingBackendError(
                f"{type(self.model).__name__} needs automatic differentiation "
                "here; install it with `pip install arrayff[autograd]` or use "
                "backend='torch' / backend='jax'"
            )

    # -- public entry point ---------------------------------------------------
    def compute(
        self,
        system: System,
        nbrs: Any,
        params: Any,
        properties: tuple[str, ...] = ("energy",),
        method: str = "auto",
        *,
        _split: tuple[tuple[str, ...], tuple[str, ...]] | None = None,
    ) -> dict[str, Any]:
        analytic, autodiff = (
            self.split(tuple(properties), method) if _split is None else _split
        )
        out: dict[str, Any] = {}
        if analytic:
            out.update(self._analytic(system, nbrs, params, analytic))
        if autodiff:
            self._require_autodiff()
            out.update(self._autodiff(system, nbrs, params, autodiff))
        return out

    # -- analytic -------------------------------------------------------------
    def _jit_arg(self, value: Any) -> Any:
        if isinstance(value, np.ndarray) or hasattr(value, "shape"):
            return value
        return self._to_backend(np.asarray(value))

    def _analytic(
        self, system: System, nbrs: Any, params: Any, want: tuple[str, ...]
    ) -> dict[str, Any]:
        if self.compiles:
            result = self._jit_analytic(system, nbrs, params, want)
            if result is not None:
                return result
        return self.model.analytic(system, nbrs, params, want)

    def _jit_analytic(
        self, system: System, nbrs: Any, params: Any, want: tuple[str, ...]
    ) -> dict[str, Any] | None:
        leaves, treedef = flatten(
            (system, self._jit_nbrs(nbrs, system.n_atoms), params)
        )
        leaves = [self._jit_arg(leaf) for leaf in leaves]
        key = ("analytic", want, treedef.key, signature(leaves))
        compiled = self._cache.get(key)
        if compiled is FAILED:
            return None
        if compiled is None:
            model = self.model

            def kernel(*args: Any) -> tuple[Any, ...]:
                system_, nbrs_, params_ = treedef.unflatten(args)
                result = model.analytic(system_, nbrs_, params_, want)
                return tuple(result[name] for name in want)

            compiled = autojit(kernel, backend=self.backend)
            self._cache[key] = compiled
        try:
            values = compiled(*leaves)
        except Exception as exc:  # pragma: no cover - backend dependent
            self._warn(exc)
            self._cache[key] = FAILED
            return None
        return dict(zip(want, values, strict=True))

    def _warn(self, exc: Exception) -> None:
        warnings.warn(
            f"jit compilation/execution failed for "
            f"{type(self.model).__name__} on backend {self.backend!r}; "
            f"falling back to eager: {exc}",
            RuntimeWarning,
            stacklevel=4,
        )

    # -- automatic differentiation -----------------------------------------
    def _total(self, system: System, nbrs: Any, params: Any) -> Any:
        return do("sum", self.model.total_energy(system, nbrs, params))

    def _autodiff(
        self, system: System, nbrs: Any, params: Any, want: tuple[str, ...]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        both = "forces" in want and "stress" in want
        jitted = None
        if both and self.compiles:
            jitted = self._jit_energy_forces_stress(system, nbrs, params)
        if jitted is not None:
            out.update(jitted)
        elif both:
            out.update(self._energy_forces_stress(system, nbrs, params))
        else:
            if "energy" in want or "forces" in want:
                out.update(self._energy_forces(system, nbrs, params, want))
            if "stress" in want:
                out["stress"] = self.stress(system, nbrs, params)
        if "energies" in want:
            out["energies"] = self.model.per_atom_energy(system, nbrs, params)
        return {k: v for k, v in out.items() if k in want}

    def _energy_forces(
        self, system: System, nbrs: Any, params: Any, want: tuple[str, ...]
    ) -> dict[str, Any]:
        if self.compiles:
            jitted = self._jit_energy_forces(system, nbrs, params, want)
            if jitted is not None:
                return jitted
        if "forces" not in want:
            return {"energy": self.model.total_energy(system, nbrs, params)}
        if self.backend == "torch":
            import torch

            leaves, _ = flatten((system, nbrs, params))
            params_need_grad = any(
                getattr(leaf, "requires_grad", False)
                for leaf in leaves
                if leaf is not system.positions
            )
            with torch.enable_grad():
                positions = (
                    system.positions.detach().clone().requires_grad_(True)
                )
                per_graph = self.model.total_energy(
                    system.replace(positions=positions), nbrs, params
                )
                (gradient,) = _torch_grad(
                    per_graph.sum(),
                    (positions,),
                    create_graph=params_need_grad,
                )
            if not params_need_grad:
                per_graph = per_graph.detach()
            return {"energy": per_graph, "forces": -gradient}
        if self.backend == "jax" and system.n_graphs > 1:
            import jax

            def val_aux(positions: Any) -> tuple[Any, Any]:
                per_graph = self.model.total_energy(
                    system.replace(positions=positions), nbrs, params
                )
                return do("sum", per_graph), per_graph

            (_, per_graph), gradient = jax.value_and_grad(
                val_aux, has_aux=True
            )(system.positions)
            return {"energy": per_graph, "forces": -gradient}

        def value(positions: Any) -> Any:
            return self._total(
                system.replace(positions=positions), nbrs, params
            )

        total, gradient = ad.value_and_grad(value)(system.positions)
        return {
            "energy": self._per_graph(total, system, nbrs, params),
            "forces": -gradient,
        }

    def _per_graph(
        self, total: Any, system: System, nbrs: Any, params: Any
    ) -> Any:
        if system.n_graphs == 1:
            return do("reshape", total, (1,))
        return self.model.total_energy(system, nbrs, params)

    def _jit_energy_forces(
        self, system: System, nbrs: Any, params: Any, want: tuple[str, ...]
    ) -> dict[str, Any] | None:
        leaves, treedef = flatten(
            (system, self._jit_nbrs(nbrs, system.n_atoms), params)
        )
        if leaves[0] is not system.positions:  # pragma: no cover - invariant
            return None
        leaves = [self._jit_arg(leaf) for leaf in leaves]
        key = ("autodiff", self.backend, want, treedef.key, signature(leaves))
        compiled = self._cache.get(key)
        if compiled is FAILED:
            return None
        model = self.model

        def per_graph_kernel(*args: Any) -> Any:
            return model.total_energy(*treedef.unflatten(args))

        need_forces = "forces" in want
        if compiled is None:
            if self.backend == "jax":
                if need_forces:
                    import jax

                    def kernel(*args: Any) -> tuple[Any, Any]:
                        def val_aux(p: Any) -> tuple[Any, Any]:
                            e_graph = per_graph_kernel(p, *args[1:])
                            return do("sum", e_graph), e_graph

                        (_, e_graph), gradient = jax.value_and_grad(
                            val_aux, has_aux=True
                        )(args[0])
                        return e_graph, -gradient

                    compiled = autojit(kernel, backend="jax")
                else:
                    compiled = autojit(per_graph_kernel, backend="jax")
            else:
                compiled = autojit(per_graph_kernel, backend="torch")
            self._cache[key] = compiled
        try:
            if self.backend == "jax":
                if need_forces:
                    per_graph, forces = compiled(*leaves)
                else:
                    per_graph, forces = compiled(*leaves), None
            else:
                import torch

                params_need_grad = any(
                    getattr(leaf, "requires_grad", False) for leaf in leaves[1:]
                )
                if need_forces:
                    with torch.enable_grad():
                        positions = (
                            leaves[0].detach().clone().requires_grad_(True)
                        )
                        per_graph = compiled(positions, *leaves[1:])
                        (gradient,) = _torch_grad(
                            per_graph.sum(),
                            (positions,),
                            create_graph=params_need_grad,
                        )
                    forces = -gradient
                else:
                    per_graph = compiled(*leaves)
                    forces = None
                if not params_need_grad:
                    per_graph = per_graph.detach()
        except Exception as exc:  # pragma: no cover - backend dependent
            self._warn(exc)
            self._cache[key] = FAILED
            return None
        out = {"energy": per_graph}
        if forces is not None:
            out["forces"] = forces
        return out

    def _jit_energy_forces_stress(
        self, system: System, nbrs: Any, params: Any
    ) -> dict[str, Any] | None:
        """Compiled energy, forces and stress from one reverse pass.

        The strain ``(B, 6)`` is a second leaf next to the positions; at
        zero strain its gradient is ``V sigma``.  ``None`` falls back to
        the separate force and stress passes.
        """
        leaves, treedef = flatten(
            (system, self._jit_nbrs(nbrs, system.n_atoms), params)
        )
        if leaves[0] is not system.positions:  # pragma: no cover - invariant
            return None
        leaves = [self._jit_arg(leaf) for leaf in leaves]
        key = ("autodiff-stress", self.backend, treedef.key, signature(leaves))
        compiled = self._cache.get(key)
        if compiled is FAILED:
            return None
        evaluator = self

        def energy_kernel(strain: Any, *args: Any) -> Any:
            system_, nbrs_, params_ = treedef.unflatten(args)
            strained = evaluator.strained_energy(system_, nbrs_, params_)
            return strained(system_.positions, strain)

        if compiled is None:
            if self.backend == "jax":
                import jax

                def kernel(strain: Any, *args: Any) -> tuple[Any, Any, Any]:
                    positions = args[0]
                    n, b = positions.shape[0], strain.shape[0]
                    packed = do(
                        "concatenate",
                        [
                            do("reshape", positions, (n * 3,)),
                            do("reshape", strain, (b * 6,)),
                        ],
                    )

                    def value(x: Any) -> tuple[Any, Any]:
                        e_graph = energy_kernel(
                            do("reshape", x[n * 3 :], (b, 6)),
                            do("reshape", x[: n * 3], (n, 3)),
                            *args[1:],
                        )
                        return do("sum", e_graph), e_graph

                    (_, e_graph), gradient = jax.value_and_grad(
                        value, has_aux=True
                    )(packed)
                    return (
                        e_graph,
                        -do("reshape", gradient[: n * 3], (n, 3)),
                        do("reshape", gradient[n * 3 :], (b, 6)),
                    )

                compiled = autojit(kernel, backend="jax")
            else:
                compiled = autojit(energy_kernel, backend="torch")
            self._cache[key] = compiled
        zero = do("zeros", (system.n_graphs, 6), like=system.positions)
        try:
            if self.backend == "jax":
                per_graph, forces, derivative = compiled(zero, *leaves)
            else:
                import torch

                params_need_grad = any(
                    getattr(leaf, "requires_grad", False) for leaf in leaves[1:]
                )
                with torch.enable_grad():
                    positions = leaves[0].detach().clone().requires_grad_(True)
                    strain = zero.detach().clone().requires_grad_(True)
                    per_graph = compiled(strain, positions, *leaves[1:])
                    g_pos, derivative = _torch_grad(
                        per_graph.sum(),
                        (positions, strain),
                        create_graph=params_need_grad,
                    )
                forces = -g_pos
                if not params_need_grad:
                    per_graph = per_graph.detach()
        except Exception as exc:  # pragma: no cover - backend dependent
            self._warn(exc)
            self._cache[key] = FAILED
            return None
        return {
            "energy": per_graph,
            "forces": forces,
            "stress": self._sigma(system, derivative),
        }

    def _strained_total(
        self, system: System, nbrs: Any, params: Any
    ) -> Callable[[Any, Any], Any]:
        """``(positions, strain (B, 6)) -> total energy`` under strain."""
        energies = self.strained_energy(system, nbrs, params)
        return lambda positions, strain: do("sum", energies(positions, strain))

    def strained_energy(
        self, system: System, nbrs: Any, params: Any
    ) -> Callable[[Any, Any], Any]:
        """``(positions, strain (B, 6)) -> (B,)`` energies under strain.

        ``positions`` and ``strain`` are free leaves: at zero strain the
        gradient of the energy is ``(dE/dR, V sigma)``, so one reverse pass
        gives forces and stress together.
        """
        basis = self._strain_basis(system.positions)
        eye = do("eye", 3, like=system.positions)

        def strained(positions: Any, strain_params: Any) -> Any:
            strain = do("einsum", "bk,kij->bij", strain_params, basis)
            deform = eye + strain
            if system.n_graphs == 1:
                moved = do("matmul", positions, deform[0])
            else:
                moved = do(
                    "einsum", "ni,nij->nj", positions, deform[system.batch]
                )
            cell = do("matmul", system.cell, deform)
            return self.model.total_energy(
                system.replace(positions=moved, cell=cell), nbrs, params
            )

        return strained

    def _strain_basis(self, like: Any) -> Any:
        if self.backend == "jax":
            return to_backend(
                strain_basis(),
                self.backend,
                dtype=dtype_of(like),
                device=device_of(like),
            )
        key = (dtype_of(like), str(device_of(like)))
        cached = self._strain_basis_cache.get(key)
        if cached is not None:
            return cached
        basis = to_backend(
            strain_basis(),
            self.backend,
            dtype=dtype_of(like),
            device=device_of(like),
        )
        self._strain_basis_cache[key] = basis
        return basis

    def _weighted_strain_basis(self, like: Any) -> Any:
        weights = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])[:, None, None]
        if self.backend == "jax":
            return to_backend(
                strain_basis() * weights,
                self.backend,
                dtype=dtype_of(like),
                device=device_of(like),
            )
        key = (dtype_of(like), str(device_of(like)))
        cached = self._weighted_basis_cache.get(key)
        if cached is not None:
            return cached
        basis = to_backend(
            strain_basis() * weights,
            self.backend,
            dtype=dtype_of(like),
            device=device_of(like),
        )
        self._weighted_basis_cache[key] = basis
        return basis

    def _sigma(self, system: System, derivative: Any) -> Any:
        """Stress ``(B, 3, 3)`` from ``dE/d strain (B, 6)``."""
        basis = self._weighted_strain_basis(system.positions)
        sigma = do("einsum", "bk,kij->bij", derivative, basis)
        return sigma / graph_volume(system)[:, None, None]

    def _energy_forces_stress(
        self, system: System, nbrs: Any, params: Any
    ) -> dict[str, Any]:
        """Energy, forces and stress from one reverse pass.

        Positions and the strain are packed into one flat vector so every
        backend differentiates a single argument; at zero strain the
        position gradient is the plain ``dE/dR``.
        """
        positions = system.positions
        n = int(positions.shape[0])
        b = system.n_graphs
        if self.backend == "torch":
            import torch

            leaves, _ = flatten((system, nbrs, params))
            params_need_grad = any(
                getattr(leaf, "requires_grad", False)
                for leaf in leaves
                if leaf is not positions
            )
            strained_e = self.strained_energy(system, nbrs, params)
            zero_s = do("zeros", (b, 6), like=positions)
            with torch.enable_grad():
                pos_leaf = positions.detach().clone().requires_grad_(True)
                strain_leaf = zero_s.detach().clone().requires_grad_(True)
                per_graph = strained_e(pos_leaf, strain_leaf)
                g_pos, derivative = _torch_grad(
                    per_graph.sum(),
                    (pos_leaf, strain_leaf),
                    create_graph=params_need_grad,
                )
            if not params_need_grad:
                per_graph = per_graph.detach()
            return {
                "energy": per_graph,
                "forces": -g_pos,
                "stress": self._sigma(system, derivative),
            }
        if self.backend == "jax" and b > 1:
            import jax

            strained_e = self.strained_energy(system, nbrs, params)
            zero = do("zeros", (b * 6,), like=positions)
            packed = do(
                "concatenate", [do("reshape", positions, (n * 3,)), zero]
            )

            def val_aux(x: Any) -> tuple[Any, Any]:
                e_graph = strained_e(
                    do("reshape", x[: n * 3], (n, 3)),
                    do("reshape", x[n * 3 :], (b, 6)),
                )
                return do("sum", e_graph), e_graph

            (_, per_graph), gradient = jax.value_and_grad(
                val_aux, has_aux=True
            )(packed)
            return {
                "energy": per_graph,
                "forces": -do("reshape", gradient[: n * 3], (n, 3)),
                "stress": self._sigma(
                    system, do("reshape", gradient[n * 3 :], (b, 6))
                ),
            }
        strained = self._strained_total(system, nbrs, params)
        zero = do("zeros", (b * 6,), like=positions)
        packed = do(
            "concatenate", [do("reshape", positions, (n * 3,)), zero]
        )

        def value(x: Any) -> Any:
            return strained(
                do("reshape", x[: n * 3], (n, 3)),
                do("reshape", x[n * 3 :], (b, 6)),
            )

        total, gradient = ad.value_and_grad(value)(packed)
        return {
            "energy": self._per_graph(total, system, nbrs, params),
            "forces": -do("reshape", gradient[: n * 3], (n, 3)),
            "stress": self._sigma(
                system, do("reshape", gradient[n * 3 :], (b, 6))
            ),
        }

    def stress(self, system: System, nbrs: Any, params: Any) -> Any:
        """``(B, 3, 3)`` stress from the derivative (homogeneous strain)."""
        positions = system.positions
        strained = self._strained_total(system, nbrs, params)
        zero = do("zeros", (system.n_graphs, 6), like=positions)
        if self.backend == "torch":
            import torch

            with torch.enable_grad():
                derivative = ad.grad(lambda s: strained(positions, s))(zero)
            return self._sigma(system, derivative)
        derivative = ad.grad(lambda s: strained(positions, s))(zero)
        return self._sigma(system, derivative)
