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

__all__ = ["Capabilities", "Evaluator", "PROPERTIES"]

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

    def analytic_properties(self) -> set[str]:
        props = {"energy"}
        if self.analytic_forces:
            props.add("forces")
        if self.analytic_stress:
            props.add("stress")
        if self.per_atom_energy:
            props.add("energies")
        return props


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

    @property
    def compiles(self) -> bool:
        """Whether ``jit`` takes effect: only torch and JAX compile kernels."""
        return self.jit and self.backend in ("torch", "jax")

    def clear(self) -> None:
        self._cache.clear()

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
    ) -> dict[str, Any]:
        analytic, autodiff = self.split(tuple(properties), method)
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
        leaves, treedef = flatten((system, nbrs, params))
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
        return dict(zip(want, values))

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
        elif both and not self.compiles:
            out.update(self._energy_forces_stress(system, nbrs, params))
        else:
            if "energy" in want or "forces" in want:
                out.update(self._energy_forces(system, nbrs, params, want))
            if "stress" in want:
                out["stress"] = self.stress(system, nbrs, params)
        if "energies" in want:
            out["energies"] = self.model.per_atom_energy(system, nbrs, params)
        return out

    def _energy_forces(
        self, system: System, nbrs: Any, params: Any, want: tuple[str, ...]
    ) -> dict[str, Any]:
        if self.compiles:
            jitted = self._jit_energy_forces(system, nbrs, params, want)
            if jitted is not None:
                return jitted
        if "forces" not in want:
            return {"energy": self.model.total_energy(system, nbrs, params)}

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
        leaves, treedef = flatten((system, nbrs, params))
        if leaves[0] is not system.positions:  # pragma: no cover - invariant
            return None
        leaves = [self._jit_arg(leaf) for leaf in leaves]
        key = ("autodiff", self.backend, want, treedef.key, signature(leaves))
        compiled = self._cache.get(key)
        if compiled is FAILED:
            return None
        total_fn = self._total

        def energy_kernel(*args: Any) -> Any:
            return total_fn(*treedef.unflatten(args))

        if compiled is None:
            if self.backend == "jax":

                def kernel(*args: Any) -> tuple[Any, Any]:
                    total, gradient = ad.value_and_grad(
                        lambda p: energy_kernel(p, *args[1:])
                    )(args[0])
                    return total, -gradient

                compiled = autojit(kernel, backend="jax")
            else:
                compiled = autojit(energy_kernel, backend="torch")
            self._cache[key] = compiled
        try:
            if self.backend == "jax":
                total, forces = compiled(*leaves)
            else:
                import torch

                positions = leaves[0].detach().clone().requires_grad_(True)
                total = compiled(positions, *leaves[1:])
                forces = None
                if "forces" in want:
                    (gradient,) = torch.autograd.grad(total, positions)
                    forces = -gradient
                total = total.detach()
        except Exception as exc:  # pragma: no cover - backend dependent
            self._warn(exc)
            self._cache[key] = FAILED
            return None
        out = {"energy": self._per_graph(total, system, nbrs, params)}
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
        leaves, treedef = flatten((system, nbrs, params))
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
            strained = evaluator._strained_total(system_, nbrs_, params_)
            return strained(system_.positions, strain)

        if compiled is None:
            if self.backend == "jax":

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

                    def value(x: Any) -> Any:
                        return energy_kernel(
                            do("reshape", x[n * 3 :], (b, 6)),
                            do("reshape", x[: n * 3], (n, 3)),
                            *args[1:],
                        )

                    total, gradient = ad.value_and_grad(value)(packed)
                    return (
                        total,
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
                total, forces, derivative = compiled(zero, *leaves)
            else:
                import torch

                positions = leaves[0].detach().clone().requires_grad_(True)
                strain = zero.detach().clone().requires_grad_(True)
                total = compiled(strain, positions, *leaves[1:])
                g_pos, derivative = torch.autograd.grad(
                    total, (positions, strain)
                )
                forces = -g_pos
                total = total.detach()
        except Exception as exc:  # pragma: no cover - backend dependent
            self._warn(exc)
            self._cache[key] = FAILED
            return None
        return {
            "energy": self._per_graph(total, system, nbrs, params),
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
        return to_backend(
            strain_basis(),
            self.backend,
            dtype=dtype_of(like),
            device=device_of(like),
        )

    def _sigma(self, system: System, derivative: Any) -> Any:
        """Stress ``(B, 3, 3)`` from ``dE/d strain (B, 6)``."""
        positions = system.positions
        weights = to_backend(
            np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]),
            self.backend,
            dtype=dtype_of(positions),
            device=device_of(positions),
        )
        basis = self._strain_basis(positions)
        sigma = do("einsum", "bk,kij->bij", derivative * weights, basis)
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
        derivative = ad.grad(lambda s: strained(positions, s))(zero)
        return self._sigma(system, derivative)
