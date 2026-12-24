"""Trainable torch models built from a potential spec.

::

    model = TorchModel(
        "lj+qeq",
        species=[8, 1],
        qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    )
    out = model([atoms_a, atoms_b], forces=True)   # energy (B,), forces (N, 3)

Every component uses its trainable torch module when the registry has one
(``LJTorch``, ``QEqTorch``, ...); components listed in ``frozen`` (or
without a torch module) run as plain potentials on the torch backend.

Forces are summed component by component: components with closed-form
forces contribute their analytic forces (which stay differentiable with
respect to the parameters, so force matching trains them), and only the
components without them are differentiated with respect to one positions
leaf shared by the whole batch.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from ase import Atoms
from ase.data import atomic_numbers
from torch import nn

from arrayff.models._torch import sync_placement
from arrayff.models.base import Capabilities, PotentialBase
from arrayff.models.registry import (
    SHARED_OPTIONS,
    canonical_name,
    has_torch,
    parse_spec,
    resolve,
    route_kwargs,
)

__all__ = ["EnergyShiftPotential", "TorchCompileWarning", "TorchModel"]

#: Accepted mapping shapes for per-species energy shifts.
ShiftsLike = (
    Mapping[int, float] | Mapping[str, float] | Mapping[int | str, float]
)


class EnergyShiftPotential(PotentialBase):
    """Constant per-species reference energy offset (zero forces/stress)."""

    name = "energy_shift"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=True,
    )

    def __init__(
        self,
        shifts: ShiftsLike,
        *,
        backend: str = "torch",
        dtype: Any = None,
        device: Any = None,
    ) -> None:
        super().__init__(backend=backend, dtype=dtype, device=device)
        self.shifts: dict[int, float] = {}
        for key, value in shifts.items():
            z = (
                int(atomic_numbers[key])
                if isinstance(key, str) and not key.isdigit()
                else int(key)
            )
            self.shifts[z] = float(value)

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        del method
        per_atom = np.array(
            [self.shifts.get(int(z), 0.0) for z in atoms.numbers], dtype=float
        )
        out: dict[str, Any] = {}
        if "energy" in properties:
            out["energy"] = float(per_atom.sum())
        if "energies" in properties:
            out["energies"] = per_atom
        if "forces" in properties:
            out["forces"] = np.zeros((len(atoms), 3), dtype=float)
        if "stress" in properties:
            out["stress"] = np.zeros((3, 3), dtype=float)
        return out

    def evaluate_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, np.ndarray]:
        del method
        structures = list(atoms_list)
        if not structures:
            raise ValueError("evaluate_batch requires at least one structure")
        per_frame = [
            np.array(
                [self.shifts.get(int(z), 0.0) for z in a.numbers], dtype=float
            )
            for a in structures
        ]
        n_total = sum(len(a) for a in structures)
        out: dict[str, np.ndarray] = {}
        if "energy" in properties:
            out["energy"] = np.array(
                [float(arr.sum()) for arr in per_frame], dtype=float
            )
        if "energies" in properties:
            out["energies"] = (
                np.concatenate(per_frame, axis=0)
                if per_frame
                else np.zeros(0, dtype=float)
            )
        if "forces" in properties:
            out["forces"] = np.zeros((n_total, 3), dtype=float)
        if "stress" in properties:
            out["stress"] = np.zeros((len(structures), 3, 3), dtype=float)
        return out


class TorchCompileWarning(UserWarning):
    """``torch.compile`` failed; the kernel named in the message runs
    eagerly.  Silence it with ``warnings.filterwarnings``."""


class TorchModel(nn.Module):
    """Sum of trainable (and frozen) potentials as one ``nn.Module``.

    Parameters
    ----------
    spec:
        Potential spec such as ``"lj"`` or ``"emt+qeq"``.
    species:
        Atomic numbers to train for; passed to every component that takes
        it.
    dtype, device:
        Placement of all components; ``model.to(...)`` moves them later.
    frozen:
        Component names that run as plain potentials (not trained) even if
        they have a torch module.
    compile:
        Run each component's ``analytic`` and ``total_energy`` kernels
        through ``torch.compile`` (``dynamic=True``; a dictionary is passed
        on as options).  The first call of a kernel runs eagerly; the second
        compiles it, which can take tens of seconds.  When compiling or
        running a compiled kernel
        fails, that kernel runs eagerly from then on and a
        :class:`TorchCompileWarning` names it.  Stress by autodiff always
        runs eagerly.
    **kwargs:
        Shared options and ``name={...}`` component options, as for
        :func:`arrayff.models.registry.build_potential`.
    """

    _placement: torch.Tensor

    def __init__(
        self,
        spec: str,
        *,
        species: Sequence[int] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
        frozen: Sequence[str] = (),
        compile: bool | dict[str, Any] = False,
        energy_shift: ShiftsLike | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.compile_options: dict[str, Any] | None = None
        if compile is not False:
            extra = compile if isinstance(compile, dict) else {}
            self.compile_options = {"dynamic": True, **extra}
        self._kernels: dict[tuple[int, str], Any] = {}
        self.names = parse_spec(spec)
        frozen_names = set(parse_spec("+".join(frozen))) if frozen else set()
        if not frozen_names <= set(self.names):
            raise ValueError(
                f"frozen components {sorted(frozen_names - set(self.names))} "
                f"are not part of {spec!r}"
            )
        classes = {
            name: resolve(
                name,
                "torch"
                if name not in frozen_names and has_torch(name)
                else "target",
            )
            for name in self.names
        }
        options = dict(kwargs, dtype=dtype, backend="torch")
        if species is not None:
            options["species"] = list(species)
        routed = route_kwargs(
            self.names,
            options,
            classes=classes,
            shared=SHARED_OPTIONS + ("species",),
        )
        self.trainable = nn.ModuleDict()
        self._frozen: dict[str, Any] = {}
        for name in self.names:
            component = classes[name](**routed[name])
            if isinstance(component, nn.Module):
                self.trainable[name] = component
            else:
                self._frozen[name] = component
        self.register_buffer(
            "_placement", torch.zeros(0, dtype=dtype), persistent=False
        )
        self._energy_shifts: dict[int, float] = {}
        if energy_shift:
            self.set_energy_shift(energy_shift)
        if device is not None:
            self.to(device)

    @property
    def energy_shift(self) -> dict[int, float]:
        """Per-species constant energy shift ``{Z: eV/atom}``."""
        return dict(self._energy_shifts)

    def set_energy_shift(self, shifts: ShiftsLike | None) -> None:
        """Set or clear the per-species reference energy offset."""
        self._energy_shifts = {}
        if not shifts:
            return
        for key, value in shifts.items():
            z = (
                int(atomic_numbers[key])
                if isinstance(key, str) and not key.isdigit()
                else int(key)
            )
            self._energy_shifts[z] = float(value)

    def _apply(self, fn, *args, **kwargs):
        module = super()._apply(fn, *args, **kwargs)
        for component in self._frozen.values():
            sync_placement(component, self._placement)
        return module

    # -- components ------------------------------------------------------------
    def component(self, name: str) -> Any:
        """The component registered under ``name`` (or any of its aliases)."""
        key = name
        if key not in self.trainable and key not in self._frozen:
            try:
                key = canonical_name(name)
            except KeyError:
                raise KeyError(name) from None
        if key in self.trainable:
            return self.trainable[key]
        if key in self._frozen:
            return self._frozen[key]
        raise KeyError(name)

    @property
    def components(self) -> list[Any]:
        return [self.component(name) for name in self.names]

    def cache_structures(self, size: int) -> None:
        """Keep the neighbour tables of up to ``size`` structures.

        Training visits the same structures every epoch; with this on,
        their tables (and many-body extras such as the ReaxFF topology)
        are built once instead of on every step.  A table is reused only
        for bitwise identical geometry and species.  ``size=0`` restores
        the single-entry Verlet cache of each component.
        """
        for component in self.components:
            cache = getattr(component, "_neighbors", None)
            if cache is not None:
                cache.memoize(size)
            batch_cache = getattr(component, "_batch_nbrs_cache", None)
            if batch_cache is not None:
                batch_cache.clear()

    @staticmethod
    def _contexts(
        component: Any, structures: list[Atoms], offsets: np.ndarray
    ) -> Iterator[tuple[Any, Any, Any, int, int]]:
        """Yield ``(system, nbrs, params, first_atom, end_atom)`` chunks."""
        if len(structures) == 1:
            system, nbrs, params = component._context(structures[0])
            yield system, nbrs, params, 0, int(offsets[1])
        elif component.capabilities.batched:
            system, nbrs, params = component._batch_context(structures)
            yield system, nbrs, params, 0, int(offsets[-1])
        else:
            for index, atoms in enumerate(structures):
                system, nbrs, params = component._context(atoms)
                yield (
                    system,
                    nbrs,
                    params,
                    int(offsets[index]),
                    int(offsets[index + 1]),
                )

    @staticmethod
    def _analytic(component: Any, forces: bool, stress: bool) -> bool:
        caps = component.capabilities
        if forces and not caps.analytic_forces:
            return False
        return not (stress and not caps.analytic_stress)

    def _kernel(self, component: Any, method: str) -> Any:
        """``component.<method>``, compiled when ``compile`` is on."""
        eager = getattr(component, method)
        if self.compile_options is None:
            return eager
        key = (id(component), method)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = self._compiled(component, method, eager)
            self._kernels[key] = kernel
        return kernel

    def _compiled(self, component: Any, method: str, eager: Any) -> Any:
        label = f"{type(component).__name__}.{method}"

        def fall_back(exc: BaseException) -> None:
            import warnings

            warnings.warn(
                f"torch.compile of {label} failed ({type(exc).__name__}: "
                f"{exc}); running it eagerly",
                TorchCompileWarning,
                stacklevel=4,
            )
            self._kernels[(id(component), method)] = eager

        try:
            compiled = torch.compile(eager, **(self.compile_options or {}))
        except Exception as exc:
            fall_back(exc)
            return eager

        warmed = False

        def run(*args: Any) -> Any:
            nonlocal warmed
            if self._kernels.get((id(component), method)) is eager:
                return eager(*args)
            if not warmed:
                # One eager call first: it resolves the torch functions
                # used by ``do`` and fills lazily built tables, both of
                # which import modules or mutate state that Dynamo would
                # otherwise break the graph on.
                warmed = True
                return eager(*args)
            try:
                return compiled(*args)
            except Exception as exc:
                fall_back(exc)
                return eager(*args)

        return run

    # -- evaluation ------------------------------------------------------------
    def forward(
        self,
        atoms: Atoms | Sequence[Atoms],
        *,
        forces: bool = True,
        stress: bool = False,
        charges: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Energies ``(B,)``, forces ``(N, 3)``, stress ``(B, 3, 3)``.

        ``atoms`` is one structure (``B = 1``) or a sequence of structures;
        forces of all structures are concatenated in order.  ``charges``
        returns the ``(N,)`` charges of the charge model.
        """
        structures = [atoms] if isinstance(atoms, Atoms) else list(atoms)
        if not structures:
            raise ValueError("TorchModel needs at least one structure")
        # Components may share parameter tables across the structures of
        # this call (see ReaxFFTorch._shared_tables); a new token per call,
        # cleared on return, keeps a table from outliving its graph.
        self._forward_count = getattr(self, "_forward_count", 0) + 1
        for component in self.trainable.values():
            comp: Any = component
            comp._forward_token = (id(self), self._forward_count)
        try:
            return self._forward(structures, forces, stress, charges)
        finally:
            for component in self.trainable.values():
                comp = component
                comp._forward_token = None
                comp._tables_cache = None

    def _forward(
        self,
        structures: list[Atoms],
        forces: bool,
        stress: bool,
        charges: bool,
        *,
        _allow_create_graph: bool = True,
    ) -> dict[str, torch.Tensor]:
        forces = bool(forces)
        stress = bool(stress)
        charges = bool(charges)
        if stress and any(a.cell.rank != 3 for a in structures):
            raise ValueError("stress requires a fully periodic cell")
        outer_grad = torch.is_grad_enabled()
        offsets = np.concatenate(([0], np.cumsum([len(a) for a in structures])))
        components = self.components
        needs_leaf = (forces or stress) and not all(
            hasattr(c, "forward_batch") or self._analytic(c, forces, stress)
            for c in components
        )
        has_external = any(hasattr(c, "forward_batch") for c in components)
        if not outer_grad and (needs_leaf or has_external):
            with torch.enable_grad():
                out = self._forward(
                    structures,
                    forces,
                    stress,
                    charges,
                    _allow_create_graph=False,
                )
            return {k: v.detach() for k, v in out.items()}
        saved_implicit: list[tuple[Any, Any]] = []
        if not _allow_create_graph:
            for c in components:
                if hasattr(c, "implicit"):
                    saved_implicit.append(
                        (c, getattr(c, "_allow_implicit", True))
                    )
                    c._allow_implicit = False
        try:
            return self._forward_impl(
                structures,
                forces,
                stress,
                charges,
                offsets=offsets,
                components=components,
                needs_leaf=needs_leaf,
                _allow_create_graph=_allow_create_graph,
            )
        finally:
            for c, prev in saved_implicit:
                c._allow_implicit = prev

    def _forward_impl(
        self,
        structures: list[Atoms],
        forces: bool,
        stress: bool,
        charges: bool,
        *,
        offsets: np.ndarray,
        components: list[Any],
        needs_leaf: bool,
        _allow_create_graph: bool,
    ) -> dict[str, torch.Tensor]:
        leaf: torch.Tensor | None = None
        if needs_leaf:
            pos = torch.as_tensor(
                np.concatenate([np.asarray(a.positions) for a in structures]),
                dtype=self._placement.dtype,
                device=self._placement.device,
            )
            leaf = pos.requires_grad_(True) if forces else pos

        want = ("energy",) + ("forces",) * forces + ("stress",) * stress
        energy_terms: list[torch.Tensor] = []
        force_terms: list[torch.Tensor] = []
        stress_terms: list[torch.Tensor] = []
        charge_parts: list[torch.Tensor] = []
        strained: list[list[tuple[Any, Any, torch.Tensor]]] = []
        autodiff_total: torch.Tensor | None = None
        for component in components:
            if hasattr(component, "forward_batch"):
                ext_out = component.forward_batch(
                    structures, forces=forces, stress=stress
                )
                energy_terms.append(ext_out["energy"])
                if forces and "forces" in ext_out:
                    force_terms.append(ext_out["forces"])
                if stress and "stress" in ext_out:
                    stress_terms.append(ext_out["stress"])
                if charges and "charges" in ext_out:
                    charge_parts.append(ext_out["charges"])
                continue
            analytic = self._analytic(component, forces, stress)
            produces = component.capabilities.produces_charges and charges
            e_parts: list[torch.Tensor] = []
            f_parts: list[torch.Tensor] = []
            s_parts: list[torch.Tensor] = []
            strain_parts: list[tuple[Any, Any, torch.Tensor]] = []
            for system, nbrs, params, start, stop in self._contexts(
                component, structures, offsets
            ):
                if analytic:
                    wanted = want + ("charges",) * produces
                    out = self._kernel(component, "analytic")(
                        system, nbrs, params, wanted
                    )
                    e_parts.append(out["energy"])
                    if forces:
                        f_parts.append(out["forces"])
                    if stress:
                        s_parts.append(out["stress"])
                    if produces:
                        charge_parts.append(out["charges"])
                    continue
                if leaf is None:
                    leaf = torch.as_tensor(
                        np.concatenate(
                            [np.asarray(a.positions) for a in structures]
                        ),
                        dtype=self._placement.dtype,
                        device=self._placement.device,
                    )
                assert leaf is not None
                system = system.replace(positions=leaf[start:stop])
                if stress:
                    # Strain is a second leaf so that the single backward
                    # pass below yields forces and stress together.
                    strain = torch.zeros(
                        (system.n_graphs, 6),
                        dtype=leaf.dtype,
                        device=leaf.device,
                        requires_grad=True,
                    )
                    energy = component._evaluator.strained_energy(
                        system, nbrs, params
                    )(system.positions, strain)
                    strain_parts.append((component, system, strain))
                else:
                    energy = self._kernel(component, "total_energy")(
                        system, nbrs, params
                    )
                e_parts.append(energy)
                autodiff_total = (
                    energy.sum()
                    if autodiff_total is None
                    else autodiff_total + energy.sum()
                )
                if produces:
                    charge_parts.append(
                        component.analytic(system, nbrs, params, ("charges",))[
                            "charges"
                        ]
                    )
            energy_terms.append(torch.cat(e_parts))
            if f_parts:
                force_terms.append(torch.cat(f_parts))
            if s_parts:
                stress_terms.append(torch.cat(s_parts))
            if strain_parts:
                strained.append(strain_parts)

        total_energy: torch.Tensor = sum(energy_terms[1:], energy_terms[0])
        if self._energy_shifts:
            shift_vals = [
                sum(self._energy_shifts.get(int(z), 0.0) for z in a.numbers)
                for a in structures
            ]
            total_energy = total_energy + torch.as_tensor(
                shift_vals,
                dtype=self._placement.dtype,
                device=self._placement.device,
            )
        result: dict[str, torch.Tensor] = {"energy": total_energy}
        position_gradient = None
        if autodiff_total is not None and (forces or strained):
            # One backward pass for every autodiff force and stress term.
            strains = [s for parts in strained for _, _, s in parts]
            inputs: list[torch.Tensor] = (
                [leaf] if (forces and leaf is not None) else []
            ) + strains
            if not autodiff_total.requires_grad:
                gradients = [torch.zeros_like(inp) for inp in inputs]
            else:
                keep_graph = self.training and _allow_create_graph
                raw_gradients = list(
                    torch.autograd.grad(
                        autodiff_total,
                        inputs,
                        create_graph=keep_graph,
                        retain_graph=keep_graph,
                        allow_unused=True,
                    )
                )
                gradients = [
                    torch.zeros_like(inp) if g is None else g
                    for inp, g in zip(inputs, raw_gradients, strict=True)
                ]
            if forces:
                position_gradient = gradients.pop(0)
            for parts in strained:
                sigma = [
                    component._evaluator._sigma(system, gradients.pop(0))
                    for component, system, _ in parts
                ]
                stress_terms.append(torch.cat(sigma))
        if forces:
            total: torch.Tensor = (
                sum(force_terms[1:], force_terms[0])
                if force_terms
                else torch.zeros(
                    (int(offsets[-1]), 3),
                    dtype=self._placement.dtype,
                    device=self._placement.device,
                )
            )
            if position_gradient is not None:
                total = total - position_gradient
            result["forces"] = total
        if stress:
            result["stress"] = sum(stress_terms[1:], stress_terms[0])
        if charges:
            if not charge_parts:
                raise ValueError(f"{self.spec!r} has no charge model")
            result["charges"] = torch.cat(charge_parts)
        return result

    # -- export ----------------------------------------------------------------
    def to_potential(self) -> Any:
        """The current model as an arrayff potential (torch backend)."""
        parts = []
        for component in self.components:
            if hasattr(component, "as_potential"):
                parts.append(
                    component.as_potential(
                        backend="torch",
                        dtype=self._placement.dtype,
                        device=self._placement.device,
                    )
                )
            else:
                parts.append(component)
        if self._energy_shifts:
            parts.append(
                EnergyShiftPotential(
                    self._energy_shifts,
                    backend="torch",
                    dtype=self._placement.dtype,
                    device=self._placement.device,
                )
            )
        if len(parts) == 1:
            return parts[0]
        from arrayff.models.composite import CompositePotential

        return CompositePotential(parts)

    def to_calculator(self, **kwargs: Any) -> Any:
        """An ASE calculator evaluating the current parameters."""
        from arrayff.interfaces.ase import ArrayFFCalculator

        return ArrayFFCalculator(self.to_potential(), **kwargs)
