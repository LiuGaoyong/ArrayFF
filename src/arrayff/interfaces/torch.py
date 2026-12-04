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

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch
from ase import Atoms
from torch import nn

from arrayff.models._torch import sync_placement
from arrayff.models.registry import (
    SHARED_OPTIONS,
    has_torch,
    parse_spec,
    resolve,
    route_kwargs,
)

__all__ = ["TorchModel"]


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
    **kwargs:
        Shared options and ``name={...}`` component options, as for
        :func:`arrayff.models.registry.build_potential`.
    """

    def __init__(
        self,
        spec: str,
        *,
        species: Sequence[int] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
        frozen: Sequence[str] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.spec = spec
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
        if device is not None:
            self.to(device)

    def _apply(self, fn, *args, **kwargs):
        module = super()._apply(fn, *args, **kwargs)
        for component in self._frozen.values():
            sync_placement(component, self._placement)
        return module

    # -- components ------------------------------------------------------------
    def component(self, name: str) -> Any:
        """The component registered under ``name``."""
        if name in self.trainable:
            return self.trainable[name]
        return self._frozen[name]

    @property
    def components(self) -> list[Any]:
        return [self.component(name) for name in self.names]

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
        if stress and not caps.analytic_stress:
            return False
        return True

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
        if stress and any(a.cell.rank != 3 for a in structures):
            raise ValueError("stress requires a fully periodic cell")
        offsets = np.concatenate(([0], np.cumsum([len(a) for a in structures])))
        positions = torch.as_tensor(
            np.concatenate([np.asarray(a.positions) for a in structures]),
            dtype=self._placement.dtype,
            device=self._placement.device,
        )
        components = self.components
        needs_leaf = (forces or stress) and not all(
            self._analytic(c, forces, stress) for c in components
        )
        leaf = positions.requires_grad_(True) if needs_leaf else positions

        want = ("energy",) + ("forces",) * forces + ("stress",) * stress
        energy_terms, force_terms, stress_terms = [], [], []
        charge_parts: list[torch.Tensor] = []
        autodiff_total = None
        for component in components:
            analytic = self._analytic(component, forces, stress)
            produces = component.capabilities.produces_charges and charges
            e_parts, f_parts, s_parts = [], [], []
            for system, nbrs, params, start, stop in self._contexts(
                component, structures, offsets
            ):
                if analytic:
                    wanted = want + ("charges",) * produces
                    out = component.analytic(system, nbrs, params, wanted)
                    e_parts.append(out["energy"])
                    if forces:
                        f_parts.append(out["forces"])
                    if stress:
                        s_parts.append(out["stress"])
                    if produces:
                        charge_parts.append(out["charges"])
                    continue
                system = system.replace(positions=leaf[start:stop])
                energy = component.total_energy(system, nbrs, params)
                e_parts.append(energy)
                autodiff_total = (
                    energy.sum()
                    if autodiff_total is None
                    else autodiff_total + energy.sum()
                )
                if stress:
                    s_parts.append(
                        component._evaluator.stress(system, nbrs, params)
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

        result: dict[str, torch.Tensor] = {"energy": sum(energy_terms)}
        if forces:
            total = (
                sum(force_terms) if force_terms else torch.zeros_like(positions)
            )
            if autodiff_total is not None:
                (gradient,) = torch.autograd.grad(
                    autodiff_total,
                    leaf,
                    create_graph=self.training,
                    retain_graph=True,
                )
                total = total - gradient
            result["forces"] = total
        if stress:
            result["stress"] = sum(stress_terms)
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
        if len(parts) == 1:
            return parts[0]
        from arrayff.models.composite import CompositePotential

        return CompositePotential(parts)

    def to_calculator(self, **kwargs: Any) -> Any:
        """An ASE calculator evaluating the current parameters."""
        from arrayff.interfaces.ase import ArrayFFCalculator

        return ArrayFFCalculator(self.to_potential(), **kwargs)
