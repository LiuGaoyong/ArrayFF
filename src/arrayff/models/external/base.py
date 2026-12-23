"""Base adapters for external (third-party) interatomic potentials.

:class:`ExternalPotential` subclasses
:class:`~arrayff.models.base.PotentialBase`
so third-party force fields (MLIPs such as NequIP, or any ASE calculator) plug
directly into :class:`~arrayff.interfaces.ase.ArrayFFCalculator`,
:class:`~arrayff.models.composite.CompositePotential` (e.g. ``nequip+qeq``)
and :class:`~arrayff.interfaces.torch.TorchModel`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress

from arrayff.core.exceptions import ScopeError
from arrayff.models.base import Capabilities, PotentialBase

__all__ = ["ExternalASEPotential", "ExternalPotential"]

_ALL_CHANGES = ["positions", "numbers", "cell", "pbc"]


class ExternalPotential(PotentialBase):
    """Base class for potentials backed by an external library or model."""

    name: str = "external"
    _auto_jit = False

    def __init__(
        self,
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        method: str = "auto",
    ) -> None:
        super().__init__(
            backend=backend,
            dtype=dtype,
            device=device,
            jit=False,
            method=method,
        )


class ExternalASEPotential(ExternalPotential):
    """Wrap any external :class:`ase.calculators.calculator.Calculator`.

    Enables using an external ASE calculator inside ArrayFF workflows such as
    :class:`~arrayff.models.composite.CompositePotential` or Monte Carlo.
    """

    name = "external_ase"
    _backend_agnostic = True

    def __init__(
        self,
        calculator: Any,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
    ) -> None:
        super().__init__(backend=backend, dtype=dtype, device=device)
        self.calculator = calculator
        self._work: Atoms | None = None
        implemented = set(getattr(calculator, "implemented_properties", ()))
        self.supports_charges = "charges" in implemented
        self.capabilities = Capabilities(
            analytic_forces="forces" in implemented,
            analytic_stress="stress" in implemented,
            per_atom_energy="energies" in implemented,
            produces_charges=self.supports_charges,
            batched=False,
        )

    def _sync_work(self, atoms: Atoms) -> Atoms:
        """Return a detached copy of ``atoms`` preserving arrays and info.

        Building a fresh buffer avoids mutating ``self.calculator.atoms`` in
        place for calculators that store a reference instead of copying it,
        and preserves ``initial_charges``, ``initial_magmoms``, ``info`` and
        custom per-atom arrays (e.g. ``mol-id``, ``layer``, ``tags``).
        """
        work = Atoms(
            numbers=np.array(atoms.numbers, copy=True),
            positions=np.array(atoms.positions, dtype=float, copy=True),
            cell=np.array(atoms.cell.array, dtype=float, copy=True),
            pbc=np.array(atoms.pbc, dtype=bool, copy=True),
            info=dict(atoms.info),
        )
        for key, arr in atoms.arrays.items():
            if key not in ("numbers", "positions"):
                work.arrays[key] = np.array(arr, copy=True)
        return work

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        del method
        props = list(dict.fromkeys(properties))
        work = self._sync_work(atoms)
        check_state: Any = getattr(self.calculator, "check_state", None)
        if check_state is not None:
            changes = list(check_state(work))
        else:
            changes = list(_ALL_CHANGES)
        raw = getattr(self.calculator, "results", {})
        missing = [p for p in props if p not in raw]
        if changes or missing:
            if changes:
                reset = getattr(self.calculator, "reset", None)
                if callable(reset):
                    reset()
                elif hasattr(self.calculator, "results"):
                    self.calculator.results = {}
            self.calculator.calculate(work, props, changes)
            raw = self.calculator.results
        out: dict[str, Any] = {}
        for prop in props:
            if prop not in raw:
                raise ScopeError(
                    f"External ASE calculator {type(self.calculator).__name__} "
                    f"did not provide property {prop!r}"
                )
        if "energy" in props:
            out["energy"] = float(raw["energy"])
        if "forces" in props:
            out["forces"] = np.array(raw["forces"], dtype=float, copy=True)
        if "stress" in props:
            stress = np.array(raw["stress"], dtype=float, copy=True)
            if stress.size == 6:
                stress = voigt_6_to_full_3x3_stress(stress)
            else:
                stress = stress.reshape(3, 3)
            out["stress"] = stress
        if "energies" in props:
            out["energies"] = np.array(
                raw["energies"], dtype=float, copy=True
            )
        if "charges" in props:
            out["charges"] = np.array(raw["charges"], dtype=float, copy=True)
        return out
