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

from arrayff.models.base import Capabilities, PotentialBase

__all__ = ["ExternalASEPotential", "ExternalPotential"]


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

    def __init__(
        self,
        calculator: Any,
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
    ) -> None:
        super().__init__(backend=backend, dtype=dtype, device=device)
        self.calculator = calculator
        implemented = set(getattr(calculator, "implemented_properties", ()))
        self.supports_charges = "charges" in implemented
        self.capabilities = Capabilities(
            analytic_forces="forces" in implemented,
            analytic_stress="stress" in implemented,
            per_atom_energy="energies" in implemented,
            produces_charges=self.supports_charges,
            batched=False,
        )

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        del method
        props = list(dict.fromkeys(properties))
        work = atoms.copy()
        work.calc = None
        self.calculator.calculate(
            work, props, ["positions", "numbers", "cell", "pbc"]
        )
        raw = self.calculator.results
        out: dict[str, Any] = {}
        if "energy" in props:
            out["energy"] = float(raw["energy"])
        if "forces" in props:
            out["forces"] = np.asarray(raw["forces"], dtype=float)
        if "stress" in props:
            stress = np.asarray(raw["stress"], dtype=float)
            if stress.size == 6:
                stress = voigt_6_to_full_3x3_stress(stress)
            else:
                stress = stress.reshape(3, 3)
            out["stress"] = stress
        if "energies" in props and "energies" in raw:
            out["energies"] = np.asarray(raw["energies"], dtype=float)
        if "charges" in props and "charges" in raw:
            out["charges"] = np.asarray(raw["charges"], dtype=float)
        return out
