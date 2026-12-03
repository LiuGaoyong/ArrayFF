"""ASE calculator adapter.

Every potential can be driven through :class:`ase.Calculator`, so
``Atoms.get_potential_energy()`` / ``get_forces()`` (and MD, optimizers,
NEB, ...) work unchanged::

    ArrayFFCalculator("lj")
    ArrayFFCalculator("emt+qeq", qeq={"chi": {...}, "J": {...}})
    ArrayFFCalculator(EMT(backend="torch"))

Charge models additionally expose ``results["charges"]`` and potentials with
per-atom energies expose ``results["energies"]``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Any

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from arrayff.models.registry import build_potential

__all__ = [
    "ArrayFFCalculator",
    "EAMCalculator",
    "EMTCalculator",
    "LJ93Calculator",
    "LJCalculator",
    "MorseCalculator",
    "QEqCalculator",
]

#: Keywords consumed by :class:`ase.calculators.calculator.Calculator`.
_CALCULATOR_PARAMETERS = {
    "label",
    "directory",
    "restart",
    "ignore_bad_restart_file",
    "atoms",
    "discard",
    "logfile",
    "use_cache",
    "txt",
    "communicator",
}


def _supports(potential: Any, prop: str) -> bool:
    supports = getattr(potential, "supports", None)
    return bool(supports(prop)) if callable(supports) else False


class ArrayFFCalculator(Calculator):
    """Wrap a potential (or a potential spec string) as an ASE calculator.

    Parameters
    ----------
    potential:
        A potential object or a spec such as ``"lj"`` / ``"emt+qeq"``; see
        :func:`arrayff.models.registry.build_potential`.
    method:
        Derivative method override (``"analytic"``, ``"autodiff"``, ...).
        With a spec string it is passed to every component instead.
    **kwargs:
        ASE calculator options (``label``, ``directory``, ...) and, for a
        spec string, the potential options.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        potential: Any,
        /,
        *,
        method: str | None = None,
        **kwargs: Any,
    ) -> None:
        ase_kwargs = {
            key: kwargs.pop(key)
            for key in list(kwargs)
            if key in _CALCULATOR_PARAMETERS
        }
        super().__init__(**ase_kwargs)
        assert self.parameters is not None
        if isinstance(potential, str):
            if method is not None:
                kwargs["method"] = method
                method = None
            self.parameters.update({"potential": potential, **kwargs})
        self.potential = build_potential(potential, **kwargs)
        self.method = method
        supported = ["energy", "forces", "stress"]
        if getattr(self.potential, "supports_charges", False):
            supported.append("charges")
        if _supports(self.potential, "energies"):
            supported.append("energies")
        # ASE reads this attribute per instance.
        self.implemented_properties = supported

    def get_stress(self, atoms: Any = None) -> Any:
        """Return a zero Voigt stress vector for non-periodic systems.

        ASE always exposes an ``Atoms.cell`` object, even for molecules.
        Asking for stress there is not meaningful; return zeros instead of
        raising, and do not add a ``stress`` entry to ``results``.
        """
        if atoms is None:
            atoms = self.atoms
        if atoms is None or atoms.cell.rank != 3:
            return np.zeros(6)
        return super().get_stress(atoms)

    def calculate(
        self,
        atoms: Any = None,
        properties: Iterable[str] = ("energy",),
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        requested = set(properties)
        if (
            "stress" in requested
            and self.atoms is not None
            and self.atoms.cell.rank != 3
        ):
            requested.discard("stress")
        wanted = ["energy"]
        for prop in ("forces", "stress", "energies"):
            if prop in requested:
                wanted.append(prop)
        if getattr(self.potential, "supports_charges", False):
            # A charge model always exposes its charges after a calculation,
            # even for an energy-only request.
            wanted.append("charges")

        result = self.potential.evaluate(
            self.atoms, properties=tuple(wanted), method=self.method
        )
        self.results["energy"] = result["energy"]
        self.results["free_energy"] = result["energy"]
        if "forces" in result:
            self.results["forces"] = result["forces"]
        if "stress" in result:
            self.results["stress"] = full_3x3_to_voigt_6_stress(
                result["stress"]
            )
        for prop in ("charges", "energies"):
            if prop in result:
                self.results[prop] = result[prop]


def _deprecated(name: str, spec: str) -> None:
    warnings.warn(
        f"{name} is deprecated; use ArrayFFCalculator({spec!r}, ...)",
        DeprecationWarning,
        stacklevel=3,
    )


class LJCalculator(ArrayFFCalculator):
    """Deprecated alias of ``ArrayFFCalculator("lj", ...)``."""

    def __init__(self, **kwargs: Any) -> None:
        _deprecated(type(self).__name__, "lj")
        super().__init__("lj", **kwargs)


class LJ93Calculator(ArrayFFCalculator):
    """Deprecated alias of ``ArrayFFCalculator("lj93", ...)``."""

    def __init__(self, **kwargs: Any) -> None:
        _deprecated(type(self).__name__, "lj93")
        super().__init__("lj93", **kwargs)


class MorseCalculator(ArrayFFCalculator):
    """Deprecated alias of ``ArrayFFCalculator("morse", ...)``."""

    def __init__(self, **kwargs: Any) -> None:
        _deprecated(type(self).__name__, "morse")
        super().__init__("morse", **kwargs)


class EMTCalculator(ArrayFFCalculator):
    """Deprecated alias of ``ArrayFFCalculator("emt", ...)``."""

    def __init__(self, **kwargs: Any) -> None:
        _deprecated(type(self).__name__, "emt")
        super().__init__("emt", **kwargs)


class EAMCalculator(ArrayFFCalculator):
    """Deprecated alias of ``ArrayFFCalculator("eam", potential=...)``."""

    def __init__(self, potential: str, **kwargs: Any) -> None:
        _deprecated(type(self).__name__, "eam")
        super().__init__("eam", potential=potential, **kwargs)


class QEqCalculator(ArrayFFCalculator):
    """Deprecated alias of ``ArrayFFCalculator("qeq", ...)``."""

    def __init__(self, **kwargs: Any) -> None:
        _deprecated(type(self).__name__, "qeq")
        super().__init__("qeq", **kwargs)
