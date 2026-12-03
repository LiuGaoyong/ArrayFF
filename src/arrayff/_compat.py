"""Import aliases for the pre-0.2 package layout.

``arrayff.utils``, ``arrayff.potentials`` and ``arrayff.electrostatics`` moved
to :mod:`arrayff.core`, :mod:`arrayff.models` and
:mod:`arrayff.models.electrostatics`.  The finder below maps every old module
name onto the new module object on first import, so ``from
arrayff.potentials.pairwise.lj import LennardJones`` keeps working (and stays
lazy: nothing is imported before it is asked for).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from types import ModuleType

__all__ = ["install", "translate"]

#: Longest prefix first; the first match wins.
_PREFIXES: tuple[tuple[str, str], ...] = (
    ("arrayff.utils.ase", "arrayff.core.atoms"),
    ("arrayff.utils", "arrayff.core"),
    ("arrayff.potentials.eam.io.eam", "arrayff.io.eam_setfl"),
    ("arrayff.potentials.eam.io", "arrayff.io"),
    ("arrayff.potentials.calculator", "arrayff.interfaces.ase"),
    ("arrayff.potentials", "arrayff.models"),
    ("arrayff.electrostatics", "arrayff.models.electrostatics"),
)

_WARNED: set[str] = set()


def translate(name: str) -> str | None:
    """Return the new module name for a legacy ``name`` (or ``None``)."""
    for old, new in _PREFIXES:
        if name == old or name.startswith(old + "."):
            return new + name[len(old) :]
    return None


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        target_name = translate(fullname)
        if target_name is None:
            return None
        if importlib.util.find_spec(target_name) is None:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec) -> ModuleType:
        legacy = spec.name.split(".")[1]
        if legacy not in _WARNED:
            _WARNED.add(legacy)
            warnings.warn(
                f"arrayff.{legacy} is deprecated; import from "
                f"{translate('arrayff.' + legacy)} instead",
                DeprecationWarning,
                stacklevel=2,
            )
        return importlib.import_module(translate(spec.name))  # type: ignore

    def exec_module(self, module: ModuleType) -> None:
        """The aliased module is already executed."""


def install() -> None:
    """Register the alias finder once (idempotent)."""
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
