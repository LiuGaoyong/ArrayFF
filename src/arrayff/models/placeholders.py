"""Declared but not yet implemented potentials.

They are registered with ``implemented=False`` so the public API advertises the
roadmap honestly: ``get_potential("meam")`` raises ``NotImplementedError`` and
constructing the class directly raises a ``ScopeError``.
"""

from __future__ import annotations

from arrayff.core.exceptions import ScopeError

__all__ = ["MEAM", "UF3"]


class _Placeholder:
    name = "placeholder"

    def __init__(self, *args, **kwargs) -> None:
        raise ScopeError(
            f"{type(self).__name__} is declared in the API but not implemented "
            "yet; see the Status table in the README for the roadmap."
        )


class MEAM(_Placeholder):
    """Second nearest neighbour MEAM (planned)."""

    name = "meam"


class UF3(_Placeholder):
    """UF3 spline force field (planned)."""

    name = "uf3"
