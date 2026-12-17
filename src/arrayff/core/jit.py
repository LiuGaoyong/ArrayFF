"""Compilation helpers.

Automatic compilation is opt-in and always applied to *array level*
functions: :class:`ase.Atoms` never enters a compiled function because its
contents are Python objects that JAX cannot trace.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

#: Marker stored in a :class:`KernelCache` for keys whose compilation failed.
FAILED = object()


class KernelCache:
    """Small LRU cache of compiled kernels.

    Neighbour-table shapes change whenever the table is rebuilt, so an
    unbounded cache keyed on shapes grows without limit during MD.
    """

    def __init__(self, maxsize: int = 8) -> None:
        self.maxsize = int(maxsize)
        self._data: OrderedDict[tuple, Any] = OrderedDict()

    def get(self, key: tuple) -> Any:
        value = self._data.get(key)
        if value is not None:
            self._data.move_to_end(key)
        return value

    def __setitem__(self, key: tuple, value: Any) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: tuple) -> bool:
        return key in self._data

    def clear(self) -> None:
        self._data.clear()

    def failed(self) -> bool:
        """Whether any cached kernel fell back after a failed compilation."""
        return any(value is FAILED for value in self._data.values())

    def __deepcopy__(self, memo: dict[int, Any]) -> KernelCache:
        return KernelCache(self.maxsize)


def jit(
    fn: Callable[..., Any] | None = None,
    *,
    backend: str | None = None,
    compiler_opts: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """Compile ``fn`` with the backend compiler.

    ``backend="jax"`` uses ``jax.jit``; torch uses ``torch.jit.trace`` via
    autoray.  Functions written with :func:`arrayff.core.dispatch.do` can be
    traced; functions that also call backend AD transforms cannot (except
    JAX).

    Only functions written with :func:`arrayff.core.dispatch.do` are traced,
    so kernels must not call backend specific functions directly.
    """
    return _autoray().autojit(fn, backend=backend, compiler_opts=compiler_opts)


def autojit(fn: Callable[..., Any], backend: str) -> Callable[..., Any]:
    """Alias used by :class:`arrayff.models.base.Potential`."""
    return _autoray().autojit(fn, backend=backend)


def _autoray() -> Any:
    from arrayff.core.optional import require

    return require("autoray", extra="torch")


def enable_x64() -> None:
    """Enable 64 bit floats in JAX (off by default)."""
    import jax

    jax.config.update("jax_enable_x64", True)


def x64_enabled() -> bool:
    """Return whether JAX currently uses 64 bit floats."""
    import jax

    return bool(jax.config.read("jax_enable_x64"))
