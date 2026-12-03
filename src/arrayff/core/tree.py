"""Minimal pytree flattening for compiled kernels.

Compiled functions (``jax.jit``, ``torch.jit.trace``) only accept flat tuples
of arrays.  :func:`flatten` walks dataclasses, dicts, tuples and lists and
returns their array leaves together with a :class:`TreeDef` that rebuilds the
original structure from (traced) leaves.  Dataclass fields declared with
``field(metadata={"static": True})`` and non-numeric values are treated as
static: they are stored in the tree definition and enter the cache key.
"""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = ["TreeDef", "flatten", "signature", "static_field"]


def static_field(**kwargs: Any) -> Any:
    """``dataclasses.field`` marked as static (not a kernel input)."""
    metadata = dict(kwargs.pop("metadata", {}) or {})
    metadata["static"] = True
    return dc.field(metadata=metadata, **kwargs)


def _is_leaf(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float, np.ndarray, np.generic)):
        return True
    return hasattr(value, "shape") and hasattr(value, "dtype")


def _hashable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, str(value.dtype), value.tobytes())
    if isinstance(value, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    try:
        hash(value)
    except TypeError:
        return ("id", id(value))
    return value


@dc.dataclass(frozen=True)
class TreeDef:
    """Structure of a flattened object; ``key`` is hashable."""

    node: tuple
    n_leaves: int

    @property
    def key(self) -> Any:
        return _hashable(self.node)

    def unflatten(self, leaves: tuple[Any, ...] | list[Any]) -> Any:
        iterator = iter(leaves)
        return _build(self.node, iterator)


def _walk(value: Any, leaves: list[Any]) -> tuple:
    if value is None:
        return ("none",)
    if dc.is_dataclass(value) and not isinstance(value, type):
        parts = []
        for field in dc.fields(value):
            item = getattr(value, field.name)
            if field.metadata.get("static"):
                parts.append((field.name, ("static", item)))
            else:
                parts.append((field.name, _walk(item, leaves)))
        return ("dataclass", type(value), tuple(parts))
    if isinstance(value, dict):
        keys = tuple(sorted(value))
        return ("dict", keys, tuple(_walk(value[k], leaves) for k in keys))
    if isinstance(value, (tuple, list)) and not hasattr(value, "_fields"):
        return ("seq", type(value), tuple(_walk(v, leaves) for v in value))
    if _is_leaf(value):
        leaves.append(value)
        return ("leaf",)
    return ("static", value)


def _build(node: tuple, leaves: Any) -> Any:
    kind = node[0]
    if kind == "none":
        return None
    if kind == "leaf":
        return next(leaves)
    if kind == "static":
        return node[1]
    if kind == "dict":
        return {k: _build(child, leaves) for k, child in zip(node[1], node[2])}
    if kind == "seq":
        return node[1](_build(child, leaves) for child in node[2])
    cls, parts = node[1], node[2]
    return cls(**{name: _build(child, leaves) for name, child in parts})


def flatten(value: Any) -> tuple[list[Any], TreeDef]:
    """Return ``(leaves, treedef)`` of ``value``."""
    leaves: list[Any] = []
    node = _walk(value, leaves)
    return leaves, TreeDef(node, len(leaves))


def signature(leaves: list[Any] | tuple[Any, ...]) -> tuple:
    """Shape/dtype key of ``leaves`` without copying device data to host."""
    return tuple(
        (tuple(getattr(a, "shape", ())), str(getattr(a, "dtype", type(a))))
        for a in leaves
    )


def map_leaves(fn: Callable[[Any], Any], value: Any) -> Any:
    """Apply ``fn`` to every leaf of ``value``."""
    leaves, treedef = flatten(value)
    return treedef.unflatten([fn(leaf) for leaf in leaves])
