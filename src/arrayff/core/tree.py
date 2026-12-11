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
        return (
            "ndarray",
            value.shape,
            _dtype_name(value.dtype),
            value.tobytes(),
        )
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
    #: Hashable form of ``node``, built by :func:`flatten` in the same walk.
    hashed: Any = dc.field(default=None, compare=False)

    @property
    def key(self) -> Any:
        if self.hashed is not None:
            return self.hashed
        return _hashable(self.node)

    def unflatten(self, leaves: tuple[Any, ...] | list[Any]) -> Any:
        iterator = iter(leaves)
        return _build(self.node, iterator)


_LEAF = ("leaf",)
_NONE = ("none",)
#: ``(name, static)`` of the fields of every dataclass seen so far.
_FIELDS: dict[type, tuple[tuple[str, bool], ...]] = {}


def _fields(cls: type) -> tuple[tuple[str, bool], ...]:
    fields = _FIELDS.get(cls)
    if fields is None:
        fields = tuple(
            (field.name, bool(field.metadata.get("static")))
            for field in dc.fields(cls)
        )
        _FIELDS[cls] = fields
    return fields


def _walk(value: Any, leaves: list[Any]) -> tuple[tuple, Any]:
    """Return ``(node, hashable node)`` of ``value``; collect its leaves."""
    if value is None:
        return _NONE, _NONE
    cls = type(value)
    if dc.is_dataclass(value) and not isinstance(value, type):
        parts, hashed = [], []
        for name, static in _fields(cls):
            item = getattr(value, name)
            if static:
                parts.append((name, ("static", item)))
                hashed.append((name, ("static", _hashable(item))))
            else:
                node, key = _walk(item, leaves)
                parts.append((name, node))
                hashed.append((name, key))
        return ("dataclass", cls, tuple(parts)), (
            "dataclass",
            cls,
            tuple(hashed),
        )
    if isinstance(value, dict):
        keys = tuple(sorted(value))
        children = [_walk(value[k], leaves) for k in keys]
        return (
            ("dict", keys, tuple(c[0] for c in children)),
            ("dict", keys, tuple(c[1] for c in children)),
        )
    if isinstance(value, (tuple, list)) and not hasattr(value, "_fields"):
        children = [_walk(v, leaves) for v in value]
        return (
            ("seq", cls, tuple(c[0] for c in children)),
            ("seq", cls, tuple(c[1] for c in children)),
        )
    if _is_leaf(value):
        leaves.append(value)
        return _LEAF, _LEAF
    return ("static", value), ("static", _hashable(value))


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
    node, hashed = _walk(value, leaves)
    return leaves, TreeDef(node, len(leaves), hashed)


#: ``str(dtype)`` is slow for numpy dtypes; dtypes are few and hashable.
_DTYPE_NAMES: dict[Any, str] = {}


def _dtype_name(dtype: Any) -> str:
    try:
        name = _DTYPE_NAMES.get(dtype)
    except TypeError:  # pragma: no cover - unhashable dtype object
        return str(dtype)
    if name is None:
        name = _DTYPE_NAMES[dtype] = str(dtype)
    return name


def signature(leaves: list[Any] | tuple[Any, ...]) -> tuple:
    """Shape/dtype key of ``leaves`` without copying device data to host."""
    return tuple(
        (
            tuple(getattr(a, "shape", ())),
            _dtype_name(getattr(a, "dtype", type(a))),
        )
        for a in leaves
    )


def map_leaves(fn: Callable[[Any], Any], value: Any) -> Any:
    """Apply ``fn`` to every leaf of ``value``."""
    leaves, treedef = flatten(value)
    return treedef.unflatten([fn(leaf) for leaf in leaves])
