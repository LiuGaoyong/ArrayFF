"""Thin wrappers around :mod:`autoray` used by every numerical module.

``arrayff`` talks to arrays exclusively through :func:`do`. The wrapper exists
so that (a) the ``autograd`` module alias is registered exactly once, before
any dispatch happens, and (b) error messages point at arrayff instead of
autoray.
"""

from __future__ import annotations

from typing import Any

import autoray as ar
import numpy as np
from autoray.autoray import register_module_alias

from arrayff.utils.backend import infer_backend

_AUTOGRAD_ALIAS_REGISTERED = False


def _autograd_special(name: str):
    def fn(x: Any) -> Any:
        import autograd.scipy.special as special

        return getattr(special, name)(x)

    return fn


def _torch_special(name: str):
    def fn(x: Any) -> Any:
        import torch

        return getattr(torch.special, name)(x)

    return fn


def register_autograd_alias() -> None:
    """Teach autoray how to dispatch on :mod:`autograd` traced arrays.

    ``autoray`` infers the backend name ``"autograd"`` for HIPS autograd
    ``ArrayBox`` objects.  The module mapping is registered lazily and only
    once; importing arrayff does not import autograd itself.
    """
    global _AUTOGRAD_ALIAS_REGISTERED
    if _AUTOGRAD_ALIAS_REGISTERED:
        return
    register_module_alias("autograd", "autograd.numpy")
    for name in ("erf", "erfc"):
        ar.register_function(
            "autograd", f"scipy.special.{name}", _autograd_special(name)
        )
        ar.register_function(
            "torch", f"scipy.special.{name}", _torch_special(name)
        )
    _AUTOGRAD_ALIAS_REGISTERED = True


def _contains_autograd(value: Any) -> bool:
    """Return whether ``value`` (recursively) contains autograd boxes."""
    if type(value).__module__.split(".")[0] == "autograd":
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_autograd(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_autograd(item) for item in value.values())
    return False


def _is_plain(value: Any) -> bool:
    return isinstance(value, (np.ndarray, int, float, bool, str, type(None)))


def do(fn: str, *args: Any, like: str | None = None, **kwargs: Any) -> Any:
    """Dispatch ``fn`` to the backend of the given arrays.

    Parameters
    ----------
    fn:
        Name of the operation, e.g. ``"sum"`` or ``"linalg.solve"``.
    like:
        Force a backend instead of inferring it from ``args``.
    """
    register_autograd_alias()
    if (
        like is None
        and not all(_is_plain(arg) for arg in args)
        and _contains_autograd(args)
    ):
        # Autograd table/index arrays are plain numpy arrays; force the
        # dispatch backend when the first argument is one of those tables.
        like = "autograd"
    return ar.do(fn, *args, like=like, **kwargs)


def require_same_backend(*arrays: Any) -> str:
    """Return the common backend of ``arrays`` or raise ``TypeError``."""
    return infer_backend(*arrays)


def to_backend(
    array: Any,
    backend: str,
    *,
    dtype: Any = None,
    device: Any = None,
) -> Any:
    """Convert ``array`` to ``backend`` while preserving autograd state.

    ``dtype`` is applied to floating point inputs only, so integer index
    arrays and boolean masks keep their type.  ``device`` places torch
    tensors / JAX arrays; the numpy backend only accepts ``None``/``"cpu"``.
    """
    register_autograd_alias()
    if backend == "numpy":
        if device not in (None, "cpu"):
            raise ValueError(f"numpy arrays cannot live on {device!r}")
        result = np.asarray(array)
        if dtype is not None and np.issubdtype(result.dtype, np.floating):
            result = result.astype(dtype)
        return result
    if backend == "torch":
        import torch

        if isinstance(array, torch.Tensor):
            result = array
        else:
            # Go through numpy so Python floats keep float64 instead of
            # torch's float32 default (important for scalar parameters).
            result = torch.as_tensor(np.asarray(array))
        if dtype is not None and result.is_floating_point():
            result = result.to(dtype)
        if device is not None:
            result = result.to(device)
        return result
    if backend == "jax":
        import jax
        import jax.numpy as jnp

        result = jnp.asarray(array)
        if dtype is not None and jnp.issubdtype(result.dtype, jnp.floating):
            result = result.astype(dtype)
        if device is not None:
            result = jax.device_put(result, device)
        return result
    if backend == "autograd":
        import autograd.numpy as anp

        return anp.asarray(array)
    raise ValueError(f"Unknown backend: {backend!r}")


def device_of(array: Any) -> Any:
    """Return the torch device of ``array`` (``None`` for other backends)."""
    if type(array).__module__.split(".")[0] == "torch":
        return array.device
    return None


def to_numpy(array: Any) -> Any:
    """Convert a backend array to ``numpy`` (detaching any autograd graph)."""
    register_autograd_alias()
    if isinstance(array, np.ndarray):
        return array
    backend = ar.infer_backend(array)
    if backend == "torch":
        return array.detach().cpu().numpy()
    if backend == "jax":
        return np.asarray(array)
    if backend == "autograd":
        return np.asarray(getattr(array, "_value", array))
    return np.asarray(array)


def dtype_of(array: Any) -> Any:
    """Return the dtype of ``array`` (untouched, backend object)."""
    dtype = getattr(array, "dtype", None)
    if dtype is None:
        return "float64"
    return dtype
