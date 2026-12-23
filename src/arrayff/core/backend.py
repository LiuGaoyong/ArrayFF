"""Array backend detection and policy helpers.

Arrayff never branches on the backend inside numerical kernels: the backend
is inferred from the arrays themselves and :func:`arrayff.core.dispatch.do`
dispatches accordingly (through ``autoray`` when it is installed).
This module only collects the few places where a policy decision is needed
(e.g. which engine provides autodiff for ``numpy`` arrays).
"""

from __future__ import annotations

from typing import Any

from arrayff.core.optional import is_available

try:
    import autoray as ar
except ImportError:  # optional: NumPy/autograd work without it
    ar = None

__all__ = [
    "AD_BACKENDS",
    "ARRAY_BACKENDS",
    "AUTO_BACKENDS",
    "NUMPY_AD_BACKEND",
    "available_backends",
    "backend_name",
    "default_dtype",
    "infer_backend",
    "is_available",
    "resolve_ad_backend",
    "resolve_backend",
]

#: Backends whose arrays can flow through the kernels.
ARRAY_BACKENDS = ("numpy", "torch", "jax", "autograd")

#: Accepted ``backend=`` arguments on potentials (including ``"auto"``).
AUTO_BACKENDS = ("auto",) + ARRAY_BACKENDS

#: Backends that provide native automatic differentiation.
AD_BACKENDS = ("torch", "jax", "autograd")

#: Backend used to differentiate plain ``numpy`` inputs.
NUMPY_AD_BACKEND = "autograd"

_MODULE_BACKENDS = {"jaxlib": "jax"}


def backend_name(array: Any) -> str:
    """Return the backend name of a single object (``"builtins"`` for
    Python scalars), using autoray when available."""
    if ar is not None:
        return ar.infer_backend(array)
    module = type(array).__module__.split(".")[0]
    return _MODULE_BACKENDS.get(module, module)


def infer_backend(*arrays: Any) -> str:
    """Return the single backend shared by ``arrays``.

    ``None`` entries are ignored so that optional arguments can be passed
    straight through. Python scalars (``int``/``float``) are ignored too:
    they are weak values that any backend accepts.
    """
    names: set[str] = set()
    for array in arrays:
        if array is None:
            continue
        name = backend_name(array)
        if name in ("builtins", "dask"):  # pragma: no cover - defensive
            continue
        names.add(name)
    if not names:
        raise TypeError(
            "Cannot infer an array backend from the given arguments; "
            "pass at least one array."
        )
    if len(names) > 1:
        raise TypeError(
            "Mixed array backends are not supported: "
            f"{sorted(names)}. Convert the inputs to one backend first."
        )
    return names.pop()


def resolve_backend(
    backend: str,
    *,
    device: Any = None,
    jit: bool | None = None,
    auto_jit: bool = True,
) -> tuple[str, bool]:
    """Resolve ``backend`` (including ``"auto"``) and effective ``jit`` flag.

    When ``backend == "auto"``:
    - If a PyTorch accelerator ``device`` (``cuda`` / ``mps``) is requested
      and ``torch`` is installed, selects ``"torch"``.
    - Otherwise prefers ``"jax"`` (enabling 64-bit floats) > ``"torch"`` >
      ``"numpy"``.
    - When ``jit is None`` and the resolved backend supports compilation
      (``"jax"`` or ``"torch"``), enables ``jit`` if ``auto_jit`` is True.

    When ``backend`` is specified explicitly, ``jit`` defaults to ``False``.
    """
    if backend != "auto":
        if backend not in ARRAY_BACKENDS:
            raise ValueError(
                f"Unknown backend: {backend!r}; choose from {AUTO_BACKENDS}"
            )
        if backend == "jax" and is_available("jax"):
            from arrayff.core.jit import enable_x64

            enable_x64()
        return backend, (False if jit is None else bool(jit))

    if ar is None:
        return "numpy", False

    dev_str = "" if device is None else str(device).lower()
    if dev_str.startswith(("cuda", "mps")) and is_available("torch"):
        return "torch", (auto_jit if jit is None else bool(jit))
    if is_available("jax"):
        from arrayff.core.jit import enable_x64

        enable_x64()
        return "jax", (auto_jit if jit is None else bool(jit))
    if is_available("torch"):
        return "torch", (auto_jit if jit is None else bool(jit))
    return "numpy", False


def resolve_ad_backend(*primals: Any) -> str:
    """Return the backend used to differentiate the given primals.

    Plain ``numpy`` arrays are differentiated with :mod:`autograd`, which is
    the designated NumPy automatic differentiation engine.
    """
    backend = infer_backend(*primals)
    if backend == "numpy":
        return NUMPY_AD_BACKEND
    return backend


def default_dtype(backend: str) -> Any:
    """Return the default floating point dtype for ``backend``."""
    if backend == "numpy":
        import numpy as np

        return np.dtype("float64")
    if backend == "torch":
        import torch

        return torch.float64
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.float64
    if backend == "autograd":
        import numpy as np

        return np.dtype("float64")
    raise ValueError(f"Unknown backend: {backend!r}")


def available_backends() -> tuple[str, ...]:
    """Return the array backends usable in the current environment."""
    names = ["numpy"]
    if is_available("torch"):
        names.append("torch")
    if is_available("jax"):
        names.append("jax")
    if is_available("autograd"):
        names.append("autograd")
    return tuple(names)
