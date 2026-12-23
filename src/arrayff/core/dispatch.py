"""Backend dispatch used by every numerical module.

``arrayff`` talks to arrays exclusively through :func:`do`.  When
:mod:`autoray` is installed (needed for torch, JAX and ``jit``) the call is
forwarded to ``autoray.do``.  Without it, NumPy and autograd arrays are
dispatched by a small built-in resolver that looks functions up in
``numpy`` / ``autograd.numpy`` (and their ``scipy.special``).
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import numpy as np

from arrayff.core.backend import backend_name, infer_backend
from arrayff.core.exceptions import MissingBackendError

try:
    import autoray as ar
    from autoray.autoray import register_module_alias
except ImportError:  # optional: NumPy/autograd work without it
    ar = None
    register_module_alias = None

_AUTOGRAD_ALIAS_REGISTERED = False

#: Functions registered by arrayff, keyed by ``(backend, name)``.
_FUNCTIONS: dict[tuple[str, str], Any] = {
    ("numpy", "stop_gradient"): lambda x: x,
    ("numpy", "astype"): lambda x, dtype: x.astype(dtype),
    ("autograd", "astype"): lambda x, dtype: x.astype(dtype),
}

_FALLBACK_MODULES = {"numpy": "numpy", "autograd": "autograd.numpy"}
_FALLBACK_SPECIAL = {
    "numpy": "scipy.special",
    "autograd": "autograd.scipy.special",
}


def register_function(backend: str, name: str, fn: Any) -> None:
    """Register ``fn`` as ``name`` for ``backend`` (also with autoray)."""
    _FUNCTIONS[backend, name] = fn
    _DO_CACHE.pop((backend, name), None)
    if backend == "numpy":
        _NUMPY_FUNCS.pop(name, None)
    if backend == "torch":
        _TORCH_FUNCS.pop(name, None)
    if ar is not None:
        ar.register_function(backend, name, fn)


def get_function(backend: str, name: str) -> Any:
    """Return the implementation of ``name`` for ``backend``."""
    fn = _FUNCTIONS.get((backend, name))
    if fn is not None:
        return fn
    if ar is not None:
        return ar.get_lib_fn(backend, name)
    if backend not in _FALLBACK_MODULES:
        raise MissingBackendError(
            f"autoray is required for the {backend!r} backend; install it "
            f"with `pip install arrayff[{backend}]` (or `pip install autoray`)"
        )
    if name.startswith("scipy.special."):
        module = _FALLBACK_SPECIAL[backend]
        attr = name.removeprefix("scipy.special.")
    else:
        module, _, attr = (_FALLBACK_MODULES[backend] + "." + name).rpartition(
            "."
        )
    fn = getattr(importlib.import_module(module), attr)
    _FUNCTIONS[backend, name] = fn
    return fn


def _dispatch_backend(args: tuple[Any, ...], like: Any) -> str:
    """Backend chosen by :func:`do` when autoray is not installed."""
    if isinstance(like, str):
        return like
    if like is not None:
        candidates: tuple[Any, ...] = (like,)
    else:
        candidates = args
    for arg in candidates:
        if isinstance(arg, (list, tuple)) and arg:
            arg = arg[0]
        if isinstance(arg, (str, int, float, bool, type(None), tuple, list)):
            continue
        name = backend_name(arg)
        if name != "builtins":
            return name
    return "numpy"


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


def _torch_reduction(torch_name: str):
    def factory() -> Any:
        import torch

        reduce = getattr(torch, torch_name)

        def fn(
            a: Any, axis: Any = None, keepdims: bool = False, **kw: Any
        ) -> Any:
            if axis is None:
                if not keepdims:
                    return reduce(a, **kw)
                axis = tuple(range(a.ndim))
            return reduce(a, dim=axis, keepdim=keepdims, **kw)

        return fn

    return factory


def _torch_concatenate_factory() -> Any:
    import torch

    cat = torch.cat

    def fn(arrays: Any, axis: int = 0) -> Any:
        return cat(arrays, dim=axis)

    return fn


def _torch_stack_factory() -> Any:
    import torch

    stack = torch.stack

    def fn(arrays: Any, axis: int = 0) -> Any:
        return stack(arrays, dim=axis)

    return fn


def _torch_clip_factory() -> Any:
    import torch

    clamp = torch.clamp

    def fn(a: Any, a_min: Any = None, a_max: Any = None) -> Any:
        return clamp(a, a_min, a_max)

    return fn


def _torch_searchsorted_factory() -> Any:
    import torch

    search = torch.searchsorted

    def fn(a: Any, v: Any, side: str = "left") -> Any:
        return search(a.contiguous(), v.contiguous(), right=(side == "right"))

    return fn


#: NumPy-signature torch functions for the :func:`do` fast path.  autoray
#: adapts these names with an ``OrderedDict`` argument translator that
#: ``torch.compile`` mis-traces on torch 2.13 (the tensor is bound to the
#: wrong parameter), so the fast path calls torch directly instead.  The
#: reductions are those whose torch versions take a tuple ``dim`` like
#: NumPy's ``axis``.
_TORCH_NATIVE: dict[str, Any] = {
    "sum": _torch_reduction("sum"),
    "max": _torch_reduction("amax"),
    "min": _torch_reduction("amin"),
    "concatenate": _torch_concatenate_factory,
    "stack": _torch_stack_factory,
    "clip": _torch_clip_factory,
    "searchsorted": _torch_searchsorted_factory,
}


def _torch_impl(name: str) -> Any:
    """Implementation of ``name`` for the torch fast path of :func:`do`."""
    if ("torch", name) not in _FUNCTIONS and name in _TORCH_NATIVE:
        return _TORCH_NATIVE[name]()
    register_autograd_alias()  # torch scipy.special names
    return get_function("torch", name)


def register_autograd_alias() -> None:
    """Teach the dispatcher about :mod:`autograd` traced arrays.

    The backend name ``"autograd"`` is used for HIPS autograd ``ArrayBox``
    objects.  The mappings are registered lazily and only once; importing
    arrayff does not import autograd (or torch) itself.
    """
    global _AUTOGRAD_ALIAS_REGISTERED
    if _AUTOGRAD_ALIAS_REGISTERED:
        return
    _AUTOGRAD_ALIAS_REGISTERED = True
    if register_module_alias is not None:
        register_module_alias("autograd", "autograd.numpy")
    for name in ("erf", "erfc"):
        register_function(
            "autograd", f"scipy.special.{name}", _autograd_special(name)
        )
        register_function(
            "torch", f"scipy.special.{name}", _torch_special(name)
        )


def _contains_autograd(value: Any) -> bool:
    """Return whether ``value`` (recursively) contains autograd boxes."""
    if type(value).__module__.split(".")[0] == "autograd":
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_autograd(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_autograd(item) for item in value.values())
    return False


_PLAIN_TYPES = (
    np.ndarray,
    np.generic,
    np.dtype,
    int,
    float,
    bool,
    str,
    type(None),
)
_LIKE_CREATION = frozenset({"zeros", "ones", "empty", "full", "eye"})


def _is_plain(value: Any) -> bool:
    if isinstance(value, _PLAIN_TYPES):
        return True
    if type(value) in (list, tuple):
        return all(isinstance(item, _PLAIN_TYPES) for item in value)
    return False


#: ``(backend, name) -> implementation``.  Cleared when a function is
#: registered, so a lookup happens once per operation instead of on every call.
_DO_CACHE: dict[tuple[str, str], Any] = {}
#: ``name -> implementation`` for the numpy fast path of :func:`do`.
_NUMPY_FUNCS: dict[str, Any] = {}
#: ``name -> implementation`` for the torch fast path of :func:`do`.
_TORCH_FUNCS: dict[str, Any] = {}
_TORCH_TENSOR: Any = None


def _torch_tensor() -> Any:
    """``torch.Tensor`` once torch has been imported, else ``None``.

    arrayff never imports torch itself; without it no tensor can exist.
    """
    global _TORCH_TENSOR
    if _TORCH_TENSOR is None:
        torch = sys.modules.get("torch")
        if torch is None or not hasattr(torch, "Tensor"):
            return None
        _TORCH_TENSOR = torch.Tensor
    return _TORCH_TENSOR


def do(fn: str, *args: Any, like: Any = None, **kwargs: Any) -> Any:
    """Dispatch ``fn`` to the backend of the given arrays.

    Parameters
    ----------
    fn:
        Name of the operation, e.g. ``"sum"`` or ``"linalg.solve"``.
    like:
        Force a backend instead of inferring it from ``args``.
    """
    if like is None and args:
        first = args[0]
        kw_plain = (not kwargs) or all(_is_plain(v) for v in kwargs.values())
        if type(first) is np.ndarray and len(args) == 1 and kw_plain:
            impl = _NUMPY_FUNCS.get(fn)
            if impl is None:
                register_autograd_alias()
                impl = get_function("numpy", fn)
                _NUMPY_FUNCS[fn] = impl
            return impl(first, **kwargs)
        if type(first) is str and len(args) > 1:
            first = args[1]
        elif type(first) in (list, tuple) and first:
            first = first[0]
        if type(first) is np.ndarray and kw_plain:
            plain = True
            for arg in args:
                if not _is_plain(arg):
                    plain = False
                    break
            if plain:
                # NumPy fast path: kernels issue hundreds of small calls per
                # evaluation, and autoray's inference plus the autograd probe
                # cost more than the operation itself on small arrays.
                impl = _NUMPY_FUNCS.get(fn)
                if impl is None:
                    register_autograd_alias()
                    impl = get_function("numpy", fn)
                    _NUMPY_FUNCS[fn] = impl
                return impl(*args, **kwargs)
        tensor = _torch_tensor()
        if tensor is not None and isinstance(first, tensor):
            # Torch fast path.  Besides skipping autoray's inference, it
            # keeps ``torch.compile`` from breaking the graph inside
            # ``do``: string operations in the backend probes cannot be
            # traced, and every break became a separately guarded frame.
            impl = _TORCH_FUNCS.get(fn)
            if impl is None:
                impl = _torch_impl(fn)
                _TORCH_FUNCS[fn] = impl
            return impl(*args, **kwargs)
    elif like is not None and fn == "arange":
        if (
            type(like) is np.ndarray
            and all(_is_plain(a) for a in args)
            and ((not kwargs) or all(_is_plain(v) for v in kwargs.values()))
        ):
            impl = _DO_CACHE.get(("numpy", fn))
            if impl is None:
                register_autograd_alias()
                impl = get_function("numpy", fn)
                _DO_CACHE["numpy", fn] = impl
            return impl(*args, **kwargs)
        tensor = _torch_tensor()
        if tensor is not None and isinstance(like, tensor):
            impl = _TORCH_FUNCS.get(fn)
            if impl is None:
                impl = _torch_impl(fn)
                _TORCH_FUNCS[fn] = impl
            kw = dict(kwargs)
            kw.setdefault("device", like.device)
            return impl(*args, **kw)
    elif like is not None and fn in _LIKE_CREATION:
        if (
            type(like) is np.ndarray
            and all(_is_plain(a) for a in args)
            and ((not kwargs) or all(_is_plain(v) for v in kwargs.values()))
        ):
            impl = _DO_CACHE.get(("numpy", fn))
            if impl is None:
                register_autograd_alias()
                impl = get_function("numpy", fn)
                _DO_CACHE["numpy", fn] = impl
            if "dtype" not in kwargs:
                return impl(*args, dtype=like.dtype, **kwargs)
            return impl(*args, **kwargs)
        tensor = _torch_tensor()
        if tensor is not None and isinstance(like, tensor):
            impl = _TORCH_FUNCS.get(fn)
            if impl is None:
                impl = _torch_impl(fn)
                _TORCH_FUNCS[fn] = impl
            if "dtype" not in kwargs and "device" not in kwargs:
                return impl(
                    *args, dtype=like.dtype, device=like.device, **kwargs
                )
            kw = dict(kwargs)
            kw.setdefault("dtype", like.dtype)
            kw.setdefault("device", like.device)
            return impl(*args, **kw)
    register_autograd_alias()
    if (
        like is None
        and (
            (
                not all(_is_plain(arg) for arg in args)
                and _contains_autograd(args)
            )
            or (
                kwargs
                and not all(_is_plain(v) for v in kwargs.values())
                and _contains_autograd(tuple(kwargs.values()))
            )
        )
    ):
        # Autograd table/index arrays are plain numpy arrays; force the
        # dispatch backend when the first argument is one of those tables.
        like = "autograd"
    elif (
        like is not None
        and type(like) is np.ndarray
        and (
            _contains_autograd(args)
            or (kwargs and _contains_autograd(tuple(kwargs.values())))
        )
    ):
        if fn in _LIKE_CREATION and "dtype" not in kwargs:
            kwargs = {**kwargs, "dtype": like.dtype}
        like = "autograd"
    if ar is not None:
        # Let autoray's own ``do`` handle dispatch: for creation functions
        # (``ones``/``zeros``/``eye``/...) it copies dtype and device from
        # a non-string ``like`` array, which a raw cached implementation
        # would silently ignore (e.g. always returning float32 on torch).
        return ar.do(fn, *args, like=like, **kwargs)
    # No autoray: resolve + cache the implementation ourselves. This path
    # only ever sees the numpy/autograd backends (see get_function), so
    # there is no dtype/device-from-``like`` behavior to preserve.
    backend = like if isinstance(like, str) else _dispatch_backend(args, like)
    impl = _DO_CACHE.get((backend, fn))
    if impl is None:
        impl = get_function(backend, fn)
        _DO_CACHE[backend, fn] = impl
    return impl(*args, **kwargs)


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
            target_dtype = dtype
            if not isinstance(dtype, torch.dtype):
                name = np.dtype(dtype).name
                target_dtype = getattr(torch, name, None)
                if not isinstance(target_dtype, torch.dtype):
                    raise TypeError(
                        f"Unsupported torch floating dtype: {dtype!r}"
                    )
            result = result.to(target_dtype)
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
            target = (
                jax.devices(device)[0] if isinstance(device, str) else device
            )
            result = jax.device_put(result, target)
        return result
    if backend == "autograd":
        if device not in (None, "cpu"):
            raise ValueError(f"autograd arrays cannot live on {device!r}")
        import autograd.numpy as anp

        result = anp.asarray(array)  # type: ignore
        if dtype is not None and np.issubdtype(
            np.asarray(result).dtype, np.floating
        ):
            result = result.astype(dtype)
        return result
    raise ValueError(f"Unknown backend: {backend!r}")


def device_of(array: Any) -> Any:
    """Return the torch device of ``array`` (``None`` for other backends)."""
    if type(array).__module__.split(".")[0] == "torch":
        return array.device
    return None


def _numpy_segment_sum(
    data: np.ndarray,
    segment_ids: np.ndarray,
    num_segments: int,
) -> np.ndarray:
    data = np.asarray(data)
    segment_ids = np.asarray(segment_ids)
    if data.dtype.kind != "f" or len(data) == 0 or num_segments == 0:
        out = np.zeros((num_segments,) + data.shape[1:], dtype=data.dtype)
        if len(data) > 0:
            if int(segment_ids.min()) < 0:
                raise ValueError("segment_ids must be non-negative")
            np.add.at(out, segment_ids, data)
        return out
    flat = data.reshape(len(data), -1)
    if flat.shape[1] == 1:
        out = np.bincount(
            segment_ids, weights=flat[:, 0], minlength=num_segments
        )
    else:
        # Sorted segment_ids (e.g. neighbor-list source indices) can be
        # reduced across all columns in one C pass via ``np.add.reduceat``,
        # avoiding the ``(E, C)`` transpose copy and per-column bincount loop.
        n_rows = len(segment_ids)
        probe = min(n_rows, 32)
        if (
            n_rows >= 256
            and segment_ids[0] <= segment_ids[-1]
            and np.all(segment_ids[: probe - 1] <= segment_ids[1:probe])
            and np.all(segment_ids[:-1] <= segment_ids[1:])
        ):
            counts = np.bincount(segment_ids, minlength=num_segments)
            nonzero = counts > 0
            if np.all(nonzero):
                starts = np.empty(num_segments, dtype=np.intp)
                starts[0] = 0
                np.cumsum(counts[:-1], out=starts[1:])
                out = np.add.reduceat(flat, starts, axis=0)
            else:
                nz_counts = counts[nonzero]
                starts = np.empty(len(nz_counts), dtype=np.intp)
                starts[0] = 0
                np.cumsum(nz_counts[:-1], out=starts[1:])
                out = np.zeros((num_segments, flat.shape[1]), dtype=data.dtype)
                if len(starts) > 0:
                    out[nonzero] = np.add.reduceat(flat, starts, axis=0)
        else:
            # Contiguous columns: bincount on a strided view copies each one.
            columns = np.ascontiguousarray(flat.T)
            out = np.empty((flat.shape[1], num_segments))
            for k, column in enumerate(columns):
                out[k] = np.bincount(
                    segment_ids, weights=column, minlength=num_segments
                )
            out = out.T
    return out.reshape((num_segments,) + data.shape[1:]).astype(
        data.dtype, copy=False
    )


_AUTOGRAD_SEGMENT_SUM: Any = None
_AUTOGRAD_GATHER_VJP = False


def _register_autograd_gather_vjp() -> None:
    """Replace autograd's ``x[idx]`` backward by :func:`_numpy_segment_sum`.

    autograd scatters the gradient of an integer gather with ``np.add.at``,
    which is an order of magnitude slower than ``bincount``.  Gathers along
    the first axis with a 1-D integer index take the fast route; any other
    index keeps autograd's own ``untake``.  Registered once, process wide.
    """
    global _AUTOGRAD_GATHER_VJP
    if _AUTOGRAD_GATHER_VJP:
        return
    _AUTOGRAD_GATHER_VJP = True
    from autograd.core import primitive_vjps
    from autograd.extend import SparseObject, defvjp, vspace
    from autograd.numpy.numpy_boxes import ArrayBox
    from autograd.numpy.numpy_vjps import untake

    getitem = ArrayBox.__getitem__
    if getitem not in primitive_vjps:  # unexpected autograd layout
        return

    def gather_vjp(ans: Any, array: Any, index: Any) -> Any:
        space = vspace(array)
        fast = (
            isinstance(index, np.ndarray)
            and index.ndim == 1
            and index.dtype.kind in "iu"
            and np.dtype(space.dtype).kind == "f"
            and len(space.shape) >= 1
            and (index.size == 0 or int(index.min()) >= 0)
        )
        if not fast:
            return lambda g: untake(g, index, space)
        rows = int(space.shape[0])

        def vjp(g: Any) -> Any:
            if type(g) is not np.ndarray:
                # A traced cotangent (grad of grad): keep autograd's own
                # differentiable scatter.
                return untake(g, index, space)

            def add(target: np.ndarray) -> np.ndarray:
                target += _numpy_segment_sum(np.asarray(g), index, rows)
                return target

            return SparseObject(space, add)

        return vjp

    defvjp(getitem, gather_vjp)


def _autograd_segment_sum(
    data: Any, segment_ids: np.ndarray, num_segments: int
) -> Any:
    global _AUTOGRAD_SEGMENT_SUM
    _register_autograd_gather_vjp()
    if _AUTOGRAD_SEGMENT_SUM is None:
        from autograd.extend import defvjp, primitive

        @primitive
        def segment_sum_primitive(data, segment_ids, num_segments):
            return _numpy_segment_sum(data, segment_ids, num_segments)

        defvjp(
            segment_sum_primitive,
            lambda ans, data, segment_ids, num_segments: (
                lambda g: g[segment_ids]
            ),
        )
        _AUTOGRAD_SEGMENT_SUM = segment_sum_primitive
    return _AUTOGRAD_SEGMENT_SUM(data, segment_ids, num_segments)


def segment_sum(data: Any, segment_ids: Any, num_segments: int) -> Any:
    """Sum the rows of ``data`` into ``num_segments`` bins.

    ``out[s] = sum(data[i] for i where segment_ids[i] == s)``; differentiable
    with respect to ``data`` on every backend.
    """
    if type(data) is np.ndarray and type(segment_ids) is np.ndarray:
        return _numpy_segment_sum(data, segment_ids, num_segments)
    tensor = _torch_tensor()
    if tensor is not None and isinstance(data, tensor):
        if (
            isinstance(segment_ids, tensor)
            and segment_ids.device == data.device
        ):
            ids = segment_ids
        else:
            torch = sys.modules["torch"]
            ids = torch.as_tensor(segment_ids, device=data.device)
        data_t: Any = data
        out = data_t.new_zeros((num_segments,) + tuple(data_t.shape[1:]))
        torch = sys.modules["torch"]
        compiler = getattr(torch, "compiler", None)
        if (
            not torch.jit.is_tracing()
            and not (compiler is not None and compiler.is_compiling())
            and not torch._C._functorch.is_functorch_wrapped_tensor(data_t)
        ):
            return out.index_add_(0, ids, data_t)
        return out.index_add(0, ids, data_t)
    register_autograd_alias()
    backend = backend_name(data)
    if backend == "torch":
        import torch

        data_t = data
        ids = torch.as_tensor(segment_ids, device=data_t.device)
        out = data_t.new_zeros((num_segments,) + tuple(data_t.shape[1:]))
        return out.index_add(0, ids, data_t)
    if backend == "jax":
        import jax

        return jax.ops.segment_sum(data, segment_ids, num_segments)
    ids = np.asarray(to_numpy(segment_ids))
    if backend == "autograd":
        return _autograd_segment_sum(data, ids, num_segments)
    return _numpy_segment_sum(np.asarray(data), ids, num_segments)


def active_indices(mask: Any, *, keep_empty: bool = False) -> Any | None:
    """Flat indices of True entries on eager NumPy or eager PyTorch.

    Returns ``None`` under JAX, autograd, ``torch.func``, ``torch.jit.trace``,
    or ``torch.compile`` so traced kernels preserve static shapes.  When
    ``keep_empty`` is False (default), also returns ``None`` on an empty
    PyTorch mask while autograd is enabled so callers with an empty-return
    fast path do not drop downstream ``nn.Parameter`` tensors from the graph.
    """
    if type(mask) is np.ndarray:
        ag_tracer = sys.modules.get("autograd.tracer")
        if ag_tracer is not None and ag_tracer.trace_stack.top >= 0:
            return None
        return np.flatnonzero(mask)
    tensor = _torch_tensor()
    if tensor is not None and isinstance(mask, tensor):
        torch = sys.modules["torch"]
        if torch.jit.is_tracing():
            return None
        compiler = getattr(torch, "compiler", None)
        if compiler is not None and compiler.is_compiling():
            return None
        if torch._C._functorch.is_functorch_wrapped_tensor(mask):
            return None
        idx = torch.nonzero(mask.reshape(-1), as_tuple=True)[0]
        if not keep_empty and idx.numel() == 0 and torch.is_grad_enabled():
            return None
        return idx
    return None


def to_numpy(array: Any) -> Any:
    """Convert a backend array to ``numpy`` (detaching any autograd graph)."""
    register_autograd_alias()
    if isinstance(array, np.ndarray):
        return array
    backend = backend_name(array)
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
