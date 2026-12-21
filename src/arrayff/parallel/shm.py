"""Domain-agnostic POSIX shared-memory array bundle transport."""

from __future__ import annotations

import dataclasses as dc
from collections import OrderedDict
from collections.abc import Mapping
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from types import TracebackType
from typing import Any

import numpy as np

__all__ = [
    "SharedArrayBundle",
    "SharedArrayRef",
    "clear_shared_array_cache",
    "resolve_shared_arrays",
]

_ALIGN = 8
_DRIVER_OWNED_SHM: set[str] = set()
_WORKER_CACHE: OrderedDict[
    str, tuple[dict[str, np.ndarray], dict[str, Any]]
] = OrderedDict()


def _align_up(offset: int) -> int:
    return (offset + (_ALIGN - 1)) & ~(_ALIGN - 1)


@dc.dataclass(frozen=True)
class SharedArrayRef:
    """Lightweight picklable descriptor for a :class:`SharedArrayBundle`."""

    shm_name: str
    specs: tuple[tuple[str, tuple[int, ...], str, int, int], ...]
    meta: dict[str, Any]


class SharedArrayBundle:
    """Pack multiple NumPy arrays and metadata into one POSIX SharedMemory.

    The driver owns the underlying :class:`SharedMemory` segment and unlinks it
    on :meth:`close` or context exit. Workers open it read-only via
    :func:`resolve_shared_arrays`, unregister it from ``resource_tracker`` to
    prevent premature unlinking or leaked-segment warnings, copy arrays out,
    and close their handle immediately.
    """

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        contig: list[tuple[str, np.ndarray]] = []
        specs: list[tuple[str, tuple[int, ...], str, int, int]] = []
        offset = 0
        for name, arr in arrays.items():
            c_arr = np.ascontiguousarray(arr)
            nbytes = int(c_arr.nbytes)
            specs.append(
                (str(name), tuple(c_arr.shape), c_arr.dtype.str, offset, nbytes)
            )
            contig.append((str(name), c_arr))
            offset = _align_up(offset + nbytes)
        total_size = max(1, offset)
        self._shm: SharedMemory | None = SharedMemory(
            create=True, size=total_size
        )
        _DRIVER_OWNED_SHM.add(self._shm.name)
        assert self._shm.buf is not None
        mv = memoryview(self._shm.buf)
        try:
            for (_, c_arr), (_, _, _, off, nbytes) in zip(
                contig, specs, strict=True
            ):
                if nbytes > 0:
                    mv[off : off + nbytes] = c_arr.view(np.uint8).ravel()
        finally:
            mv.release()
        self._ref = SharedArrayRef(
            shm_name=self._shm.name,
            specs=tuple(specs),
            meta=dict(meta or {}),
        )

    @property
    def ref(self) -> SharedArrayRef:
        """Picklable reference sent to worker processes."""
        return self._ref

    def close(self) -> None:
        """Close and unlink the owned shared-memory segment."""
        shm = self._shm
        if shm is None:
            return
        self._shm = None
        _DRIVER_OWNED_SHM.discard(shm.name)
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> SharedArrayBundle:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _unregister_shm(shm: SharedMemory) -> None:
    """Prevent worker resource_tracker from unlinking driver-owned segments."""
    if shm.name in _DRIVER_OWNED_SHM:
        return
    name = getattr(shm, "_name", shm.name)
    try:
        resource_tracker.unregister(name, "shared_memory")
    except Exception:
        pass


def resolve_shared_arrays(
    ref: SharedArrayRef,
    *,
    cache: bool = True,
    max_cache: int = 16,
    readonly: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read arrays and metadata from a :class:`SharedArrayRef` in a worker.

    Args:
        ref: Pickled :class:`SharedArrayRef` produced by driver.
        cache: Cache unpacked arrays per worker by ``shm_name``.
        max_cache: Maximum entries retained in the worker-local LRU cache.
        readonly: Mark unpacked NumPy arrays non-writeable.

    Returns:
        ``(arrays, meta)`` mapping array names to NumPy arrays and metadata.
    """
    if cache and ref.shm_name in _WORKER_CACHE:
        _WORKER_CACHE.move_to_end(ref.shm_name)
        return _WORKER_CACHE[ref.shm_name]

    shm = SharedMemory(name=ref.shm_name, create=False)
    _unregister_shm(shm)
    arrays: dict[str, np.ndarray] = {}
    try:
        assert shm.buf is not None
        for name, shape, dtype_str, off, nbytes in ref.specs:
            dt = np.dtype(dtype_str)
            if nbytes == 0:
                arr = np.empty(shape, dtype=dt)
            else:
                view = np.ndarray(shape, dtype=dt, buffer=shm.buf, offset=off)
                arr = view.copy()
            if readonly:
                arr.setflags(write=False)
            arrays[name] = arr
    finally:
        shm.close()

    result = (arrays, dict(ref.meta))
    if cache:
        _WORKER_CACHE[ref.shm_name] = result
        _WORKER_CACHE.move_to_end(ref.shm_name)
        while len(_WORKER_CACHE) > max(1, int(max_cache)):
            _WORKER_CACHE.popitem(last=False)
    return result


def clear_shared_array_cache() -> None:
    """Clear the worker-local shared-array LRU cache."""
    _WORKER_CACHE.clear()
