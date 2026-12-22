"""Domain-agnostic POSIX shared-memory array bundle transport."""

from __future__ import annotations

import dataclasses as dc
import mmap
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping
from multiprocessing.shared_memory import SharedMemory
from types import TracebackType
from typing import Any

import numpy as np

try:
    import _posixshmem  # type: ignore[import]
except ImportError:
    _posixshmem = None  # type: ignore[assignment]

__all__ = [
    "SharedArrayBundle",
    "SharedArrayRef",
    "clear_shared_array_cache",
    "resolve_shared_arrays",
]

_ALIGN = 64
_DRIVER_OWNED_SHM: set[tuple[int, str]] = set()
_CACHE_LOCK = threading.Lock()
_WORKER_CACHE: OrderedDict[
    tuple[str, bool, bool],
    tuple[dict[str, np.ndarray], dict[str, Any], SharedMemory | None],
] = OrderedDict()


def _after_fork_child() -> None:
    _DRIVER_OWNED_SHM.clear()
    with _CACHE_LOCK:
        _WORKER_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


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
    prevent premature unlinking or leaked-segment warnings, and either copy
    arrays out (``copy=True``, default) or retain zero-copy read-only views
    (``copy=False``).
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
            raw = np.asarray(arr)
            if raw.dtype.hasobject:
                raise TypeError(
                    f"SharedArrayBundle does not support object dtype for "
                    f"array {name!r}"
                )
            orig_shape = tuple(int(d) for d in raw.shape)
            c_arr = (
                raw
                if raw.ndim == 0
                else np.ascontiguousarray(raw)
            )
            nbytes = int(c_arr.nbytes)
            specs.append(
                (str(name), orig_shape, c_arr.dtype.str, offset, nbytes)
            )
            contig.append((str(name), c_arr))
            offset = _align_up(offset + nbytes)
        total_size = max(1, offset)
        self._shm: SharedMemory | None = SharedMemory(
            create=True, size=total_size
        )
        _DRIVER_OWNED_SHM.add((os.getpid(), self._shm.name))
        try:
            assert self._shm.buf is not None
            mv = memoryview(self._shm.buf)
            try:
                for (_, c_arr), (_, _, _, off, nbytes) in zip(
                    contig, specs, strict=True
                ):
                    if nbytes > 0:
                        if c_arr.ndim == 0:
                            mv[off : off + nbytes] = c_arr.tobytes()
                        else:
                            mv[off : off + nbytes] = (
                                c_arr.view(np.uint8).ravel()
                            )
            finally:
                mv.release()
        except Exception:
            self.close()
            raise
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
        _DRIVER_OWNED_SHM.discard((os.getpid(), shm.name))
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


class _ReadOnlyPosixShm:
    """Lightweight read-only POSIX shared-memory mapping bypassing tracker.

    Avoids ``multiprocessing.resource_tracker`` double-unregister ``KeyError``
    races when driver and spawned children share one tracker process on
    Python 3.12, and closes the underlying fd immediately after ``mmap``.
    """

    __slots__ = ("buf", "_mmap")

    def __init__(self, name: str) -> None:
        shm_name = name if name.startswith("/") else f"/{name}"
        fd = _posixshmem.shm_open(shm_name, os.O_RDONLY, 0)
        try:
            size = os.fstat(fd).st_size
            self._mmap: mmap.mmap | None = mmap.mmap(
                fd, size, access=mmap.ACCESS_READ
            )
        finally:
            os.close(fd)
        self.buf: memoryview | None = memoryview(self._mmap)

    def close(self) -> None:
        buf = self.buf
        self.buf = None
        if buf is not None:
            try:
                buf.release()
            except Exception:
                pass
        mm = self._mmap
        self._mmap = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def _open_shm_readonly(name: str) -> Any:
    """Open an existing driver-owned shared-memory segment without tracking."""
    if sys.version_info >= (3, 13):
        return SharedMemory(
            name=name, create=False, track=False  # type: ignore[call-arg]
        )
    if _posixshmem is not None and os.name == "posix":
        return _ReadOnlyPosixShm(name)
    return SharedMemory(name=name, create=False)


def _close_cached_shm(shm: Any) -> None:
    if shm is None:
        return
    try:
        shm.close()
    except Exception:
        pass


def resolve_shared_arrays(
    ref: SharedArrayRef,
    *,
    cache: bool = True,
    max_cache: int = 16,
    readonly: bool = True,
    copy: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read arrays and metadata from a :class:`SharedArrayRef` in a worker.

    Args:
        ref: Pickled :class:`SharedArrayRef` produced by driver.
        cache: Cache unpacked arrays per worker by ``shm_name``.
        max_cache: Maximum entries retained in the worker-local LRU cache.
        readonly: Mark unpacked NumPy arrays non-writeable.
        copy: When True (default), copy arrays into process-private memory and
            close the shared-memory mapping immediately. When False (requires
            ``readonly=True`` and ``cache=True``), keep the mapping open in the
            worker LRU cache and return zero-copy read-only NumPy views.

    Returns:
        ``(arrays, meta)`` mapping array names to NumPy arrays and metadata.
    """
    if not copy and (not readonly or not cache):
        raise ValueError("copy=False requires readonly=True and cache=True.")
    cache_key = (ref.shm_name, bool(readonly), bool(copy))
    if cache:
        with _CACHE_LOCK:
            hit = _WORKER_CACHE.get(cache_key)
            if hit is not None:
                _WORKER_CACHE.move_to_end(cache_key)
                arrays_c, meta_c, _ = hit
                return dict(arrays_c), dict(meta_c)

    shm = _open_shm_readonly(ref.shm_name)
    arrays: dict[str, np.ndarray] = {}
    keep_shm: Any = None
    try:
        assert shm.buf is not None
        for name, shape, dtype_str, off, nbytes in ref.specs:
            dt = np.dtype(dtype_str)
            if nbytes == 0:
                arr = np.empty(shape, dtype=dt)
            else:
                view: np.ndarray = np.ndarray(
                    shape, dtype=dt, buffer=shm.buf, offset=off
                )
                arr = view.copy() if copy else view
            if readonly:
                arr.setflags(write=False)
            arrays[name] = arr
        if not copy:
            keep_shm = shm
    except Exception:
        shm.close()
        raise
    finally:
        if keep_shm is None:
            shm.close()

    meta_out = dict(ref.meta)
    if cache:
        evicted: list[Any] = []
        with _CACHE_LOCK:
            old = _WORKER_CACHE.pop(cache_key, None)
            if old is not None:
                evicted.append(old[2])
            _WORKER_CACHE[cache_key] = (arrays, meta_out, keep_shm)
            _WORKER_CACHE.move_to_end(cache_key)
            cap = max(1, int(max_cache))
            while len(_WORKER_CACHE) > cap:
                _, (_, _, ev_shm) = _WORKER_CACHE.popitem(last=False)
                evicted.append(ev_shm)
        for ev in evicted:
            _close_cached_shm(ev)
    return dict(arrays), dict(meta_out)


def clear_shared_array_cache() -> None:
    """Clear the worker-local shared-array LRU cache and close mappings."""
    with _CACHE_LOCK:
        items = list(_WORKER_CACHE.values())
        _WORKER_CACHE.clear()
    for _, _, shm in items:
        _close_cached_shm(shm)
