"""Built-in potential parameter files shipped with ArrayFF.

Files are organised by potential family (``eam/``, ``meam/``, ``reaxff/``,
``uf3/``, ...).  File-backed potentials call :func:`resolve_potential` so a
user can pass either a local path or the name of a shipped file::

    EAM("Cu_zhou.eam.alloy")
    EAM("Cu_zhou")
    MEAM("library.meam", "Cu.meam", elements=("Cu",))
    ReaxFF("ffield.reax.cho")
    UF3("Nb.uf3")
"""

from __future__ import annotations

import pathlib
from importlib import resources
from typing import overload

from arrayff.data.remote import (
    REMOTE_POTENTIALS,
    RemotePotential,
    cache_dir,
    extra_model_dirs,
    fetch_potential,
    get_remote_potential,
    list_remote_potentials,
)

__all__ = [
    "DATA_DIR",
    "REMOTE_POTENTIALS",
    "RemotePotential",
    "available_kinds",
    "cache_dir",
    "data_dir",
    "extra_model_dirs",
    "fetch_potential",
    "get_remote_potential",
    "list_potentials",
    "list_remote_potentials",
    "resolve_potential",
]

#: Root directory of the bundled potential parameter files.
DATA_DIR: pathlib.Path = pathlib.Path(str(resources.files(__name__)))

_IGNORED_NAMES = frozenset({"__init__.py", "__pycache__"})


def _is_data_file(path: pathlib.Path) -> bool:
    name = path.name
    if name.startswith(".") or name in _IGNORED_NAMES or name.endswith(".pyc"):
        return False
    return path.is_file()


def available_kinds() -> tuple[str, ...]:
    """Return sorted names of built-in potential data subdirectories."""
    if not DATA_DIR.is_dir():
        return ()
    return tuple(
        sorted(
            entry.name
            for entry in DATA_DIR.iterdir()
            if entry.is_dir()
            and not entry.name.startswith(".")
            and entry.name not in _IGNORED_NAMES
        )
    )


def data_dir(kind: str | None = None) -> pathlib.Path:
    """Return the root data directory or a specific potential subdirectory."""
    if kind is None:
        return DATA_DIR
    key = kind.strip().lower()
    if not key or "/" in key or "\\" in key or key in (".", ".."):
        raise ValueError(f"invalid potential data kind {kind!r}")
    return DATA_DIR / key


@overload
def list_potentials(kind: None = None) -> dict[str, list[str]]: ...


@overload
def list_potentials(kind: str) -> list[str]: ...


def list_potentials(
    kind: str | None = None,
) -> list[str] | dict[str, list[str]]:
    """List bundled potential filenames for one ``kind`` or every kind."""
    if kind is None:
        return {name: list_potentials(name) for name in available_kinds()}
    subdir = data_dir(kind)
    if not subdir.is_dir():
        return []
    return sorted(
        entry.name for entry in subdir.iterdir() if _is_data_file(entry)
    )


def _search_directory(
    directory: pathlib.Path,
    candidate: pathlib.Path,
    kind: str,
    raw_name: str,
    *,
    remote_filename: str | None = None,
) -> pathlib.Path | None:
    if not directory.is_dir():
        return None
    root = directory.resolve()
    if not candidate.is_absolute():
        direct = (directory / candidate).resolve()
        if direct.is_relative_to(root) and _is_data_file(direct):
            return direct
    if remote_filename is not None:
        direct_remote = (directory / remote_filename).resolve()
        if direct_remote.is_relative_to(root) and _is_data_file(direct_remote):
            return direct_remote
    if candidate.parent == pathlib.Path(".") and not candidate.is_absolute():
        prefix = f"{candidate.name}."
        matches = sorted(
            entry
            for entry in directory.iterdir()
            if _is_data_file(entry) and entry.name.startswith(prefix)
        )
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = [m.name for m in matches]
            raise ValueError(
                f"Ambiguous {kind!r} potential name {raw_name!r}; "
                f"matches {names}"
            )
    return None


def resolve_potential(
    path: str | pathlib.Path,
    kind: str,
    *,
    version: str | None = None,
    download: bool = False,
    mirror: str = "auto",
    accept_noncommercial: bool = False,
) -> pathlib.Path:
    """Resolve a user path, bundled file, local cache, or remote catalog entry.

    Resolution order:

    1. Existing local file (absolute or relative to the working directory).
    2. Bundled ``arrayff/data/<kind>/`` (exact path or unique stem prefix;
       path traversal outside that directory is rejected).
    3. Local cache ``cache_dir(kind)`` and ``ARRAYFF_MODEL_DIRS`` (exact name,
       unique stem prefix, or resolved remote catalog filename).
    4. Only when ``download=True`` and the name matches the remote catalog,
       download via :func:`fetch_potential`.
    """
    raw = str(path)
    candidate = pathlib.Path(path)
    if version is None and candidate.is_file():
        return candidate

    remote_entry = get_remote_potential(raw, kind=kind, version=version)
    remote_filename = (
        remote_entry.filename if remote_entry is not None else None
    )

    subdir = data_dir(kind)
    hit = _search_directory(
        subdir, candidate, kind, raw, remote_filename=remote_filename
    )
    if hit is not None:
        return hit

    for search_dir in (cache_dir(kind), *extra_model_dirs(kind)):
        hit = _search_directory(
            search_dir, candidate, kind, raw, remote_filename=remote_filename
        )
        if hit is not None:
            return hit

    if remote_entry is not None:
        if download:
            return fetch_potential(
                remote_entry.name,
                kind=kind,
                mirror=mirror,
                accept_noncommercial=accept_noncommercial,
            )
        nc_hint = (
            " --accept-noncommercial"
            if remote_entry.requires_noncommercial_ack
            else ""
        )
        kw_hint = (
            ", accept_noncommercial=True"
            if remote_entry.requires_noncommercial_ack
            else ""
        )
        raise FileNotFoundError(
            f"Remote {kind!r} potential {remote_entry.name!r} "
            f"({remote_entry.license}) is not cached locally. "
            f"Run `arrayff fetch {remote_entry.name}{nc_hint}` or pass "
            f"`download=True{kw_hint}` (or set ARRAYFF_MODEL_DIRS)."
        )

    available = list_potentials(kind)
    hint = (
        f" Available built-in {kind!r} files: {available}" if available else ""
    )
    raise FileNotFoundError(
        f"Potential file {raw!r} not found locally or in {subdir}.{hint}"
    )
