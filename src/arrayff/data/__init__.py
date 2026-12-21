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

__all__ = [
    "DATA_DIR",
    "available_kinds",
    "data_dir",
    "list_potentials",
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


def resolve_potential(path: str | pathlib.Path, kind: str) -> pathlib.Path:
    """Resolve a user path or search ``arrayff/data/<kind>/``.

    Resolution order:

    1. Existing local file (absolute or relative to the working directory).
    2. Exact relative file path inside ``arrayff/data/<kind>/`` (path
       traversal outside that directory is rejected).
    3. For a bare name without directory separators, a unique bundled file
       in ``arrayff/data/<kind>/`` whose name starts with ``f"{name}."``
       (e.g. ``"Nb"`` -> ``"Nb.uf3"``, ``"Cu_zhou"`` ->
       ``"Cu_zhou.eam.alloy"``).
    """
    candidate = pathlib.Path(path)
    if candidate.is_file():
        return candidate

    subdir = data_dir(kind)
    if subdir.is_dir():
        root = subdir.resolve()
        if not candidate.is_absolute():
            direct = (subdir / candidate).resolve()
            if direct.is_relative_to(root) and _is_data_file(direct):
                return direct

        if (
            candidate.parent == pathlib.Path(".")
            and not candidate.is_absolute()
        ):
            prefix = f"{candidate.name}."
            matches = sorted(
                entry
                for entry in subdir.iterdir()
                if _is_data_file(entry) and entry.name.startswith(prefix)
            )
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                names = [m.name for m in matches]
                raise ValueError(
                    f"Ambiguous {kind!r} potential name {str(path)!r}; "
                    f"matches {names}"
                )

    available = list_potentials(kind)
    hint = (
        f" Available built-in {kind!r} files: {available}" if available else ""
    )
    raise FileNotFoundError(
        f"Potential file {str(path)!r} not found locally or in {subdir}.{hint}"
    )
