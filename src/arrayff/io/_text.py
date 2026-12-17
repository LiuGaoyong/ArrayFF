"""Shared whitespace/comment tokenizers for LAMMPS text parameter files."""

from __future__ import annotations

import pathlib

__all__ = ["nonempty_comment_rows", "strip_comment_tokens"]


def strip_comment_tokens(text: str) -> list[str]:
    """Strip ``#`` comments and split all remaining text into flat tokens."""
    tokens: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            tokens.extend(line.split())
    return tokens


def nonempty_comment_rows(path: str | pathlib.Path) -> list[list[str]]:
    """Read ``path`` and return non-empty ``#``-stripped whitespace rows."""
    rows: list[list[str]] = []
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            rows.append(line.split())
    return rows
