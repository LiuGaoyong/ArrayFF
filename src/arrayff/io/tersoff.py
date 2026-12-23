"""Reader and writer for LAMMPS Tersoff potential files.

Supports standard ``.tersoff`` (17 tokens/entry), ``.tersoff.mod`` (20 tokens),
``.tersoff.modc`` (21 tokens) and ``.tersoff.zbl`` (21 tokens).
"""

from __future__ import annotations

import dataclasses as dc
import pathlib
from collections.abc import Iterable

from arrayff.io._text import strip_comment_tokens

__all__ = ["TersoffEntry", "TersoffParameters", "read_tersoff", "write_tersoff"]


@dc.dataclass(frozen=True)
class TersoffEntry:
    """One ``(el1, el2, el3)`` entry of a Tersoff file."""

    el1: str
    el2: str
    el3: str
    # Standard Tersoff fields
    m: float = 3.0
    gamma: float = 1.0
    lambda3: float = 0.0
    c: float = 0.0
    d: float = 1.0
    costheta0: float = 0.0
    n: float = 1.0
    beta: float = 0.0
    lambda2: float = 0.0
    B: float = 0.0
    R: float = 0.0
    D: float = 0.1
    lambda1: float = 0.0
    A: float = 0.0
    # ZBL extension (tersoff/zbl)
    Z_i: float = 0.0
    Z_j: float = 0.0
    ZBLcut: float = 0.0
    ZBLexpscale: float = 0.0
    # Modified Tersoff extension (tersoff/mod)
    eta: float = 1.0
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 1.0
    c4: float = 0.0
    c5: float = 0.0
    # Modified Tersoff constant-shift extension (tersoff/mod/c)
    c0: float = 0.0

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.el1, self.el2, self.el3)

    @property
    def cutoff(self) -> float:
        return self.R + self.D


@dc.dataclass(frozen=True)
class TersoffParameters:
    """Collection of Tersoff entries plus the variant tag."""

    entries: dict[tuple[str, str, str], TersoffEntry]
    elements: tuple[str, ...]
    variant: str = "standard"  # "standard" | "mod" | "modc" | "zbl"

    def entry(self, el1: str, el2: str, el3: str) -> TersoffEntry:
        try:
            return self.entries[(el1, el2, el3)]
        except KeyError:
            raise KeyError(
                f"Missing Tersoff entry for ({el1}, {el2}, {el3})"
            ) from None

    def max_cutoff(self, subset: Iterable[str] | None = None) -> float:
        allowed = set(self.elements) if subset is None else set(subset)
        cut = 0.0
        for (e1, e2, e3), item in self.entries.items():
            if e1 in allowed and e2 in allowed and e3 in allowed:
                cut = max(cut, item.cutoff)
        return cut


def _infer_variant(path: pathlib.Path, variant: str | None) -> str:
    if variant is not None:
        return variant
    name = path.name.lower()
    if name.endswith(".tersoff.zbl") or ".zbl" in name:
        return "zbl"
    if name.endswith((".tersoff.modc", "tersoff.modc", ".modc")):
        return "modc"
    if name.endswith((".tersoff.mod", "tersoff.mod", ".mod")):
        return "mod"
    return "standard"


def read_tersoff(
    path: str | pathlib.Path, *, variant: str | None = None
) -> TersoffParameters:
    """Read a LAMMPS Tersoff file (standard, ``mod``, ``modc`` or ``zbl``)."""
    p = pathlib.Path(path)
    kind = _infer_variant(p, variant)
    tokens = strip_comment_tokens(
        p.read_text(encoding="utf-8", errors="replace")
    )
    stride = {"standard": 17, "mod": 20, "modc": 21, "zbl": 21}[kind]
    if not tokens or len(tokens) % stride != 0:
        raise ValueError(
            f"{p}: expected a multiple of {stride} tokens for Tersoff "
            f"variant={kind!r}, got {len(tokens)}"
        )
    entries: dict[tuple[str, str, str], TersoffEntry] = {}
    elements_seen: list[str] = []
    for start in range(0, len(tokens), stride):
        el1, el2, el3 = tokens[start : start + 3]
        vals = [float(x) for x in tokens[start + 3 : start + stride]]
        if kind == "standard":
            item = TersoffEntry(
                el1=el1,
                el2=el2,
                el3=el3,
                m=vals[0],
                gamma=vals[1],
                lambda3=vals[2],
                c=vals[3],
                d=vals[4],
                costheta0=vals[5],
                n=vals[6],
                beta=vals[7],
                lambda2=vals[8],
                B=vals[9],
                R=vals[10],
                D=vals[11],
                lambda1=vals[12],
                A=vals[13],
            )
        elif kind == "zbl":
            item = TersoffEntry(
                el1=el1,
                el2=el2,
                el3=el3,
                m=vals[0],
                gamma=vals[1],
                lambda3=vals[2],
                c=vals[3],
                d=vals[4],
                costheta0=vals[5],
                n=vals[6],
                beta=vals[7],
                lambda2=vals[8],
                B=vals[9],
                R=vals[10],
                D=vals[11],
                lambda1=vals[12],
                A=vals[13],
                Z_i=vals[14],
                Z_j=vals[15],
                ZBLcut=vals[16],
                ZBLexpscale=vals[17],
            )
        else:
            # mod: beta(=power m), alpha(=lambda3), h, eta,
            #      beta_ters, lambda2, B, R, D, lambda1, A, n,
            #      c1, c2, c3, c4, c5
            item = TersoffEntry(
                el1=el1,
                el2=el2,
                el3=el3,
                m=vals[0],
                lambda3=vals[1],
                costheta0=vals[2],
                eta=vals[3],
                beta=vals[4],
                lambda2=vals[5],
                B=vals[6],
                R=vals[7],
                D=vals[8],
                lambda1=vals[9],
                A=vals[10],
                n=vals[11],
                c1=vals[12],
                c2=vals[13],
                c3=vals[14],
                c4=vals[15],
                c5=vals[16],
                c0=vals[17] if kind == "modc" else 0.0,
            )
        entries[item.key] = item
        for el in (el1, el2, el3):
            if el not in elements_seen:
                elements_seen.append(el)
    return TersoffParameters(
        entries=entries, elements=tuple(elements_seen), variant=kind
    )


def _fmt(v: float) -> str:
    return repr(float(v))


def write_tersoff(
    params: TersoffParameters,
    path: str | pathlib.Path,
    *,
    comment: str = "Generated by ArrayFF",
) -> pathlib.Path:
    """Write :class:`TersoffParameters` in LAMMPS format."""
    target = pathlib.Path(path)
    lines = [f"# {comment}"]
    kind = params.variant
    for item in params.entries.values():
        if kind == "standard":
            vals: tuple[float, ...] = (
                item.m,
                item.gamma,
                item.lambda3,
                item.c,
                item.d,
                item.costheta0,
                item.n,
                item.beta,
                item.lambda2,
                item.B,
                item.R,
                item.D,
                item.lambda1,
                item.A,
            )
        elif kind == "zbl":
            vals = (
                item.m,
                item.gamma,
                item.lambda3,
                item.c,
                item.d,
                item.costheta0,
                item.n,
                item.beta,
                item.lambda2,
                item.B,
                item.R,
                item.D,
                item.lambda1,
                item.A,
                item.Z_i,
                item.Z_j,
                item.ZBLcut,
                item.ZBLexpscale,
            )
        else:
            base = (
                item.m,
                item.lambda3,
                item.costheta0,
                item.eta,
                item.beta,
                item.lambda2,
                item.B,
                item.R,
                item.D,
                item.lambda1,
                item.A,
                item.n,
                item.c1,
                item.c2,
                item.c3,
                item.c4,
                item.c5,
            )
            vals = base + ((item.c0,) if kind == "modc" else ())
        lines.append(
            f"{item.el1} {item.el2} {item.el3} "
            + " ".join(_fmt(v) for v in vals)
        )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
