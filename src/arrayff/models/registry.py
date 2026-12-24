"""Potential registry and string specifications.

Potentials are addressed by name, and additive composites by joining names
with ``+``::

    build_potential("lj")
    build_potential("emt+qeq", qeq={"chi": {29: 4.5}, "J": {29: 6.0}})

Built-in entries are stored as import paths, so looking a name up never
imports torch (or any other model) on its own.  Third-party potentials are
added with :func:`register_potential`.
"""

from __future__ import annotations

import dataclasses as dc
import importlib
import inspect
from collections.abc import Callable
from typing import Any

__all__ = [
    "SHARED_OPTIONS",
    "Entry",
    "available_potentials",
    "build_potential",
    "canonical_name",
    "get_potential",
    "has_torch",
    "parse_spec",
    "register_potential",
    "resolve",
    "route_kwargs",
]

#: Options broadcast to every component that accepts them.
SHARED_OPTIONS = (
    "backend",
    "dtype",
    "device",
    "jit",
    "method",
    "builder",
    "skin",
    "max_neighbors",
)


@dc.dataclass(frozen=True)
class Entry:
    """Where a named potential lives.

    ``target`` and ``torch`` are either a class or an ``"module:Class"``
    import path resolved on first use.
    """

    target: str | Callable[..., Any]
    torch: str | type | None = None
    kind: str = "short"  # "short" | "charge"
    implemented: bool = True
    aliases: tuple[str, ...] = ()


_M = "arrayff.models"
_BUILTINS: dict[str, Entry] = {
    "lj": Entry(
        f"{_M}.pairwise.lj:LennardJones",
        torch=f"{_M}.pairwise._torch:LJTorch",
        aliases=("lennard-jones", "lennardjones"),
    ),
    "lj93": Entry(
        f"{_M}.pairwise.lj93:LennardJones93",
        torch=f"{_M}.pairwise._torch:LJ93Torch",
    ),
    "mie": Entry(
        f"{_M}.pairwise.mie:Mie",
        torch=f"{_M}.pairwise._torch:MieTorch",
    ),
    "power_repulsion": Entry(
        f"{_M}.pairwise.repulsion:PowerRepulsion",
        torch=f"{_M}.pairwise._torch:PowerRepulsionTorch",
        aliases=("repulsion",),
    ),
    "morse": Entry(
        f"{_M}.pairwise.morse:Morse", torch=f"{_M}.pairwise._torch:MorseTorch"
    ),
    "buck": Entry(
        f"{_M}.pairwise.buck:Buckingham",
        torch=f"{_M}.pairwise._torch:BuckinghamTorch",
        aliases=("buckingham",),
    ),
    "zbl": Entry(
        f"{_M}.pairwise.zbl:ZBL", torch=f"{_M}.pairwise._torch:ZBLTorch"
    ),
    "table": Entry(
        f"{_M}.pairwise.table:TabulatedPair",
        aliases=("tabulated",),
    ),
    "hybrid": Entry(
        f"{_M}.hybrid:load_lammps_hybrid",
    ),
    "emt": Entry(f"{_M}.emt.emt:EMT", torch=f"{_M}.emt._torch:EMTTorch"),
    "eam": Entry(
        f"{_M}.eam.eam:EAM",
        torch=f"{_M}.eam._torch:EAMTorch",
        aliases=("eam_fs", "eam/fs"),
    ),
    "adp": Entry(f"{_M}.adp.adp:ADP", torch=f"{_M}.adp._torch:ADPTorch"),
    "sw": Entry(
        f"{_M}.sw.sw:StillingerWeber",
        torch=f"{_M}.sw._torch:SWTorch",
        aliases=("stillinger-weber",),
    ),
    "tersoff": Entry(
        f"{_M}.tersoff.tersoff:Tersoff",
        torch=f"{_M}.tersoff._torch:TersoffTorch",
        aliases=("tersoff_mod", "tersoff_zbl"),
    ),
    "vashishta": Entry(
        f"{_M}.vashishta.vashishta:Vashishta",
        torch=f"{_M}.vashishta._torch:VashishtaTorch",
    ),
    "kc": Entry(
        f"{_M}.interlayer.kc:KolmogorovCrespi",
        torch=f"{_M}.interlayer._torch:KCTorch",
        aliases=("kolmogorov-crespi", "kolmogorov_crespi"),
    ),
    "ilp": Entry(
        f"{_M}.interlayer.ilp:ILP",
        torch=f"{_M}.interlayer._torch:ILPTorch",
    ),
    "snap": Entry(
        f"{_M}.snap.snap:SNAP",
        torch=f"{_M}.snap._torch:SNAPTorch",
    ),
    "coul": Entry(
        f"{_M}.electrostatics.fixed:Coulomb",
        torch=f"{_M}.electrostatics._torch:CoulombTorch",
        kind="charge",
        aliases=("coulomb",),
    ),
    "qeq": Entry(
        f"{_M}.electrostatics.qeq:QEq",
        torch=f"{_M}.electrostatics._torch:QEqTorch",
        kind="charge",
    ),
    "eem": Entry(
        f"{_M}.electrostatics.eem:EEM",
        torch=f"{_M}.electrostatics._torch:EEMTorch",
        kind="charge",
    ),
    "pqeq": Entry(
        f"{_M}.electrostatics.pqeq:PQEq",
        torch=f"{_M}.electrostatics._torch:PQEqTorch",
        kind="charge",
    ),
    "meam": Entry(
        f"{_M}.meam.meam:MEAM", torch=f"{_M}.meam._torch:MEAMTorch"
    ),
    "reaxff": Entry(
        f"{_M}.reaxff.model:ReaxFF", torch=f"{_M}.reaxff._torch:ReaxFFTorch"
    ),
    "uf2": Entry(f"{_M}.uf.uf3:UF2", torch=f"{_M}.uf._torch:UF2Torch"),
    "uf3": Entry(f"{_M}.uf.uf3:UF3", torch=f"{_M}.uf._torch:UF3Torch"),
    "dftd3": Entry(
        f"{_M}.dispersion.dftd3:DFTD3",
        torch=f"{_M}.dispersion._torch:DFTD3Torch",
        aliases=("d3",),
    ),
    "nequip": Entry(
        f"{_M}.external.nequip:NequIP",
        torch=f"{_M}.external.nequip:NequIPTorch",
    ),
    "deepmd": Entry(
        f"{_M}.external.deepmd:DeepMD",
        torch=f"{_M}.external.deepmd:DeepMDTorch",
        aliases=("dp", "dpa"),
    ),
}

_REGISTRY: dict[str, Entry] = dict(_BUILTINS)


def _aliases() -> dict[str, str]:
    table = {}
    for name, entry in _REGISTRY.items():
        for alias in entry.aliases:
            table[alias] = name
    return table


def register_potential(
    name: str,
    *,
    implemented: bool = True,
    torch: str | type | None = None,
    kind: str = "short",
    aliases: tuple[str, ...] = (),
) -> Callable[[type], type]:
    """Register a potential class under ``name`` (class decorator)."""
    key = name.lower()

    def decorator(cls: type) -> type:
        if key in _REGISTRY or key in _aliases():
            raise KeyError(f"Potential {name!r} is already registered")
        _REGISTRY[key] = Entry(
            cls,
            torch=torch,
            kind=kind,
            implemented=implemented,
            aliases=tuple(a.lower() for a in aliases),
        )
        return cls

    return decorator


def available_potentials() -> dict[str, bool]:
    """Return ``{name: implemented}`` for every known potential."""
    return {name: e.implemented for name, e in sorted(_REGISTRY.items())}


def _entry(name: str) -> tuple[str, Entry]:
    low = name.strip().lower()
    key = _aliases().get(low, low)
    try:
        return key, _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"Unknown potential {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


def canonical_name(name: str) -> str:
    """Return the canonical registered name for ``name`` (or any alias)."""
    return _entry(name)[0]


def _load(target: str | Callable[..., Any]) -> Any:
    if not isinstance(target, str):
        return target
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def resolve(name: str, flavour: str = "target") -> Any:
    """Return the class registered under ``name``.

    ``flavour="torch"`` returns the trainable torch counterpart.
    """
    key, entry = _entry(name)
    if not entry.implemented:
        raise NotImplementedError(
            f"Potential {key!r} is declared but not implemented yet."
        )
    target = entry.target if flavour == "target" else entry.torch
    if target is None:
        raise NotImplementedError(
            f"Potential {key!r} has no {flavour} implementation."
        )
    return _load(target)


def has_torch(name: str) -> bool:
    """Whether ``name`` has a trainable torch implementation."""
    return _entry(name)[1].torch is not None


def parse_spec(spec: str) -> tuple[str, ...]:
    """Split ``"emt+qeq"`` into canonical component names."""
    if not isinstance(spec, str):
        raise TypeError(f"spec must be a string, got {type(spec).__name__}")
    parts = [part.strip().lower() for part in spec.split("+")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"empty component in potential spec {spec!r}")
    names = tuple(_entry(part)[0] for part in parts)
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate component in potential spec {spec!r}")
    return names


def _accepted(cls: Any) -> tuple[set[str], bool]:
    """Keyword names accepted by ``cls`` (class or callable) and **kw flag."""
    target = cls.__init__ if inspect.isclass(cls) else cls
    parameters = inspect.signature(target).parameters
    names = {
        p.name
        for p in parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.name != "self"
    }
    variadic = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    return names, variadic


def route_kwargs(
    names: tuple[str, ...],
    kwargs: dict[str, Any],
    flavour: str = "target",
    *,
    classes: dict[str, Any] | None = None,
    shared: tuple[str, ...] = SHARED_OPTIONS,
) -> dict[str, dict[str, Any]]:
    """Split ``kwargs`` into one keyword dictionary per component.

    * ``shared`` options (:data:`SHARED_OPTIONS` by default) go to every
      component whose constructor accepts them (QEq has no ``skin``, the
      KIM Lennard-Jones model no ``cutoff`` broadcast, ...).
    * ``name={...}`` (or any registered alias of ``name``) holds the options
      of component ``name``.
    * A single component may also take its options directly.

    ``classes`` overrides the class looked up for a component (by default
    the ``flavour`` entry of the registry).
    """
    kwargs = dict(kwargs)
    common = {k: kwargs.pop(k) for k in shared if k in kwargs}
    alias_map = _aliases()
    name_set = set(names)
    nested: dict[str, dict[str, Any]] = {}
    nested_key: dict[str, str] = {}
    for key in list(kwargs):
        if not isinstance(kwargs[key], dict):
            continue
        low = key.lower()
        canon = alias_map.get(low, low)
        if canon in name_set:
            if canon in nested:
                raise TypeError(
                    f"duplicate options for component {canon!r}: "
                    f"both {nested_key[canon]!r} and {key!r} were given"
                )
            nested[canon] = dict(kwargs.pop(key))
            nested_key[canon] = key
    if kwargs and len(names) > 1:
        raise TypeError(
            f"options {sorted(kwargs)} are ambiguous for {'+'.join(names)}; "
            f"pass them per component, e.g. {names[0]}={{...}}"
        )
    routed: dict[str, dict[str, Any]] = {}
    for name in names:
        own = nested.get(name, kwargs if len(names) == 1 else {})
        cls = (classes or {}).get(name) or resolve(name, flavour)
        accepted, variadic = _accepted(cls)
        unknown = set(own) - accepted
        if unknown and not variadic:
            raise TypeError(
                f"{name!r} does not accept {sorted(unknown)}; accepted "
                f"options: {sorted(accepted)}"
            )
        options = {k: v for k, v in common.items() if variadic or k in accepted}
        options.update(own)
        routed[name] = options
    return routed


def build_potential(spec: Any, **kwargs: Any) -> Any:
    """Instantiate ``spec``: a name, ``"a+b"`` composite or a potential.

    Potential objects are returned unchanged (``kwargs`` must be empty).
    """
    if not isinstance(spec, str):
        if kwargs:
            raise TypeError(
                "options can only be given together with a potential name"
            )
        return spec
    names = parse_spec(spec)
    routed = route_kwargs(names, kwargs)
    parts = [resolve(name)(**routed[name]) for name in names]
    if len(parts) == 1:
        return parts[0]
    from arrayff.models.composite import CompositePotential

    return CompositePotential(parts)


#: Backwards compatible name.
get_potential = build_potential
