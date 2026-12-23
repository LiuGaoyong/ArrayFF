"""Trainable torch module for ReaxFF, in force-field (``ffield``) space.

The trainable parameters are the entries of the force field file itself:
the general parameters, the atom parameters of the trained elements and
the bond, off-diagonal, angle, torsion and hydrogen-bond records among
them.  The expanded tables the kernel reads are rebuilt from them in torch
on every call, with the same mixing rules as
:func:`~arrayff.models.reaxff.params.element_tables`, so any trained state
can be written back with :meth:`ReaxFFTorch.as_parameters` and
:func:`~arrayff.io.reaxff_ffield.write_ffield`.

Fixed during training:

* the atomic mass and the hydrogen-bond type of every element;
* the triple-bond switch (an integer flag of the general parameters);
* which interactions exist (bond flags, active angles, torsions, hydrogen
  bonds) and which off-diagonal entries override the mixing rule, as read
  from the initial force field.

The taper radii ``swa``/``swb`` and the bond-order cutoff are trained like
the other general parameters.  The bonded topology (which pairs can be
bonds) and the neighbour table follow the current parameters: before every
evaluation the module computes the bond radius of every species pair and
the upper taper radius from the current values, and rebuilds the cached
tables when either exceeds the reach they were built with.

A record shared by several keys (both orders of a bond, a wildcard
torsion) is one parameter row, as in the file.  For first-row elements
(mass < 21) ``valency_val`` follows ``valency_boc``, the convention the
reader applies.
"""

from __future__ import annotations

import copy
import itertools
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.reaxff_ffield import (
    ANGLE_FIELDS,
    BOND_FIELDS,
    HBOND_FIELDS,
    OFFDIAG_FIELDS,
    TORSION_FIELDS,
    ReaxFFParameters,
    template_ffield,
)
from arrayff.models._torch import TorchPotential
from arrayff.models.reaxff.model import ReaxFF
from arrayff.models.reaxff.params import _ATOM_NAMES, GP, bond_radius

__all__ = ["SECTIONS", "ReaxFFTorch"]

#: Number of species axes of every table group.
_RANK = {"atom": 1, "pair": 2, "angle": 3, "torsion": 4, "hbond": 3}

#: Trainable force-field sections.
SECTIONS = ("general", "atom", "bond", "offdiag", "angle", "torsion", "hbond")

#: Atom values that stay fixed (they select code paths, not magnitudes).
_FIXED_ATOM = ("mass", "p_hbond")
#: General parameters that stay fixed: the triple-bond switch is an integer
#: flag read when the tables are built.
_FIXED_GENERAL = (GP.triple_bond,)
#: Extra reach (A) given to a rebuilt bond radius or taper cutoff, so slow
#: growth during training does not rebuild the tables on every step.
_REBUILD_MARGIN = 0.1
_ATOM_TRAINED = tuple(n for n in _ATOM_NAMES if n not in _FIXED_ATOM)
_BOND_NAMES = tuple(n for n in BOND_FIELDS if n is not None)
_FIELDS = {
    "bond": _BOND_NAMES,
    "offdiag": OFFDIAG_FIELDS,
    "angle": ANGLE_FIELDS,
    "torsion": TORSION_FIELDS,
    "hbond": HBOND_FIELDS,
}
#: ``(table name, off-diagonal field, factor)`` of the mixing overrides.
_OVERRIDES = (
    ("D", "D", 1.0),
    ("r_vdW", "r_vdW", 2.0),
    ("alpha", "alpha", 1.0),
    ("r_s", "r_s", 1.0),
    ("r_p", "r_p", 1.0),
    ("r_pp", "r_pp", 1.0),
)


def _records(
    mapping: dict, symbols: list[str], multi: bool
) -> tuple[list[dict], list[tuple[int, ...]], list[int]]:
    """Unique records among ``symbols`` and where each one is placed.

    Returns ``(records, positions, owners)``: ``positions[n]`` is a table
    index (species indices, plus the slot for angle lists) filled by row
    ``owners[n]`` of ``records``.  Records shared by several keys keep one
    row (identity, as the reader stores them).  When multiple atomic numbers
    map to the same force-field symbol, every matching slot combination is
    populated from the shared row.
    """
    sym_slots: dict[str, list[int]] = {}
    for n, symbol in enumerate(symbols):
        sym_slots.setdefault(symbol, []).append(n)
    records: list[dict] = []
    seen: dict[int, int] = {}
    positions: list[tuple[int, ...]] = []
    owners: list[int] = []
    for key, value in mapping.items():
        if not all(symbol in sym_slots for symbol in key):
            continue
        slot_combos = list(
            itertools.product(*(sym_slots[symbol] for symbol in key))
        )
        for c, record in enumerate(value if multi else [value]):
            row = seen.get(id(record))
            if row is None:
                row = seen[id(record)] = len(records)
                records.append(record)
            for index in slot_combos:
                positions.append(index + ((c,) if multi else ()))
                owners.append(row)
    return records, positions, owners


def _geometric(values: torch.Tensor) -> torch.Tensor:
    """``sqrt(a_i a_j)``, zero where the product is not positive.

    The numpy tables turn the NaN of a negative product into zero; the
    inner ``where`` keeps ``sqrt`` (and its gradient) finite there.
    """
    product = values[:, None] * values[None, :]
    positive = product > 0.0
    safe = torch.where(positive, product, torch.ones_like(product))
    return torch.where(positive, torch.sqrt(safe), torch.zeros_like(product))


def _mean(values: torch.Tensor) -> torch.Tensor:
    return 0.5 * (values[:, None] + values[None, :])


class ReaxFFTorch(ReaxFF, TorchPotential):
    """ReaxFF with trainable force-field entries for ``species``.

    Parameters
    ----------
    ffield:
        Force field file or parsed :class:`ReaxFFParameters`.
    species:
        Atomic numbers the module is trained for.
    trainable:
        Sections to train, a subset of :data:`SECTIONS`; the others are
        registered too but do not require gradients.
    """

    _override: torch.Tensor
    _general_frozen: torch.Tensor
    _general_initial: torch.Tensor
    _light: torch.Tensor
    _general_frozen: torch.Tensor
    _general_initial: torch.Tensor
    _light: torch.Tensor

    def __init__(
        self,
        ffield: str | pathlib.Path | ReaxFFParameters | None = None,
        species: list[int] | tuple[int, ...] | None = None,
        *,
        trainable: tuple[str, ...] | list[str] = SECTIONS,
        charges: str = "qeq",
        charge_response: str = "frozen",
        bond_cut: float = 5.0,
        hbond_cut: float = 7.5,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        unknown = sorted(set(trainable) - set(SECTIONS))
        if unknown:
            raise ValueError(
                f"unknown ReaxFF sections {unknown}; choose from {SECTIONS}"
            )
        if ffield is None:
            if not species:
                raise ValueError(
                    "ReaxFFTorch requires either an ffield file or species "
                    "to initialise from scratch"
                )
            from ase.data import chemical_symbols

            ffield = template_ffield(
                [
                    chemical_symbols[int(z)]
                    for z in sorted({int(x) for x in species})
                ]
            )
        nn.Module.__init__(self)
        ReaxFF.__init__(
            self,
            ffield,
            charges=charges,
            charge_response=charge_response,
            bond_cut=bond_cut,
            hbond_cut=hbond_cut,
            backend="torch",
            dtype=dtype,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        ff = self.forcefield
        if not species:
            from ase.data import atomic_numbers

            species = [
                atomic_numbers[sym]
                for sym in ff.elements
                if sym in atomic_numbers
            ]
        self.elements = sorted({int(z) for z in species})
        self.symbols = self._map_symbols(np.asarray(self.elements))
        size = len(self.symbols)
        tables, _ = self._numpy_tables(np.asarray(self.elements))
        self.trainable_sections = tuple(trainable)

        # Copies: torch.as_tensor would share memory with the force field,
        # so an in-place optimizer step would rewrite self.forcefield.
        values: dict[str, np.ndarray] = {
            "general": np.array(ff.general, dtype=float),
            "atom": np.array(
                [[ff.atoms[s][n] for n in _ATOM_TRAINED] for s in self.symbols]
            ),
        }
        self._rows: dict[str, list[dict]] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}
        sources = {
            "bond": (ff.bonds, False, 2),
            "offdiag": (ff.offdiagonal, False, 2),
            "angle": (ff.angles, True, 3),
            "torsion": (ff.torsions, False, 4),
            "hbond": (ff.hbonds, False, 3),
        }
        width = int(tables["angle"]["theta_00"].shape[-1])
        for section, (mapping, multi, rank) in sources.items():
            rows, positions, owners = _records(mapping, self.symbols, multi)
            fields = _FIELDS[section]
            values[section] = np.array(
                [[row[n] for n in fields] for row in rows], dtype=float
            ).reshape(len(rows), len(fields))
            self._rows[section] = rows
            shape = (size,) * rank + ((width,) if multi else ())
            self._shapes[section] = shape
            index = np.asarray(positions, dtype=np.int64).reshape(
                len(positions), len(shape)
            )
            self.register_buffer(f"_pos_{section}", torch.as_tensor(index))
            self.register_buffer(
                f"_own_{section}",
                torch.as_tensor(np.asarray(owners, dtype=np.int64)),
            )
        self.ffield_params = nn.ParameterDict(
            {
                name: nn.Parameter(
                    torch.as_tensor(value, dtype=dtype),
                    requires_grad=name in self.trainable_sections,
                )
                for name, value in values.items()
            }
        )

        # Fixed tables: flags, integer types and the fixed atom values.
        self._fixed: dict[str, dict[str, str]] = {g: {} for g in _RANK}
        for group, data in tables.items():
            for name, value in data.items():
                value = np.asarray(value)
                fixed = value.dtype.kind in "bi" or (
                    group == "atom" and name in _FIXED_ATOM
                )
                if fixed:
                    buffer = f"_fixed_{group}_{name}"
                    self.register_buffer(buffer, torch.as_tensor(value))
                    self._fixed[group][name] = buffer
        light = np.array([ff.atoms[s]["mass"] < 21.0 for s in self.symbols])
        self.register_buffer("_light", torch.as_tensor(light))
        override = np.zeros((len(_OVERRIDES), size, size), dtype=bool)
        sym_slots: dict[str, list[int]] = {}
        for n, s in enumerate(self.symbols):
            sym_slots.setdefault(s, []).append(n)
        for (sa, sb), record in ff.offdiagonal.items():
            if sa in sym_slots and sb in sym_slots:
                for ia in sym_slots[sa]:
                    for ib in sym_slots[sb]:
                        for k, (_, key, _) in enumerate(_OVERRIDES):
                            override[k, ia, ib] = record[key] > 0.0
        self.register_buffer("_override", torch.as_tensor(override))
        frozen = np.zeros(len(ff.general), dtype=bool)
        frozen[list(_FIXED_GENERAL)] = True
        self.register_buffer("_general_frozen", torch.as_tensor(frozen))
        self.register_buffer(
            "_general_initial",
            torch.tensor(np.array(ff.general, dtype=float), dtype=dtype),
        )
        # Reach of the cached tables: the bond radius of every species pair
        # (of ``self.elements``) and the upper taper radius they were built
        # with.  ``_refresh_reach`` grows them when the parameters do.
        self._bond_reach = np.asarray(
            self._numpy_tables(np.asarray(self.elements))[1], dtype=float
        ).copy()
        self._taper_reach = float(self.swb)
        self._reach_key: tuple | None = None
        self._init_placement(dtype, device)

    def _general(self) -> torch.Tensor:
        """General parameters with the integer switches held fixed."""
        return torch.where(
            self._general_frozen,
            self._general_initial,
            self.ffield_params["general"],
        )

    # -- cutoffs that follow the parameters -----------------------------------
    def _taper_radii(self, params: dict[str, Any]) -> tuple[Any, Any]:
        gp = params["gp"]
        return gp[GP.swa], gp[GP.swb]

    def _current_reach(self) -> tuple[np.ndarray, float]:
        """Bond radius ``(S, S)`` and ``swb`` of the current parameters."""
        with torch.no_grad():
            general = self._general().detach().cpu().numpy()
            pair = self._pair_table(self._atom_table())
            names = (
                "has_sigma",
                "has_pi",
                "has_pipi",
                "r_s",
                "r_p",
                "r_pp",
                "p_bo1",
                "p_bo2",
                "p_bo3",
                "p_bo4",
                "p_bo5",
                "p_bo6",
            )
            tables = {
                name: np.asarray(
                    pair[name].detach().cpu().numpy()
                    if isinstance(pair[name], torch.Tensor)
                    else pair[name]
                )
                for name in names
            }
        radius = bond_radius(
            tables, 0.01 * float(general[GP.bo_cut]), self.bond_cut
        )
        return radius, float(general[GP.swb])

    def _refresh_reach(self) -> None:
        """Grow the table reach (and drop cached tables) when needed."""
        reach_sections = ("general", "atom", "bond", "offdiag")
        key = tuple(
            (self.ffield_params[s].data_ptr(), self.ffield_params[s]._version)
            for s in reach_sections
            if s in self.ffield_params
        )
        if key == self._reach_key:
            return
        self._reach_key = key
        radius, swb = self._current_reach()
        stale = False
        if np.any(radius > self._bond_reach):
            grown = np.minimum(radius + _REBUILD_MARGIN, self.bond_cut)
            self._bond_reach = np.maximum(self._bond_reach, grown)
            stale = True
        if swb > self._taper_reach:
            self._taper_reach = swb + _REBUILD_MARGIN
            self.cutoff = max(self._taper_reach, self.hbond_cut, self.bond_cut)
            stale = True
        if stale:
            self._neighbors.clear()

    def _element_slots(self, elements: Any) -> list[int]:
        z_slot = {z: n for n, z in enumerate(self.elements)}
        sym_slot = {s: n for n, s in enumerate(self.symbols)}
        raw = [int(z) for z in elements]
        mapped_syms = self._map_symbols(np.asarray(raw, dtype=np.int64))
        slots: list[int] = []
        for z, sym in zip(raw, mapped_syms, strict=True):
            if z in z_slot:
                slots.append(z_slot[z])
            elif sym in sym_slot:
                slots.append(sym_slot[sym])
            else:
                raise ValueError(
                    f"ReaxFFTorch was built for elements {self.elements} "
                    f"({self.symbols}), got Z={z} (mapped to {sym!r})"
                )
        return slots

    def _check_elements(self, elements: Any) -> list[int]:
        self._element_slots(elements)
        return [int(z) for z in elements]

    def _bond_radius(self, elements: np.ndarray) -> np.ndarray:
        index = np.asarray(self._element_slots(elements), dtype=np.int64)
        return self._bond_reach[np.ix_(index, index)]

    def _context(self, atoms: Any) -> tuple[Any, Any, Any]:
        self._refresh_reach()
        return super()._context(atoms)

    # -- tables ----------------------------------------------------------------
    def _scatter_all(self, section: str) -> tuple[torch.Tensor, ...]:
        """Scatter every column of ``section`` in one ``index_put`` call."""
        rows = self.ffield_params[section]
        n_cols = rows.shape[1]
        positions = getattr(self, f"_pos_{section}")
        owners = getattr(self, f"_own_{section}")
        base = rows.new_zeros(self._shapes[section] + (n_cols,))
        if positions.shape[0] == 0:
            return base.unbind(-1)
        index = tuple(positions[:, axis] for axis in range(positions.shape[1]))
        return base.index_put(index, rows[owners]).unbind(-1)

    def _atom_table(self) -> dict[str, torch.Tensor]:
        columns = self.ffield_params["atom"].unbind(-1)
        atom = dict(zip(_ATOM_TRAINED, columns, strict=True))
        atom["valency_val"] = torch.where(
            self._light, atom["valency_boc"], atom["valency_val"]
        )
        for name in _FIXED_ATOM:
            atom[name] = getattr(self, self._fixed["atom"][name])
        atom["nlp_opt"] = 0.5 * (atom["valency_e"] - atom["valency"])
        return atom

    def _pair_table(self, atom: dict[str, torch.Tensor]) -> dict[str, Any]:
        pair: dict[str, Any] = {
            "r_s": _mean(atom["r_s"]),
            "r_p": _mean(atom["r_pi"]),
            "r_pp": _mean(atom["r_pi_pi"]),
            "p_boc3": _geometric(atom["b_o_132"]),
            "p_boc4": _geometric(atom["b_o_131"]),
            "p_boc5": _geometric(atom["b_o_133"]),
            "D": _geometric(atom["epsilon"]),
            "alpha": _geometric(atom["alpha"]),
            "r_vdW": 2.0 * _geometric(atom["r_vdw"]),
            "gamma_w": _geometric(atom["gamma_w"]),
            "rcore": _geometric(atom["rcore2"]),
            "ecore": _geometric(atom["ecore2"]),
            "acore": _geometric(atom["acore2"]),
        }
        offdiag_cols = self._scatter_all("offdiag")
        for k, (name, key, factor) in enumerate(_OVERRIDES):
            column = OFFDIAG_FIELDS.index(key)
            value = factor * offdiag_cols[column]
            pair[name] = torch.where(self._override[k], value, pair[name])
        bond_cols = self._scatter_all("bond")
        for column, name in enumerate(_BOND_NAMES):
            pair[name] = bond_cols[column]
        for name, buffer in self._fixed.get("pair", {}).items():
            pair.setdefault(name, getattr(self, buffer))
        return pair

    def _full_tables(self) -> dict[str, dict[str, Any]]:
        """Every table of :func:`element_tables` for ``self.elements``."""
        atom = self._atom_table()
        tables: dict[str, dict[str, Any]] = {
            "atom": atom,
            "pair": self._pair_table(atom),
        }
        for group, section in (
            ("angle", "angle"),
            ("torsion", "torsion"),
            ("hbond", "hbond"),
        ):
            cols = self._scatter_all(section)
            tables[group] = dict(zip(_FIELDS[section], cols, strict=True))
        for group, names in self._fixed.items():
            for name, buffer in names.items():
                tables[group].setdefault(name, getattr(self, buffer))
        return tables

    def _shared_tables(self) -> dict[str, dict[str, Any]]:
        """:meth:`_full_tables`, shared by the structures of one forward.

        The tables only depend on the parameters, so a batch of structures
        evaluated in one ``TorchModel.forward`` reuses them (one graph,
        built once).  The key holds the forward token, which
        ``TorchModel`` bumps on every call, and the in-place version of
        every parameter, so an optimizer step or a new forward rebuilds.
        """
        token = getattr(self, "_forward_token", None)
        if token is None:
            return self._full_tables()
        key = (
            token,
            torch.is_grad_enabled(),
            tuple(p._version for p in self.ffield_params.values()),
        )
        cached = getattr(self, "_tables_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        tables = self._full_tables()
        self._tables_cache = (key, tables)
        return tables

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        slots = self._element_slots(elements)
        index = torch.as_tensor(slots, device=self._placement.device)

        def select(value: torch.Tensor, rank: int) -> torch.Tensor:
            for axis in range(rank):
                value = value.index_select(axis, index)
            return value

        params: dict[str, Any] = {
            group: {
                name: select(value, _RANK[group])
                for name, value in data.items()
            }
            for group, data in self._shared_tables().items()
        }
        params["gp"] = self._general()
        return params

    # -- export ----------------------------------------------------------------
    def as_parameters(self) -> ReaxFFParameters:
        """The current force field (all elements of the original file).

        Entries of the trained elements carry the current values; the rest
        is copied unchanged.  Shared records stay shared.
        """
        memo: dict[int, Any] = {}
        ff = copy.deepcopy(self.forcefield, memo)
        values = {
            name: parameter.detach().cpu().numpy()
            for name, parameter in self.ffield_params.items()
        }
        ff.general = self._general().detach().cpu().numpy().copy()
        for row, symbol in enumerate(self.symbols):
            record = ff.atoms[symbol]
            for column, name in enumerate(_ATOM_TRAINED):
                record[name] = float(values["atom"][row, column])
            if record["mass"] < 21.0:
                record["valency_val"] = record["valency_boc"]
        for section, rows in self._rows.items():
            fields = _FIELDS[section]
            for row, original in enumerate(rows):
                record = memo[id(original)]
                for column, name in enumerate(fields):
                    record[name] = float(values[section][row, column])
        return ff

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> ReaxFF:
        """Plain :class:`ReaxFF` holding the current trained force field."""
        options: dict[str, Any] = {
            "charges": self.charge_mode,
            "bond_cut": self.bond_cut,
            "hbond_cut": self.hbond_cut,
            "nonb_cut": None,
            "thb_cut": self.thb_cut,
            "thb_cutsq": self.thb_cutsq,
            "charge_response": self.charge_response,
            "solver_method": self.solver_method,
            "cg_threshold": self.cg_threshold,
            "backend": backend,
            "dtype": dtype,
            "device": device,
            "builder": self.builder,
            "skin": self.skin,
            "element_map": self._element_map,
        }
        options.update(kwargs)
        return ReaxFF(self.as_parameters(), **options)
