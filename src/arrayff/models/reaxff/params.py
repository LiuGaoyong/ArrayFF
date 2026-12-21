"""ReaxFF parameter tables for the elements present in a structure.

The tables follow LAMMPS ``reaxff_ffield.cpp``: two-body parameters are
mixed from the atom parameters and then overridden by the positive values of
the off-diagonal section.  Arrays are indexed by the compact species index
``0..S-1`` of :class:`~arrayff.core.system.System`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from arrayff.io.reaxff_ffield import (
    ANGLE_FIELDS,
    BOND_FIELDS,
    HBOND_FIELDS,
    TORSION_FIELDS,
    ReaxFFParameters,
)

__all__ = ["GP", "bond_radius", "element_tables"]


class GP:
    """Indices of the general parameters (``gp.l`` in LAMMPS)."""

    p_boc1 = 0
    p_boc2 = 1
    p_coa2 = 2
    p_trip4 = 3
    p_trip3 = 4
    p_lp3 = 5  # C2 correction (kc2)
    p_ovun6 = 6
    p_trip2 = 7
    p_ovun7 = 8
    p_ovun8 = 9
    p_trip1 = 10
    swa = 11
    swb = 12
    p_val6 = 14
    p_lp1 = 15
    p_val9 = 16
    p_val10 = 17
    p_pen2 = 19
    p_pen3 = 20
    p_pen4 = 21
    p_tor2 = 23
    p_tor3 = 24
    p_tor4 = 25
    p_cot2 = 27
    p_vdw1 = 28
    bo_cut = 29  # bond order cutoff * 100
    p_coa4 = 30
    p_ovun4 = 31
    p_ovun3 = 32
    p_val8 = 33
    triple_bond = 37
    p_coa3 = 38


_ATOM_NAMES = (
    "r_s", "valency", "mass", "r_vdw", "epsilon", "gamma", "r_pi",
    "valency_e", "alpha", "gamma_w", "valency_boc", "p_ovun5", "chi", "eta",
    "p_hbond", "r_pi_pi", "p_lp2", "b_o_131", "b_o_132", "b_o_133",
    "p_ovun2", "p_val3", "valency_val", "p_val5", "rcore2", "ecore2",
    "acore2",
)  # fmt: skip


def _clean(array: np.ndarray) -> np.ndarray:
    """Unused mixed parameters can be NaN (``sqrt`` of negative values).

    NaN in a masked-out branch would still poison gradients, so they are
    zeroed; LAMMPS never reads them either.
    """
    return np.nan_to_num(np.asarray(array, dtype=float), nan=0.0)


def element_tables(
    ff: ReaxFFParameters, symbols: Sequence[str]
) -> dict[str, dict[str, np.ndarray]]:
    """Per element, pair, angle, torsion and H-bond tables (numpy)."""
    missing = [s for s in symbols if s not in ff.atoms]
    if missing:
        raise KeyError(
            f"ReaxFF force field has no parameters for {missing}; "
            f"elements: {list(ff.elements)}"
        )
    size = len(symbols)
    atom = {
        name: np.array([ff.atoms[s][name] for s in symbols], dtype=float)
        for name in _ATOM_NAMES
    }
    atom["nlp_opt"] = 0.5 * (atom["valency_e"] - atom["valency"])
    atom["heavy"] = atom["mass"] > 21.0
    atom["carbon"] = np.array([s == "C" for s in symbols])
    atom["hydrogen_type"] = atom["p_hbond"].astype(np.int64)

    def outer(fn, name_i, name_j=None):
        a = atom[name_i]
        b = atom[name_j or name_i]
        with np.errstate(invalid="ignore"):
            return fn(a[:, None], b[None, :])

    def mean(a, b):
        return 0.5 * (a + b)

    def geometric(a, b):
        return np.sqrt(a * b)

    pair: dict[str, np.ndarray] = {
        "r_s": outer(mean, "r_s"),
        "r_p": outer(mean, "r_pi"),
        "r_pp": outer(mean, "r_pi_pi"),
        "p_boc3": outer(geometric, "b_o_132"),
        "p_boc4": outer(geometric, "b_o_131"),
        "p_boc5": outer(geometric, "b_o_133"),
        "D": outer(geometric, "epsilon"),
        "alpha": outer(geometric, "alpha"),
        "r_vdW": 2.0 * outer(geometric, "r_vdw"),
        "gamma_w": outer(geometric, "gamma_w"),
        "rcore": outer(geometric, "rcore2"),
        "ecore": outer(geometric, "ecore2"),
        "acore": outer(geometric, "acore2"),
    }
    for a, sa in enumerate(symbols):
        for b, sb in enumerate(symbols):
            record = ff.offdiagonal.get((sa, sb))
            if record is None:
                continue
            for name, key, factor in (
                ("D", "D", 1.0),
                ("r_vdW", "r_vdW", 2.0),
                ("alpha", "alpha", 1.0),
                ("r_s", "r_s", 1.0),
                ("r_p", "r_p", 1.0),
                ("r_pp", "r_pp", 1.0),
            ):
                if record[key] > 0.0:
                    pair[name][a, b] = factor * record[key]
    bond_names = [n for n in BOND_FIELDS if n is not None]
    for name in bond_names:
        pair[name] = np.zeros((size, size))
    for a, sa in enumerate(symbols):
        for b, sb in enumerate(symbols):
            record = ff.bonds.get((sa, sb))
            if record is not None:
                for name in bond_names:
                    pair[name][a, b] = record[name]
    pair = {name: _clean(value) for name, value in pair.items()}
    positive = {k: atom[k] > 0.0 for k in ("r_s", "r_pi", "r_pi_pi")}
    pair["has_sigma"] = positive["r_s"][:, None] & positive["r_s"][None, :]
    pair["has_pi"] = positive["r_pi"][:, None] & positive["r_pi"][None, :]
    pair["has_pipi"] = (
        positive["r_pi_pi"][:, None] & positive["r_pi_pi"][None, :]
    )
    mass = atom["mass"]
    carbon_oxygen = (mass[:, None] == 12.0) & (mass[None, :] == 15.999)
    pair["triple_bond"] = (
        carbon_oxygen | carbon_oxygen.T | (int(ff.general[GP.triple_bond]) == 2)
    )

    counts = [
        len(ff.angles.get((si, sj, sk), []))
        for si in symbols
        for sj in symbols
        for sk in symbols
    ]
    width = max(1, max(counts, default=0))
    angle = {name: np.zeros((size, size, size, width)) for name in ANGLE_FIELDS}
    angle_active = np.zeros((size, size, size, width), dtype=bool)
    torsion = {name: np.zeros((size,) * 4) for name in TORSION_FIELDS}
    torsion_present = np.zeros((size,) * 4, dtype=bool)
    hbond: dict[str, np.ndarray] = {
        name: np.zeros((size,) * 3) for name in HBOND_FIELDS
    }
    for i, si in enumerate(symbols):
        for j, sj in enumerate(symbols):
            for k, sk in enumerate(symbols):
                for c, record in enumerate(ff.angles.get((si, sj, sk), [])):
                    for name in ANGLE_FIELDS:
                        angle[name][i, j, k, c] = record[name]
                    angle_active[i, j, k, c] = abs(record["p_val1"]) > 0.001
                record = ff.hbonds.get((si, sj, sk))
                if record is not None:
                    for name in HBOND_FIELDS:
                        hbond[name][i, j, k] = record[name]
                for m, sm in enumerate(symbols):
                    record = ff.torsions.get((si, sj, sk, sm))
                    if record is not None:
                        torsion_present[i, j, k, m] = True
                        for name in TORSION_FIELDS:
                            torsion[name][i, j, k, m] = record[name]
    angle["active"] = angle_active
    torsion["present"] = torsion_present
    hbond["present"] = hbond["r0_hb"] > 0.0
    return {
        "atom": atom,
        "pair": pair,
        "angle": angle,
        "torsion": torsion,
        "hbond": hbond,
    }


def bond_radius(
    pair: dict[str, np.ndarray], bo_cut: float, bond_cut: float
) -> np.ndarray:
    """``(S, S)`` largest distance at which a pair can be bonded.

    A pair enters the ReaxFF bond list when its uncorrected bond order is at
    least ``bo_cut`` (and ``r <= bond_cut``); the uncorrected bond order
    decreases with distance, so the radius is found by bisection.
    """
    terms = []
    for flag, r0, p1, p2, scale in (
        ("has_sigma", "r_s", "p_bo1", "p_bo2", 1.0 + bo_cut),
        ("has_pi", "r_p", "p_bo3", "p_bo4", 1.0),
        ("has_pipi", "r_pp", "p_bo5", "p_bo6", 1.0),
    ):
        has = np.asarray(pair[flag], dtype=bool)
        safe_r0 = np.where(has, np.asarray(pair[r0], dtype=float), 1.0)
        terms.append(
            (
                has,
                np.where(has, np.asarray(pair[p1], dtype=float), 0.0),
                np.where(has, np.asarray(pair[p2], dtype=float), 1.0),
                safe_r0,
                scale,
            )
        )

    def raw(r: np.ndarray) -> np.ndarray:
        """Uncorrected bond order of every species pair at distances ``r``."""
        total = np.zeros_like(r)
        for has, p1, p2, r0, scale in terms:
            value = scale * np.exp(p1 * (r / r0) ** p2)
            total = total + np.where(has, value, 0.0)
        return total

    shape = np.shape(pair["r_s"])
    far = raw(np.full(shape, float(bond_cut))) >= bo_cut
    near = raw(np.full(shape, 1e-3)) >= bo_cut
    # Bisection of every pair at once.
    low = np.full(shape, 1e-3)
    high = np.full(shape, float(bond_cut))
    for _ in range(80):
        middle = 0.5 * (low + high)
        bonded = raw(middle) >= bo_cut
        low = np.where(bonded, middle, low)
        high = np.where(bonded, high, middle)
    radius = np.where(near, high, 0.0)
    return np.where(far, float(bond_cut), radius)
