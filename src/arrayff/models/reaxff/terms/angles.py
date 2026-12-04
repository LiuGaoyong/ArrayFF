"""Valence angle, penalty and coalition energies.

Follows LAMMPS ``reaxff_valence_angles.cpp``; each unordered pair of bonds of
the centre ``j`` contributes once.
"""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import BondState, safe_power
from arrayff.models.reaxff.params import GP

__all__ = ["bond_angle", "valence_angles"]

#: Cosines are kept inside (-1, 1) so that arccos has finite derivatives.
_COS_LIMIT = 1.0 - 1e-12

#: LAMMPS converts the equilibrium angle with pi truncated to 3.14159265;
#: the exact value shifts angle energies by ~1e-8 eV.
_PI = 3.14159265


def bond_angle(first: Any, second: Any) -> tuple[Any, Any]:
    """``(cos, angle)`` between two ``(T, 3)`` bond vectors."""
    dot = do("sum", first * second, axis=-1)
    norms = do("sqrt", do("sum", first * first, axis=-1)) * do(
        "sqrt", do("sum", second * second, axis=-1)
    )
    cos = do("clip", dot / norms, -_COS_LIMIT, _COS_LIMIT)
    return cos, do("arccos", cos)


def valence_angles(
    system: System,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    *,
    thb_cut: float,
    thb_cutsq: float,
) -> dict[str, Any]:
    """Return ``{"angle", "penalty", "coalition"}`` energies."""
    atom, gp = params["atom"], params["gp"]
    table = params["angle"]
    species = system.species
    n = system.n_atoms
    source = topology.bond_source
    angles = topology.angles

    # Per centre: sum of pi bond orders and the product of exp(-BO^8).
    sbo_p = segment_sum(state.bo_pi + state.bo_pi2, source, n)
    bo8 = state.bo**8
    prod_sbo = do("exp", -segment_sum(bo8, source, n))
    p_val8 = gp[GP.p_val8]
    vlpadj = do("where", state.vlpex >= 0.0, 0.0 * state.nlp, state.nlp)
    sbo = sbo_p + (1.0 - prod_sbo) * (-state.delta_boc - p_val8 * vlpadj)
    p_val9 = gp[GP.p_val9]
    low = do("logical_and", sbo > 0.0, sbo <= 1.0)
    mid = do("logical_and", sbo > 1.0, sbo < 2.0)
    sbo2 = do(
        "where",
        low,
        safe_power(sbo, p_val9, low),
        do(
            "where",
            mid,
            2.0 - safe_power(2.0 - sbo, p_val9, mid),
            do("where", sbo >= 2.0, 2.0, 0.0),
        ),
    )
    expval6 = do("exp", gp[GP.p_val6] * state.delta_boc)

    j = angles.center
    a, b = angles.edge_first, angles.edge_second
    bo_ij, bo_jk = state.bo[a], state.bo[b]
    boa_ij, boa_jk = bo_ij - thb_cut, bo_jk - thb_cut
    active = do(
        "logical_and",
        do("logical_and", boa_ij > 0.0, boa_jk > 0.0),
        bo_ij * bo_jk > thb_cutsq,
    )
    _, theta = bond_angle(state.vectors[a], state.vectors[b])
    si = species[angles.first]
    sj = species[j]
    sk = species[angles.second]
    p_val3 = atom["p_val3"][sj]
    p_val5 = atom["p_val5"][sj]
    delta_boc = state.delta_boc[j]

    total = {"angle": 0.0, "penalty": 0.0, "coalition": 0.0}
    width = table["active"].shape[-1]
    for c in range(width):
        entry = {name: value[si, sj, sk, c] for name, value in table.items()}
        on = do("logical_and", active, entry["active"])
        p_val4 = entry["p_val4"]
        f7_ij = 1.0 - do("exp", -p_val3 * safe_power(boa_ij, p_val4, on))
        f7_jk = 1.0 - do("exp", -p_val3 * safe_power(boa_jk, p_val4, on))
        expval7 = do("exp", -entry["p_val7"] * delta_boc)
        f8 = p_val5 - (p_val5 - 1.0) * (2.0 + expval6[j]) / (
            1.0 + expval6[j] + expval7
        )
        theta_0 = (
            180.0
            - entry["theta_00"]
            * (1.0 - do("exp", -gp[GP.p_val10] * (2.0 - sbo2[j])))
        ) * (_PI / 180.0)
        expval2theta = do("exp", -entry["p_val2"] * (theta_0 - theta) ** 2)
        p_val1 = entry["p_val1"]
        expval12theta = do(
            "where",
            p_val1 >= 0.0,
            p_val1 * (1.0 - expval2theta),
            -p_val1 * expval2theta,
        )
        angle = f7_ij * f7_jk * f8 * expval12theta

        delta = state.delta[j]
        exp_pen3 = do("exp", -gp[GP.p_pen3] * delta)
        exp_pen4 = do("exp", gp[GP.p_pen4] * delta)
        f9 = (2.0 + exp_pen3) / (1.0 + exp_pen3 + exp_pen4)
        p_pen2 = gp[GP.p_pen2]
        penalty = (
            entry["p_pen1"]
            * f9
            * do("exp", -p_pen2 * (boa_ij - 2.0) ** 2)
            * do("exp", -p_pen2 * (boa_jk - 2.0) ** 2)
        )

        p_coa3, p_coa4 = gp[GP.p_coa3], gp[GP.p_coa4]
        exp_coa2 = do("exp", gp[GP.p_coa2] * state.delta_val[j])
        coalition = (
            entry["p_coa1"]
            / (1.0 + exp_coa2)
            * do("exp", -p_coa3 * (state.total[angles.first] - boa_ij) ** 2)
            * do("exp", -p_coa3 * (state.total[angles.second] - boa_jk) ** 2)
            * do("exp", -p_coa4 * (boa_ij - 1.5) ** 2)
            * do("exp", -p_coa4 * (boa_jk - 1.5) ** 2)
        )
        for name, value in (
            ("angle", angle),
            ("penalty", penalty),
            ("coalition", coalition),
        ):
            total[name] = total[name] + do("sum", do("where", on, value, 0.0))
    return total
