"""Lone pair, over- and under-coordination (``reaxff_multi_body.cpp``)."""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import BondState
from arrayff.models.reaxff.params import GP

__all__ = ["coordination", "lone_pair"]


def lone_pair(
    system: System, state: BondState, topology: Any, params: dict[str, Any]
) -> Any:
    """Lone pair energy plus the C2 correction for carbon-carbon bonds."""
    atom, gp = params["atom"], params["gp"]
    species = system.species
    delta_lp = state.delta_lp
    energy = do(
        "sum",
        atom["p_lp2"][species] * delta_lp / (1.0 + do("exp", -75.0 * delta_lp)),
    )
    p_lp3 = gp[GP.p_lp3]
    source = topology.bond_source
    carbon = do(
        "logical_and", atom["carbon"][state.si], atom["carbon"][state.sj]
    )
    di = state.delta[source]
    vov3 = state.bo - di - 0.040 * di**4
    c2 = do(
        "where",
        do("logical_and", carbon, vov3 > 3.0),
        p_lp3 * (vov3 - 3.0) ** 2,
        0.0,
    )
    correction = do("where", p_lp3 > 0.001, do("sum", c2), 0.0)
    return energy + correction


def coordination(
    system: System, state: BondState, topology: Any, params: dict[str, Any]
) -> Any:
    """Over- plus under-coordination energy."""
    atom, pair, gp = params["atom"], params["pair"], params["gp"]
    species = system.species
    n = system.n_atoms
    source, target = topology.bond_source, topology.bond_target
    si, sj = state.si, state.sj
    dfvl = do("where", atom["heavy"][species], 0.0, 1.0)

    sum_ovun1 = segment_sum(
        pair["p_ovun1"][si, sj] * pair["De_s"][si, sj] * state.bo, source, n
    )
    sum_ovun2 = segment_sum(
        (state.delta[target] - dfvl[source] * state.delta_lp_temp[target])
        * (state.bo_pi + state.bo_pi2),
        source,
        n,
    )
    exp_ovun1 = gp[GP.p_ovun3] * do("exp", gp[GP.p_ovun4] * sum_ovun2)
    inv_exp_ovun1 = 1.0 / (1.0 + exp_ovun1)
    delta_lpcorr = state.delta - dfvl * state.delta_lp_temp * inv_exp_ovun1
    p_ovun2 = atom["p_ovun2"][species]
    exp_ovun2 = do("exp", p_ovun2 * delta_lpcorr)
    inv_exp_ovun2 = 1.0 / (1.0 + exp_ovun2)
    dlpvi = 1.0 / (delta_lpcorr + atom["valency"][species] + 1e-8)
    over = sum_ovun1 * delta_lpcorr * dlpvi * inv_exp_ovun2

    exp_ovun6 = do("exp", gp[GP.p_ovun6] * delta_lpcorr)
    exp_ovun8 = gp[GP.p_ovun7] * do("exp", gp[GP.p_ovun8] * sum_ovun2)
    inv_exp_ovun2n = 1.0 / (1.0 + 1.0 / exp_ovun2)
    inv_exp_ovun8 = 1.0 / (1.0 + exp_ovun8)
    under = (
        -atom["p_ovun5"][species]
        * (1.0 - exp_ovun6)
        * inv_exp_ovun2n
        * inv_exp_ovun8
    )
    return do("sum", over + under)
