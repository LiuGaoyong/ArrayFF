"""Lone pair, over- and under-coordination (``reaxff_multi_body.cpp``)."""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import Adjoint, BondState
from arrayff.models.reaxff.params import GP

__all__ = ["coordination", "lone_pair"]


def lone_pair(
    system: System,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    adjoint: Adjoint | None = None,
) -> Any:
    """Lone pair energy plus the C2 correction for carbon-carbon bonds."""
    atom, gp = params["atom"], params["gp"]
    species = system.species
    delta_lp = state.delta_lp
    p_lp2 = atom["p_lp2"][species]
    exp_lp = do("exp", -75.0 * delta_lp)
    energy = do("sum", p_lp2 * delta_lp / (1.0 + exp_lp))
    p_lp3 = gp[GP.p_lp3]
    source = topology.bond_source
    carbon = do(
        "logical_and", atom["carbon"][state.si], atom["carbon"][state.sj]
    )
    di = state.delta[source]
    vov3 = state.bo - di - 0.040 * di**4
    on = do("logical_and", carbon, vov3 > 3.0)
    c2 = do("where", on, p_lp3 * (vov3 - 3.0) ** 2, 0.0)
    correction = do("where", p_lp3 > 0.001, do("sum", c2), 0.0)
    if adjoint is not None:
        inv = 1.0 / (1.0 + exp_lp)
        adjoint.add(
            "delta_lp", p_lp2 * (inv + 75.0 * delta_lp * exp_lp * inv * inv)
        )
        d_vov3 = do(
            "where",
            do("logical_and", on, p_lp3 > 0.001),
            2.0 * p_lp3 * (vov3 - 3.0),
            0.0,
        )
        adjoint.add("bo", d_vov3)
        adjoint.scatter("total", -d_vov3 * (1.0 + 0.16 * di**3), source)
    return energy + correction


def coordination(
    system: System,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    adjoint: Adjoint | None = None,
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
    neighbour = state.delta[target] - dfvl[source] * state.delta_lp_temp[target]
    pis = state.bo_pi + state.bo_pi2
    sum_ovun2 = segment_sum(neighbour * pis, source, n)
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
    p_ovun5 = atom["p_ovun5"][species]
    under = -p_ovun5 * (1.0 - exp_ovun6) * inv_exp_ovun2n * inv_exp_ovun8
    if adjoint is not None:
        dinv2 = -inv_exp_ovun2 * inv_exp_ovun2 * exp_ovun2 * p_ovun2
        d_over = sum_ovun1 * (
            dlpvi * inv_exp_ovun2
            - delta_lpcorr * dlpvi * dlpvi * inv_exp_ovun2
            + delta_lpcorr * dlpvi * dinv2
        )
        d_inv2n = p_ovun2 * inv_exp_ovun2n * (1.0 - inv_exp_ovun2n)
        d_under = -p_ovun5 * inv_exp_ovun8 * (
            -gp[GP.p_ovun6] * exp_ovun6 * inv_exp_ovun2n
            + (1.0 - exp_ovun6) * d_inv2n
        )
        g_corr = d_over + d_under
        g_s1 = delta_lpcorr * dlpvi * inv_exp_ovun2
        dinv8 = -inv_exp_ovun8 * inv_exp_ovun8 * exp_ovun8 * gp[GP.p_ovun8]
        dinv1 = -inv_exp_ovun1 * inv_exp_ovun1 * exp_ovun1 * gp[GP.p_ovun4]
        g_s2 = (
            g_corr * (-dfvl * state.delta_lp_temp * dinv1)
            - p_ovun5 * (1.0 - exp_ovun6) * inv_exp_ovun2n * dinv8
        )
        g_lpt = g_corr * (-dfvl * inv_exp_ovun1)
        g_s2_bond = g_s2[source]
        adjoint.add(
            "bo", g_s1[source] * pair["p_ovun1"][si, sj] * pair["De_s"][si, sj]
        )
        adjoint.add("bo_pi", g_s2_bond * neighbour)
        adjoint.add("bo_pi2", g_s2_bond * neighbour)
        adjoint.add("total", g_corr)
        adjoint.scatter("total", g_s2_bond * pis, target)
        heavy = atom["heavy"][species]
        adjoint.add("delta_lp", do("where", heavy, 0.0, g_lpt))
        adjoint.scatter(
            "delta_lp",
            do("where", heavy[target], 0.0, -g_s2_bond * dfvl[source] * pis),
            target,
        )
    return do("sum", over + under)
