"""Bond energy (LAMMPS ``reaxff_bonds.cpp``)."""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do
from arrayff.models.reaxff.bond_order import Adjoint, BondState, safe_power
from arrayff.models.reaxff.params import GP

__all__ = ["bond_energy"]


def bond_energy(
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    adjoint: Adjoint | None = None,
) -> Any:
    """Sigma/pi/pipi bond energy plus triple-bond stabilisation.

    Directed bonds come in both directions, hence the factor 1/2.  With
    ``adjoint`` the derivatives by the bond orders and ``Delta`` are added.
    """
    pair, gp = params["pair"], params["gp"]
    si, sj = state.si, state.sj
    p_be1, p_be2 = pair["p_be1"][si, sj], pair["p_be2"][si, sj]
    power = safe_power(state.bo_s, p_be2, state.bo_s > 0.0)
    exp_be = do("exp", p_be1 * (1.0 - power))
    energy = (
        -pair["De_s"][si, sj] * state.bo_s * exp_be
        - pair["De_p"][si, sj] * state.bo_pi
        - pair["De_pp"][si, sj] * state.bo_pi2
    )
    source, target = topology.bond_source, topology.bond_target
    bo = state.bo
    p_trip4 = gp[GP.p_trip4]
    exphu = do("exp", -gp[GP.p_trip2] * (bo - 2.5) ** 2)
    exphua = do("exp", -p_trip4 * (state.total[source] - bo))
    exphub = do("exp", -p_trip4 * (state.total[target] - bo))
    exphuov = do(
        "exp", gp[GP.p_trip3] * (state.delta[source] + state.delta[target])
    )
    denominator = 1.0 + 25.0 * exphuov
    triple = gp[GP.p_trip1] * exphu / denominator * (exphua + exphub)
    stabilised = do("logical_and", bo >= 1.0, pair["triple_bond"][si, sj])
    energy = energy + do("where", stabilised, triple, 0.0)
    if adjoint is not None:
        adjoint.add(
            "bo_s",
            -0.5
            * pair["De_s"][si, sj]
            * exp_be
            * (1.0 - p_be1 * p_be2 * power),
        )
        adjoint.add("bo_pi", -0.5 * pair["De_p"][si, sj] + 0.0 * bo)
        adjoint.add("bo_pi2", -0.5 * pair["De_pp"][si, sj] + 0.0 * bo)
        scale = 0.5 * gp[GP.p_trip1] / denominator
        sum_ab = exphua + exphub
        d_bo = scale * exphu * (
            -2.0 * gp[GP.p_trip2] * (bo - 2.5) * sum_ab + p_trip4 * sum_ab
        )
        d_tot_s = -scale * exphu * p_trip4 * exphua
        d_tot_t = -scale * exphu * p_trip4 * exphub
        d_delta = -scale * exphu * sum_ab * 25.0 * gp[GP.p_trip3] * exphuov
        d_delta = d_delta / denominator

        def masked(value: Any) -> Any:
            return do("where", stabilised, value, 0.0)

        adjoint.add("bo", masked(d_bo))
        adjoint.add(
            "total",
            adjoint.to_atoms(masked(d_tot_s + d_delta), source)
            + adjoint.to_atoms(masked(d_tot_t + d_delta), target),
        )
    return 0.5 * do("sum", energy)
