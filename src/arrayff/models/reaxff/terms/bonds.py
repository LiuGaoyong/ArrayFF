"""Bond energy (LAMMPS ``reaxff_bonds.cpp``)."""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do
from arrayff.models.reaxff.bond_order import BondState, safe_power
from arrayff.models.reaxff.params import GP

__all__ = ["bond_energy"]


def bond_energy(state: BondState, topology: Any, params: dict[str, Any]) -> Any:
    """Sigma/pi/pipi bond energy plus triple-bond stabilisation.

    Directed bonds come in both directions, hence the factor 1/2.
    """
    pair, gp = params["pair"], params["gp"]
    si, sj = state.si, state.sj
    power = safe_power(state.bo_s, pair["p_be2"][si, sj], state.bo_s > 0.0)
    energy = (
        -pair["De_s"][si, sj]
        * state.bo_s
        * do("exp", pair["p_be1"][si, sj] * (1.0 - power))
        - pair["De_p"][si, sj] * state.bo_pi
        - pair["De_pp"][si, sj] * state.bo_pi2
    )
    source, target = topology.bond_source, topology.bond_target
    bo = state.bo
    exphu = do("exp", -gp[GP.p_trip2] * (bo - 2.5) ** 2)
    exphua = do("exp", -gp[GP.p_trip4] * (state.total[source] - bo))
    exphub = do("exp", -gp[GP.p_trip4] * (state.total[target] - bo))
    exphuov = do(
        "exp", gp[GP.p_trip3] * (state.delta[source] + state.delta[target])
    )
    triple = gp[GP.p_trip1] * exphu / (1.0 + 25.0 * exphuov) * (exphua + exphub)
    stabilised = do("logical_and", bo >= 1.0, pair["triple_bond"][si, sj])
    energy = energy + do("where", stabilised, triple, 0.0)
    return 0.5 * do("sum", energy)
