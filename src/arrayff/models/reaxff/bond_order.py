"""ReaxFF bond orders (LAMMPS ``reaxff_bond_orders.cpp``).

Uncorrected bond orders::

    BO'_s   = (1 + bo_cut) exp(p_bo1 (r / r_s)^p_bo2) - bo_cut
    BO'_pi  = exp(p_bo3 (r / r_p)^p_bo4)
    BO'_pi2 = exp(p_bo5 (r / r_pp)^p_bo6)

(a pair is a bond when the sum before subtracting ``bo_cut`` reaches
``bo_cut``), corrected with the over-coordination factor ``f1`` and the 1-3
factors ``f4 f5``::

    BO = BO' f1 f4 f5,   BO_pi = BO'_pi f1^2 f4 f5,   BO_s = BO - BO_pi - BO_pi2
"""

from __future__ import annotations

from typing import Any, NamedTuple

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System
from arrayff.models.reaxff.params import GP
from arrayff.neighbors.pairs import PairView

__all__ = ["BondState", "bond_state", "safe_power"]


class BondState(NamedTuple):
    """Per bond and per atom quantities shared by the energy terms."""

    vectors: Any  # (B, 3) bond vectors source -> target
    r: Any
    si: Any
    sj: Any
    bo: Any
    bo_s: Any
    bo_pi: Any
    bo_pi2: Any
    total: Any  # (N,) corrected total bond order
    delta: Any
    delta_e: Any
    delta_boc: Any
    delta_val: Any
    delta_lp: Any
    delta_lp_temp: Any
    nlp: Any
    vlpex: Any


def safe_power(base: Any, exponent: Any, valid: Any) -> Any:
    """``base ** exponent`` where ``valid``; 0 elsewhere, NaN-free gradients."""
    safe = do("where", valid, base, 1.0)
    return do("where", valid, safe**exponent, 0.0)


def bond_state(
    system: System,
    view: PairView,
    topology: Any,
    params: dict[str, Any],
    *,
    bond_cut: float,
) -> BondState:
    atom, pair, gp = params["atom"], params["pair"], params["gp"]
    species = system.species
    n = system.n_atoms
    edge = topology.bond_edge
    source, target = topology.bond_source, topology.bond_target
    vectors = view.vectors[edge]
    r = view.r[edge]
    si, sj = species[source], species[target]
    bo_cut = 0.01 * gp[GP.bo_cut]

    def term(flag: str, r0: str, p1: str, p2: str) -> Any:
        has = pair[flag][si, sj]
        ratio = r / do("where", has, pair[r0][si, sj], 1.0)
        value = do("exp", pair[p1][si, sj] * ratio ** pair[p2][si, sj])
        return do("where", has, value, 0.0)

    raw_s = (1.0 + bo_cut) * term("has_sigma", "r_s", "p_bo1", "p_bo2")
    raw_pi = term("has_pi", "r_p", "p_bo3", "p_bo4")
    raw_pi2 = term("has_pipi", "r_pp", "p_bo5", "p_bo6")
    raw = raw_s + raw_pi + raw_pi2
    bonded = do("logical_and", raw >= bo_cut, r <= bond_cut)
    bo_p = do("where", bonded, raw - bo_cut, 0.0)
    bo_pi_p = do("where", bonded, raw_pi, 0.0)
    bo_pi2_p = do("where", bonded, raw_pi2, 0.0)

    total_p = segment_sum(bo_p, source, n)
    deltap = total_p - atom["valency"][species]
    deltap_boc = total_p - atom["valency_val"][species]

    # Over-coordination correction f1.
    p_boc1, p_boc2 = gp[GP.p_boc1], gp[GP.p_boc2]
    dpi, dpj = deltap[source], deltap[target]
    val_i, val_j = atom["valency"][si], atom["valency"][sj]
    f2 = do("exp", -p_boc1 * dpi) + do("exp", -p_boc1 * dpj)
    f3 = (
        -1.0
        / p_boc2
        * do(
            "log",
            0.5 * (do("exp", -p_boc2 * dpi) + do("exp", -p_boc2 * dpj)),
        )
    )
    f1 = 0.5 * (
        (val_i + f2) / (val_i + f2 + f3) + (val_j + f2) / (val_j + f2 + f3)
    )
    f1 = do("where", pair["ovc"][si, sj] >= 0.001, f1, 1.0)

    # 1-3 bond order corrections f4 f5.
    p_boc3 = pair["p_boc3"][si, sj]
    p_boc4 = pair["p_boc4"][si, sj]
    p_boc5 = pair["p_boc5"][si, sj]
    squared = p_boc4 * bo_p * bo_p
    f4 = 1.0 / (
        1.0 + do("exp", -(squared - deltap_boc[source]) * p_boc3 + p_boc5)
    )
    f5 = 1.0 / (
        1.0 + do("exp", -(squared - deltap_boc[target]) * p_boc3 + p_boc5)
    )
    f45 = do("where", pair["v13cor"][si, sj] >= 0.001, f4 * f5, 1.0)

    bo = bo_p * f1 * f45
    bo_pi = bo_pi_p * f1 * f1 * f45
    bo_pi2 = bo_pi2_p * f1 * f1 * f45
    bo_s = bo - (bo_pi + bo_pi2)

    def neglect(value: Any) -> Any:
        return do("where", value < 1e-10, 0.0, value)

    bo, bo_s = neglect(bo), neglect(bo_s)
    bo_pi, bo_pi2 = neglect(bo_pi), neglect(bo_pi2)

    total = segment_sum(bo, source, n)
    delta = total - atom["valency"][species]
    delta_e = total - atom["valency_e"][species]
    delta_boc = total - atom["valency_boc"][species]
    delta_val = total - atom["valency_val"][species]
    half = do("trunc", delta_e / 2.0)
    vlpex = delta_e - 2.0 * half
    explp1 = do("exp", -gp[GP.p_lp1] * (2.0 + vlpex) ** 2)
    nlp = explp1 - half
    nlp_opt = atom["nlp_opt"][species]
    delta_lp = nlp_opt - nlp
    heavy = atom["heavy"][species]
    delta_lp_temp = do("where", heavy, 0.0 * nlp, delta_lp)
    return BondState(
        vectors=vectors,
        r=r,
        si=si,
        sj=sj,
        bo=bo,
        bo_s=bo_s,
        bo_pi=bo_pi,
        bo_pi2=bo_pi2,
        total=total,
        delta=delta,
        delta_e=delta_e,
        delta_boc=delta_boc,
        delta_val=delta_val,
        delta_lp=delta_lp,
        delta_lp_temp=delta_lp_temp,
        nlp=nlp,
        vlpex=vlpex,
    )
