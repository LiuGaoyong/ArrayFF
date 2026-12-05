"""ReaxFF bond orders (LAMMPS ``reaxff_bond_orders.cpp``).

Uncorrected bond orders::

    BO'_s   = (1 + bo_cut) exp(p_bo1 (r / r_s)^p_bo2) - bo_cut
    BO'_pi  = exp(p_bo3 (r / r_p)^p_bo4)
    BO'_pi2 = exp(p_bo5 (r / r_pp)^p_bo6)

(a pair is a bond when the sum before subtracting ``bo_cut`` reaches
``bo_cut``), corrected with the over-coordination factor ``f1`` and the 1-3
factors ``f4 f5``::

    BO = BO' f1 f4 f5,   BO_pi = BO'_pi f1^2 f4 f5,   BO_s = BO - BO_pi - BO_pi2

Analytic forces run the chain backwards (LAMMPS ``Cdbo`` / ``CdDelta``):
the energy terms add ``dE/dBO``, ``dE/dDelta`` and their direct geometric
derivatives to an :class:`Adjoint`; :func:`bond_order_backward` carries the
bond order part back through ``f1 f4 f5`` to the bond lengths.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System
from arrayff.models.reaxff.params import GP
from arrayff.neighbors.pairs import PairView

__all__ = [
    "Adjoint",
    "BondState",
    "bond_order_backward",
    "bond_state",
    "safe_power",
]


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
    #: Intermediates for :func:`bond_order_backward` (``keep=True`` only).
    parts: Any = None


class Adjoint:
    """Derivatives of the energy collected while the terms are evaluated.

    Each channel holds a list of contributions that :meth:`sum` adds up:

    - ``bo``, ``bo_s``, ``bo_pi``, ``bo_pi2``: ``(B,)`` per bond;
    - ``total``: ``(N,)`` per atom, the corrected total bond order (every
      ``Delta`` variant is ``total`` minus a constant);
    - ``delta_lp``, ``nlp``: ``(N,)``, resolved onto ``total`` at the end;
    - ``bond_vec``: ``(B, 3)`` direct derivative by the bond vectors;
    - ``edge_vec`` / ``edge_r``: ``(E, 3)`` / ``(E,)`` by pair vectors and
      distances of the full neighbour list.
    """

    CHANNELS = (
        "bo",
        "bo_s",
        "bo_pi",
        "bo_pi2",
        "total",
        "delta_lp",
        "nlp",
        "bond_vec",
        "edge_vec",
        "edge_r",
    )

    def __init__(self, n_atoms: int, n_bonds: int, n_edges: int) -> None:
        self.n_atoms = n_atoms
        self.n_bonds = n_bonds
        self.n_edges = n_edges
        self.parts: dict[str, list[Any]] = {name: [] for name in self.CHANNELS}

    def add(self, channel: str, value: Any) -> None:
        self.parts[channel].append(value)

    def to_bonds(self, values: Any, index: Any) -> Any:
        """Sum ``values`` of angles / torsions onto the bonds ``index``."""
        return segment_sum(values, index, self.n_bonds)

    def to_atoms(self, values: Any, index: Any) -> Any:
        return segment_sum(values, index, self.n_atoms)

    def to_edges(self, values: Any, index: Any) -> Any:
        return segment_sum(values, index, self.n_edges)

    def sum(self, channel: str, like: Any) -> Any:
        """Sum of ``channel`` (zeros shaped like ``like`` when empty)."""
        values = self.parts[channel]
        if not values:
            return do("zeros_like", like)
        total = values[0]
        for value in values[1:]:
            total = total + value
        return total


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

    raw_bo = bo_p * f1 * f45
    raw_bo_pi = bo_pi_p * f1 * f1 * f45
    raw_bo_pi2 = bo_pi2_p * f1 * f1 * f45
    raw_bo_s = raw_bo - (raw_bo_pi + raw_bo_pi2)

    def neglect(value: Any) -> Any:
        return do("where", value < 1e-10, 0.0, value)

    bo, bo_s = neglect(raw_bo), neglect(raw_bo_s)
    bo_pi, bo_pi2 = neglect(raw_bo_pi), neglect(raw_bo_pi2)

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
    parts = {
        "raw_s": raw_s,
        "raw_pi": raw_pi,
        "raw_pi2": raw_pi2,
        "bonded": bonded,
        "bo_p": bo_p,
        "bo_pi_p": bo_pi_p,
        "bo_pi2_p": bo_pi2_p,
        "f1": f1,
        "f4": f4,
        "f5": f5,
        "f45": f45,
        "explp1": explp1,
        "kept": (raw_bo, raw_bo_s, raw_bo_pi, raw_bo_pi2),
    }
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
        parts=parts,
    )


def _kept(value: Any) -> Any:
    """``1`` where :func:`bond_state` keeps a bond order, ``0`` below 1e-10."""
    return do("where", value < 1e-10, 0.0, 1.0 + 0.0 * value)


def bond_order_backward(
    system: System,
    view: PairView,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    adjoint: Adjoint,
) -> Any:
    """``dE / d(pair vector)`` ``(E, 3)`` from the collected derivatives.

    ``adjoint`` holds ``dE/dBO`` (sigma, pi, pi-pi, total), ``dE/dDelta``
    and the direct geometric derivatives of every term; this resolves the
    lone pair chain onto the total bond order, carries the bond orders back
    through ``f1 f4 f5`` to the bond lengths, and returns the derivative by
    every pair-list vector.
    """
    atom, pair, gp = params["atom"], params["pair"], params["gp"]
    parts = state.parts
    n = system.n_atoms
    source, target = topology.bond_source, topology.bond_target
    si, sj = state.si, state.sj
    r = state.r

    # Lone pairs: nlp = exp(-p_lp1 (2 + vlpex)^2) - trunc(...), d vlpex = 1.
    dnlp = parts["explp1"] * (-2.0 * gp[GP.p_lp1] * (2.0 + state.vlpex))
    g_total = (
        adjoint.sum("total", state.total)
        + adjoint.sum("nlp", state.total) * dnlp
        - adjoint.sum("delta_lp", state.total) * dnlp
    )

    # Neglected bond orders and BO_s = BO - BO_pi - BO_pi2.
    kept_bo, kept_s, kept_pi, kept_pi2 = (_kept(v) for v in parts["kept"])
    g_s = adjoint.sum("bo_s", state.bo) * kept_s
    g_bo = (adjoint.sum("bo", state.bo) + g_total[source]) * kept_bo + g_s
    g_pi = adjoint.sum("bo_pi", state.bo) * kept_pi - g_s
    g_pi2 = adjoint.sum("bo_pi2", state.bo) * kept_pi2 - g_s

    # BO = BO' f1 f45, BO_pi = BO'_pi f1^2 f45.
    f1, f45 = parts["f1"], parts["f45"]
    bo_p, bo_pi_p, bo_pi2_p = parts["bo_p"], parts["bo_pi_p"], parts["bo_pi2_p"]
    pis = g_pi * bo_pi_p + g_pi2 * bo_pi2_p
    g_bo_p = g_bo * f1 * f45
    g_bo_pi_p = g_pi * f1 * f1 * f45
    g_bo_pi2_p = g_pi2 * f1 * f1 * f45
    g_f1 = g_bo * bo_p * f45 + 2.0 * f1 * f45 * pis
    g_f45 = g_bo * bo_p * f1 + f1 * f1 * pis

    # f1 from deltap of both ends.
    deltap = segment_sum(bo_p, source, n) - atom["valency"][system.species]
    p_boc1, p_boc2 = gp[GP.p_boc1], gp[GP.p_boc2]
    dpi, dpj = deltap[source], deltap[target]
    val_i, val_j = atom["valency"][si], atom["valency"][sj]
    e1i, e1j = do("exp", -p_boc1 * dpi), do("exp", -p_boc1 * dpj)
    e2i, e2j = do("exp", -p_boc2 * dpi), do("exp", -p_boc2 * dpj)
    f2 = e1i + e1j
    f3 = -1.0 / p_boc2 * do("log", 0.5 * (e2i + e2j))
    den_i, den_j = val_i + f2 + f3, val_j + f2 + f3
    df1_df2 = 0.5 * (f3 / (den_i * den_i) + f3 / (den_j * den_j))
    df1_df3 = -0.5 * ((val_i + f2) / (den_i * den_i) + (val_j + f2) / (
        den_j * den_j
    ))
    g_f1 = do("where", pair["ovc"][si, sj] >= 0.001, g_f1, 0.0)
    g_f2, g_f3 = g_f1 * df1_df2, g_f1 * df1_df3
    share = 1.0 / (e2i + e2j)
    g_dpi = g_f2 * (-p_boc1 * e1i) + g_f3 * e2i * share
    g_dpj = g_f2 * (-p_boc1 * e1j) + g_f3 * e2j * share

    # f4 f5: logistic in p_boc4 BO'^2 - deltap_boc of either end.
    g_f45 = do("where", pair["v13cor"][si, sj] >= 0.001, g_f45, 0.0)
    f4, f5 = parts["f4"], parts["f5"]
    p_boc3 = pair["p_boc3"][si, sj]
    p_boc4 = pair["p_boc4"][si, sj]
    g_x4 = g_f45 * f5 * (-f4 * (1.0 - f4))
    g_x5 = g_f45 * f4 * (-f5 * (1.0 - f5))
    g_bo_p = g_bo_p + (g_x4 + g_x5) * (-2.0 * p_boc3 * p_boc4 * bo_p)
    g_dbi = g_x4 * p_boc3
    g_dbj = g_x5 * p_boc3

    # deltap and deltap_boc are both sum(BO') minus a constant.
    g_total_p = segment_sum(g_dpi + g_dbi, source, n) + segment_sum(
        g_dpj + g_dbj, target, n
    )
    g_bo_p = g_bo_p + g_total_p[source]

    # Uncorrected bond orders exp(p (r / r0)^q) of the bond length.
    bonded = parts["bonded"]
    g_raw_s = do("where", bonded, g_bo_p, 0.0)
    g_raw_pi = do("where", bonded, g_bo_p + g_bo_pi_p, 0.0)
    g_raw_pi2 = do("where", bonded, g_bo_p + g_bo_pi2_p, 0.0)

    def slope(raw: Any, flag: str, r0: str, p1: str, p2: str) -> Any:
        has = pair[flag][si, sj]
        ratio = r / do("where", has, pair[r0][si, sj], 1.0)
        power = pair[p2][si, sj]
        value = raw * pair[p1][si, sj] * power * ratio**power / r
        return do("where", has, value, 0.0)

    g_r = (
        g_raw_s * slope(parts["raw_s"], "has_sigma", "r_s", "p_bo1", "p_bo2")
        + g_raw_pi * slope(parts["raw_pi"], "has_pi", "r_p", "p_bo3", "p_bo4")
        + g_raw_pi2
        * slope(parts["raw_pi2"], "has_pipi", "r_pp", "p_bo5", "p_bo6")
    )
    g_bond = g_r[:, None] * state.vectors / r[:, None] + adjoint.sum(
        "bond_vec", state.vectors
    )
    g_edge = segment_sum(g_bond, topology.bond_edge, adjoint.n_edges)
    g_edge = g_edge + adjoint.sum("edge_vec", view.vectors)
    g_edge_r = adjoint.sum("edge_r", view.r)
    return g_edge + (g_edge_r / view.r)[:, None] * view.vectors
