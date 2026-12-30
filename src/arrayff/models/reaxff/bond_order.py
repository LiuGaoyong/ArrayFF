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

from typing import Any, ClassVar, NamedTuple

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

    #: Rows of each channel: ``"bonds"``, ``"atoms"`` or ``"edges"``.
    SIZES: ClassVar[dict[str, str]] = {
        "bo": "bonds",
        "bo_s": "bonds",
        "bo_pi": "bonds",
        "bo_pi2": "bonds",
        "total": "atoms",
        "delta_lp": "atoms",
        "nlp": "atoms",
        "bond_vec": "bonds",
        "edge_vec": "edges",
        "edge_r": "edges",
    }

    def __init__(self, n_atoms: int, n_bonds: int, n_edges: int) -> None:
        self.n_atoms = n_atoms
        self.n_bonds = n_bonds
        self.n_edges = n_edges
        self.parts: dict[str, list[Any]] = {name: [] for name in self.CHANNELS}
        #: ``(values, index)`` summed onto the channel rows by :meth:`sum`.
        self.pending: dict[str, list[tuple[Any, Any]]] = {
            name: [] for name in self.CHANNELS
        }

    def add(self, channel: str, value: Any) -> None:
        self.parts[channel].append(value)

    def scatter(self, channel: str, values: Any, index: Any) -> None:
        """Add ``values`` summed onto the rows ``index`` of ``channel``.

        Every scatter of a channel is concatenated into one segment sum
        when the channel is read, instead of one sum per term.
        """
        self.pending[channel].append((values, index))

    def rows(self, channel: str) -> int:
        size = self.SIZES[channel]
        if size == "atoms":
            return self.n_atoms
        if size == "bonds":
            return self.n_bonds
        return self.n_edges

    def scattered(self, channel: str) -> tuple[Any, Any] | None:
        """Concatenated ``(values, index)`` of the pending scatters."""
        pending = self.pending[channel]
        if not pending:
            return None
        if len(pending) == 1:
            return pending[0]
        values = do("concatenate", [v for v, _ in pending], axis=0)
        index = do("concatenate", [i for _, i in pending], axis=0)
        return values, index

    def to_bonds(self, values: Any, index: Any) -> Any:
        """Sum ``values`` of angles / torsions onto the bonds ``index``."""
        return segment_sum(values, index, self.n_bonds)

    def to_atoms(self, values: Any, index: Any) -> Any:
        return segment_sum(values, index, self.n_atoms)

    def to_edges(self, values: Any, index: Any) -> Any:
        return segment_sum(values, index, self.n_edges)

    def sum(self, channel: str, like: Any) -> Any:
        """Sum of ``channel`` (zeros shaped like ``like`` when empty)."""
        values = list(self.parts[channel])
        scattered = self.scattered(channel)
        if scattered is not None:
            data, index = scattered
            values.append(segment_sum(data, index, self.rows(channel)))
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
    keep: bool = True,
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

    #: ``d raw / dr`` factor ``p1 q (r / r0)^q / r`` of every channel.
    slopes: list[Any] = []

    def term(flag: str, r0: str, p1: str, p2: str) -> Any:
        has = pair[flag][si, sj]
        ratio = r / do("where", has, pair[r0][si, sj], 1.0)
        power, scale = pair[p2][si, sj], pair[p1][si, sj]
        scaled = scale * ratio**power
        if keep:
            slopes.append(do("where", has, scaled * power / r, 0.0))
        return do("where", has, do("exp", scaled), 0.0)

    raw_s = (1.0 + bo_cut) * term("has_sigma", "r_s", "p_bo1", "p_bo2")
    zero_b = 0.0 * r
    if params.get("has_any_pi", True):
        raw_pi = term("has_pi", "r_p", "p_bo3", "p_bo4")
    else:
        raw_pi = zero_b
        if keep:
            slopes.append(zero_b)
    if params.get("has_any_pipi", True):
        raw_pi2 = term("has_pipi", "r_pp", "p_bo5", "p_bo6")
    else:
        raw_pi2 = zero_b
        if keep:
            slopes.append(zero_b)
    raw = raw_s + raw_pi + raw_pi2
    bonded = do("logical_and", raw >= bo_cut, r <= bond_cut)
    bo_p = do("where", bonded, raw - bo_cut, 0.0)
    bo_pi_p = do("where", bonded, raw_pi, 0.0)
    bo_pi2_p = do("where", bonded, raw_pi2, 0.0)

    total_p = segment_sum(bo_p, source, n)
    deltap = total_p - atom["valency"][species]
    deltap_boc = total_p - atom["valency_val"][species]

    # Over-coordination correction f1 (stabilized against exp overflow in f32).
    p_boc1, p_boc2 = gp[GP.p_boc1], gp[GP.p_boc2]
    dpi, dpj = deltap[source], deltap[target]
    val_i, val_j = atom["valency"][si], atom["valency"][sj]
    b_i, b_j = -p_boc1 * dpi, -p_boc1 * dpj
    b_max = do("maximum", do("maximum", b_i, b_j), 0.0 * b_i)
    e0 = do("exp", -b_max)
    e1i_s, e1j_s = do("exp", b_i - b_max), do("exp", b_j - b_max)
    a_i, a_j = -p_boc2 * dpi, -p_boc2 * dpj
    a_max = do("maximum", a_i, a_j)
    e2i_s = do("exp", a_i - a_max)
    e2j_s = do("exp", a_j - a_max)
    f2_s = e1i_s + e1j_s
    f3 = -1.0 / p_boc2 * (a_max + do("log", 0.5 * (e2i_s + e2j_s)))
    num_i = e0 * val_i + f2_s
    num_j = e0 * val_j + f2_s
    den_i = num_i + e0 * f3
    den_j = num_j + e0 * f3
    f1 = 0.5 * (num_i / den_i + num_j / den_j)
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
    parts: dict[str, Any] = (
        {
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
            "slopes": slopes,
            "overcoordination": (
                e0,
                e1i_s,
                e1j_s,
                e2i_s,
                e2j_s,
                num_i,
                num_j,
                den_i,
                den_j,
                f3,
            ),
        }
        if keep
        else {}
    )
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
    pair, gp = params["pair"], params["gp"]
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

    # f1 from deltap of both ends (overflow-safe scaled intermediates).
    p_boc1 = gp[GP.p_boc1]
    e0, e1i_s, e1j_s, e2i, e2j, num_i, num_j, den_i, den_j, f3 = parts[
        "overcoordination"
    ]
    inv_den_i2 = 1.0 / (den_i * den_i)
    inv_den_j2 = 1.0 / (den_j * den_j)
    df1_df2s = 0.5 * (e0 * f3) * (inv_den_i2 + inv_den_j2)
    df1_df3 = -0.5 * e0 * (num_i * inv_den_i2 + num_j * inv_den_j2)
    g_f1 = do("where", pair["ovc"][si, sj] >= 0.001, g_f1, 0.0)
    g_f2s, g_f3 = g_f1 * df1_df2s, g_f1 * df1_df3
    share = 1.0 / (e2i + e2j)
    g_dpi = g_f2s * (-p_boc1 * e1i_s) + g_f3 * e2i * share
    g_dpj = g_f2s * (-p_boc1 * e1j_s) + g_f3 * e2j * share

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
    g_total_p = segment_sum(
        do("concatenate", [g_dpi + g_dbi, g_dpj + g_dbj], axis=0),
        do("concatenate", [source, target], axis=0),
        n,
    )
    g_bo_p = g_bo_p + g_total_p[source]

    # Uncorrected bond orders exp(p (r / r0)^q) of the bond length.
    bonded = parts["bonded"]
    g_raw_s = do("where", bonded, g_bo_p, 0.0)
    g_raw_pi = do("where", bonded, g_bo_p + g_bo_pi_p, 0.0)
    g_raw_pi2 = do("where", bonded, g_bo_p + g_bo_pi2_p, 0.0)

    slope_s, slope_pi, slope_pi2 = parts["slopes"]
    g_r = (
        g_raw_s * parts["raw_s"] * slope_s
        + g_raw_pi * parts["raw_pi"] * slope_pi
        + g_raw_pi2 * parts["raw_pi2"] * slope_pi2
    )
    g_bond = g_r[:, None] * state.vectors / r[:, None] + adjoint.sum(
        "bond_vec", state.vectors
    )
    g_edge = segment_sum(g_bond, topology.bond_edge, adjoint.n_edges)
    g_edge = g_edge + adjoint.sum("edge_vec", view.vectors)
    g_edge_r = adjoint.sum("edge_r", view.r)
    return g_edge + (g_edge_r / view.r)[:, None] * view.vectors
