"""Valence angle, penalty and coalition energies.

Follows LAMMPS ``reaxff_valence_angles.cpp``; each unordered pair of bonds of
the centre ``j`` contributes once.
"""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import Adjoint, BondState, safe_power
from arrayff.models.reaxff.params import GP

__all__ = [
    "bond_angle",
    "cos_gradient",
    "ratio_slope",
    "valence_angles",
]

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


def cos_gradient(
    first: Any,
    second: Any,
    limit: float = _COS_LIMIT,
    *,
    dot: Any = None,
    n1: Any = None,
    n2: Any = None,
) -> tuple[Any, Any, Any]:
    """``(cos, dcos/dfirst, dcos/dsecond)`` of the clipped cosine.

    The derivative is zero where the cosine is clipped, as for autodiff.
    """
    if dot is None:
        dot = do("sum", first * second, axis=-1)
    if n1 is None:
        n1 = do("sqrt", do("sum", first * first, axis=-1))
    if n2 is None:
        n2 = do("sqrt", do("sum", second * second, axis=-1))
    inv_n1n2 = 1.0 / (n1 * n2)
    raw = dot * inv_n1n2
    inside = do("logical_and", raw > -limit, raw < limit)
    weight = do("where", inside, inv_n1n2, 0.0)
    d_first = weight[:, None] * (
        second - (dot / (n1 * n1))[:, None] * first
    )
    d_second = weight[:, None] * (
        first - (dot / (n2 * n2))[:, None] * second
    )
    return do("clip", raw, -limit, limit), d_first, d_second


def ratio_slope(e_low: Any, e_high: Any, p_low: Any, p_high: Any) -> Any:
    """Slope of ``(2 + e_low) / (1 + e_low + e_high)``.

    ``e_low = exp(-p_low x)``, ``e_high = exp(p_high x)`` (``f9``, ``f11``).
    """
    denominator = 1.0 + e_low + e_high
    numerator = -p_low * e_low * denominator - (2.0 + e_low) * (
        -p_low * e_low + p_high * e_high
    )
    return numerator / (denominator * denominator)


def valence_angles(
    system: System,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    *,
    thb_cut: float,
    thb_cutsq: float,
    adjoint: Adjoint | None = None,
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
    first, second = angles.first, angles.second
    a, b = angles.edge_first, angles.edge_second
    bo_ij, bo_jk = state.bo[a], state.bo[b]
    boa_ij, boa_jk = bo_ij - thb_cut, bo_jk - thb_cut
    active = do(
        "logical_and",
        do("logical_and", boa_ij > 0.0, boa_jk > 0.0),
        bo_ij * bo_jk > thb_cutsq,
    )
    rows = active_indices(active)
    if rows is not None:
        if len(rows) == 0:
            zero_s = do("sum", bo_ij * 0.0)
            return {"angle": zero_s, "penalty": zero_s, "coalition": zero_s}
        j = j[rows]
        first = first[rows]
        second = second[rows]
        a = a[rows]
        b = b[rows]
        boa_ij = boa_ij[rows]
        boa_jk = boa_jk[rows]
        active = active[rows]
    v_a = state.vectors[a]
    v_b = state.vectors[b]
    r_a = state.r[a]
    r_b = state.r[b]
    dot_ab = do("sum", v_a * v_b, axis=-1)
    cos_ab = do("clip", dot_ab / (r_a * r_b), -_COS_LIMIT, _COS_LIMIT)
    theta = do("arccos", cos_ab)
    si = species[first]
    sj = species[j]
    sk = species[second]
    p_val3 = atom["p_val3"][sj]
    p_val5 = atom["p_val5"][sj]
    delta_boc = state.delta_boc[j]
    p_val6 = gp[GP.p_val6]
    p_val10 = gp[GP.p_val10]
    exp_val10 = do("exp", -p_val10 * (2.0 - sbo2[j]))
    delta = state.delta[j]
    exp_pen3 = do("exp", -gp[GP.p_pen3] * delta)
    exp_pen4 = do("exp", gp[GP.p_pen4] * delta)
    f9 = (2.0 + exp_pen3) / (1.0 + exp_pen3 + exp_pen4)
    p_pen2 = gp[GP.p_pen2]
    pen_ij = do("exp", -p_pen2 * (boa_ij - 2.0) ** 2)
    pen_jk = do("exp", -p_pen2 * (boa_jk - 2.0) ** 2)
    p_coa3, p_coa4 = gp[GP.p_coa3], gp[GP.p_coa4]
    exp_coa2 = do("exp", gp[GP.p_coa2] * state.delta_val[j])
    tot_i = state.total[first] - boa_ij
    tot_k = state.total[second] - boa_jk
    coa_base = do(
        "exp",
        -p_coa3 * (tot_i * tot_i + tot_k * tot_k)
        - p_coa4 * ((boa_ij - 1.5) ** 2 + (boa_jk - 1.5) ** 2),
    ) / (1.0 + exp_coa2)

    want = adjoint is not None
    d_f9 = (
        ratio_slope(exp_pen3, exp_pen4, gp[GP.p_pen3], gp[GP.p_pen4])
        if want
        else None
    )
    zero = 0.0 * boa_ij
    g_boa_ij, g_boa_jk, g_theta = zero, zero, zero
    g_dboc, g_sbo2, g_delta, g_dval = zero, zero, zero, zero
    g_tot_i, g_tot_k = zero, zero

    total = {"angle": 0.0, "penalty": 0.0, "coalition": 0.0}
    width = table["active"].shape[-1]
    for c in range(width):
        entry = {name: value[si, sj, sk, c] for name, value in table.items()}
        on = do("logical_and", active, entry["active"])
        p_val4 = entry["p_val4"]
        pow_ij = safe_power(boa_ij, p_val4, on)
        pow_jk = safe_power(boa_jk, p_val4, on)
        f7_ij = 1.0 - do("exp", -p_val3 * pow_ij)
        f7_jk = 1.0 - do("exp", -p_val3 * pow_jk)
        p_val7 = entry["p_val7"]
        expval7 = do("exp", -p_val7 * delta_boc)
        f8_num = 2.0 + expval6[j]
        f8_den = 1.0 + expval6[j] + expval7
        f8 = p_val5 - (p_val5 - 1.0) * f8_num / f8_den
        theta_00 = entry["theta_00"]
        theta_0 = (180.0 - theta_00 * (1.0 - exp_val10)) * (_PI / 180.0)
        p_val2 = entry["p_val2"]
        expval2theta = do("exp", -p_val2 * (theta_0 - theta) ** 2)
        p_val1 = entry["p_val1"]
        expval12theta = do(
            "where",
            p_val1 >= 0.0,
            p_val1 * (1.0 - expval2theta),
            -p_val1 * expval2theta,
        )
        angle = f7_ij * f7_jk * f8 * expval12theta
        penalty = entry["p_pen1"] * f9 * pen_ij * pen_jk
        coalition = entry["p_coa1"] * coa_base
        for name, value in (
            ("angle", angle),
            ("penalty", penalty),
            ("coalition", coalition),
        ):
            total[name] = total[name] + do("sum", do("where", on, value, 0.0))
        if not want:
            continue

        def masked(value: Any, on: Any = on) -> Any:
            return do("where", on, value, 0.0)

        # Valence angle: reuse boa ** p_val4 via division instead of 2 powers.
        safe_boa_ij = do("where", on, boa_ij, 1.0)
        safe_boa_jk = do("where", on, boa_jk, 1.0)
        lower_ij = do("where", on, pow_ij / safe_boa_ij, 0.0)
        lower_jk = do("where", on, pow_jk / safe_boa_jk, 0.0)
        df7_ij = p_val3 * p_val4 * (1.0 - f7_ij) * lower_ij
        df7_jk = p_val3 * p_val4 * (1.0 - f7_jk) * lower_jk
        df8 = -(p_val5 - 1.0) * (
            p_val6 * expval6[j] * f8_den
            - f8_num * (p_val6 * expval6[j] - p_val7 * expval7)
        ) / (f8_den * f8_den)
        de2 = -p_val1 * f7_ij * f7_jk * f8
        slope = de2 * 2.0 * p_val2 * (theta_0 - theta) * expval2theta
        g_boa_ij = g_boa_ij + masked(df7_ij * f7_jk * f8 * expval12theta)
        g_boa_jk = g_boa_jk + masked(f7_ij * df7_jk * f8 * expval12theta)
        g_dboc = g_dboc + masked(f7_ij * f7_jk * expval12theta * df8)
        g_theta = g_theta + masked(slope)
        dtheta0 = theta_00 * p_val10 * exp_val10 * (_PI / 180.0)
        g_sbo2 = g_sbo2 + masked(-slope * dtheta0)

        # Penalty.
        g_boa_ij = g_boa_ij + masked(
            penalty * (-2.0 * p_pen2 * (boa_ij - 2.0))
        )
        g_boa_jk = g_boa_jk + masked(
            penalty * (-2.0 * p_pen2 * (boa_jk - 2.0))
        )
        g_delta = g_delta + masked(entry["p_pen1"] * pen_ij * pen_jk * d_f9)

        # Coalition.
        g_tot_i = g_tot_i + masked(coalition * (-2.0 * p_coa3 * tot_i))
        g_tot_k = g_tot_k + masked(coalition * (-2.0 * p_coa3 * tot_k))
        g_boa_ij = g_boa_ij + masked(
            coalition
            * (2.0 * p_coa3 * tot_i - 2.0 * p_coa4 * (boa_ij - 1.5))
        )
        g_boa_jk = g_boa_jk + masked(
            coalition
            * (2.0 * p_coa3 * tot_k - 2.0 * p_coa4 * (boa_jk - 1.5))
        )
        g_dval = g_dval + masked(
            -coalition * gp[GP.p_coa2] * exp_coa2 / (1.0 + exp_coa2)
        )

    if adjoint is not None:
        _angle_backward(
            state,
            topology,
            adjoint,
            indices=(j, first, second, a, b),
            sbo=sbo,
            sbo2_slope=(low, mid, p_val9),
            prod_sbo=prod_sbo,
            vlpadj=vlpadj,
            p_val8=p_val8,
            grads=(
                g_boa_ij,
                g_boa_jk,
                g_theta,
                g_dboc,
                g_sbo2,
                g_delta,
                g_dval,
                g_tot_i,
                g_tot_k,
            ),
            angle_geom=(v_a, v_b, dot_ab, r_a, r_b),
        )
    return total


def _angle_backward(
    state: BondState,
    topology: Any,
    adjoint: Adjoint,
    *,
    indices: tuple[Any, Any, Any, Any, Any],
    sbo: Any,
    sbo2_slope: tuple[Any, Any, Any],
    prod_sbo: Any,
    vlpadj: Any,
    p_val8: Any,
    grads: tuple[Any, ...],
    angle_geom: tuple[Any, Any, Any, Any, Any] | None = None,
) -> None:
    """Push the per-angle derivatives onto bonds, atoms and bond vectors."""
    j, first, second, a, b = indices
    source = topology.bond_source
    (
        g_boa_ij,
        g_boa_jk,
        g_theta,
        g_dboc,
        g_sbo2,
        g_delta,
        g_dval,
        g_tot_i,
        g_tot_k,
    ) = grads
    adjoint.scatter("bo", g_boa_ij, a)
    adjoint.scatter("bo", g_boa_jk, b)

    # theta = arccos(cos) of the two bond vectors.
    if angle_geom is not None:
        v_a, v_b, dot_ab, r_a, r_b = angle_geom
        cos, d_first, d_second = cos_gradient(
            v_a, v_b, dot=dot_ab, n1=r_a, n2=r_b
        )
    else:
        cos, d_first, d_second = cos_gradient(
            state.vectors[a], state.vectors[b]
        )
    g_cos = -g_theta / do("sqrt", 1.0 - cos * cos)
    adjoint.scatter("bond_vec", g_cos[:, None] * d_first, a)
    adjoint.scatter("bond_vec", g_cos[:, None] * d_second, b)

    # SBO2 of the centre: SBO = sum BO_pi + (1 - prod) (-Delta_boc - p8 adj).
    low, mid, p_val9 = sbo2_slope
    g_sbo2_atom = adjoint.to_atoms(g_sbo2, j)
    slope = do(
        "where",
        low,
        p_val9 * safe_power(sbo, p_val9 - 1.0, low),
        do(
            "where",
            mid,
            p_val9 * safe_power(2.0 - sbo, p_val9 - 1.0, mid),
            0.0,
        ),
    )
    g_sbo = g_sbo2_atom * slope
    g_prod = g_sbo * (state.delta_boc + p_val8 * vlpadj)
    adjoint.add("bo_pi", g_sbo[source])
    adjoint.add("bo_pi2", g_sbo[source])
    adjoint.add(
        "bo", (g_prod * prod_sbo)[source] * (-8.0 * state.bo**7)
    )
    adjoint.add(
        "nlp",
        do(
            "where",
            state.vlpex >= 0.0,
            0.0,
            -g_sbo * (1.0 - prod_sbo) * p_val8,
        ),
    )
    adjoint.add("total", -g_sbo * (1.0 - prod_sbo))
    adjoint.scatter("total", g_dboc + g_delta + g_dval, j)
    adjoint.scatter("total", g_tot_i, first)
    adjoint.scatter("total", g_tot_k, second)
