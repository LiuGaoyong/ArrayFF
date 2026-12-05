"""Torsion and four-body conjugation energies.

Follows LAMMPS ``reaxff_torsion_angles.cpp``: every central bond ``j - k``
is used once, ``cos(omega)`` is the dihedral cosine of ``i-j-k-l`` (trans
gives -1).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from arrayff.core.dispatch import do
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import Adjoint, BondState
from arrayff.models.reaxff.params import GP
from arrayff.models.reaxff.terms.angles import (
    bond_angle,
    cos_gradient,
    ratio_slope,
)

__all__ = ["torsions"]


def _cross(a: Any, b: Any) -> Any:
    return do(
        "stack",
        [
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ],
        axis=-1,
    )


def _dot(a: Any, b: Any) -> Any:
    return do("sum", a * b, axis=-1)


def _active_rows(mask: Any) -> Any:
    """Indices of the true rows of a NumPy ``mask``, else ``None``.

    Only a small share of the dihedrals pass the bond order cut, and every
    derivative is zero elsewhere, so eager NumPy evaluates the derivatives
    on those rows only.  Other backends (and traced arrays) keep the dense
    path, whose shapes do not depend on the data.
    """
    if type(mask) is not np.ndarray:
        return None
    return np.flatnonzero(mask)


def torsions(
    system: System,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    *,
    thb_cut: float,
    adjoint: Adjoint | None = None,
) -> dict[str, Any]:
    """Return ``{"torsion", "conjugation"}`` energies."""
    gp = params["gp"]
    table = params["torsion"]
    species = system.species
    quads = topology.torsions
    a, c, b = quads.edge_ji, quads.edge_jk, quads.edge_kl
    bo_ij, bo_jk, bo_kl = state.bo[a], state.bo[c], state.bo[b]
    active = do(
        "logical_and",
        do(
            "logical_and",
            do("logical_and", bo_ij > thb_cut, bo_jk > thb_cut),
            bo_kl > thb_cut,
        ),
        bo_ij * bo_jk * bo_kl > thb_cut,
    )
    boa_ij, boa_jk, boa_kl = bo_ij - thb_cut, bo_jk - thb_cut, bo_kl - thb_cut
    d_ji, d_jk, d_kl = state.vectors[a], state.vectors[c], state.vectors[b]

    cos_ijk, _ = bond_angle(d_ji, d_jk)
    cos_jkl, _ = bond_angle(-d_jk, d_kl)
    sin_ijk = do("sqrt", 1.0 - cos_ijk * cos_ijk)
    sin_jkl = do("sqrt", 1.0 - cos_jkl * cos_jkl)

    r_jk2 = _dot(d_jk, d_jk)
    ac, cb, ab = _dot(d_ji, d_jk), _dot(d_jk, d_kl), _dot(d_ji, d_kl)
    r_jk = do("sqrt", r_jk2)
    cross_jk_kl = _cross(d_jk, d_kl)
    triple = _dot(d_ji, cross_jk_kl)
    unnorm_cos = -ac * cb + r_jk2 * ab
    unnorm_sin = -r_jk * triple
    norm2 = unnorm_cos * unnorm_cos + unnorm_sin * unnorm_sin
    degenerate = norm2 < 1e-30
    cos_omega = do(
        "where",
        degenerate,
        1.0,
        unnorm_cos / do("sqrt", do("where", degenerate, 1.0, norm2)),
    )
    cos2omega = 2.0 * cos_omega * cos_omega - 1.0
    cos3omega = cos_omega * (4.0 * cos_omega * cos_omega - 3.0)

    delta_j = state.delta_boc[quads.j]
    delta_k = state.delta_boc[quads.k]
    p_tor2, p_tor3, p_tor4 = gp[GP.p_tor2], gp[GP.p_tor3], gp[GP.p_tor4]
    p_cot2 = gp[GP.p_cot2]
    exp_tor3 = do("exp", -p_tor3 * (delta_j + delta_k))
    exp_tor4 = do("exp", p_tor4 * (delta_j + delta_k))
    f11 = (2.0 + exp_tor3) / (1.0 + exp_tor3 + exp_tor4)

    si, sj = species[quads.i], species[quads.j]
    sk, sl = species[quads.k], species[quads.l]
    # One flat index into the (S, S, S, S) tables, each gathered once.
    # The tables span the species of ``system`` (a static numpy array, so
    # the size stays a Python int under tracing).
    size = len(system.elements)
    flat = ((si * size + sj) * size + sk) * size + sl
    gathered: dict[str, Any] = {}

    def parameter(name: str) -> Any:
        value = gathered.get(name)
        if value is None:
            value = do("reshape", table[name], (-1,))[flat]
            gathered[name] = value
        return value

    exp_tor1 = do(
        "exp", parameter("p_tor1") * (2.0 - state.bo_pi[c] - f11) ** 2
    )
    fn10 = (
        (1.0 - do("exp", -p_tor2 * boa_ij))
        * (1.0 - do("exp", -p_tor2 * boa_jk))
        * (1.0 - do("exp", -p_tor2 * boa_kl))
    )
    cv = 0.5 * (
        parameter("V1") * (1.0 + cos_omega)
        + parameter("V2") * exp_tor1 * (1.0 - cos2omega)
        + parameter("V3") * (1.0 + cos3omega)
    )
    torsion = fn10 * sin_ijk * sin_jkl * cv
    fn12 = (
        do("exp", -p_cot2 * (boa_ij - 1.5) ** 2)
        * do("exp", -p_cot2 * (boa_jk - 1.5) ** 2)
        * do("exp", -p_cot2 * (boa_kl - 1.5) ** 2)
    )
    conjugation = (
        parameter("p_cot1")
        * fn12
        * (1.0 + (cos_omega * cos_omega - 1.0) * sin_ijk * sin_jkl)
    )
    energies = {
        "torsion": do("sum", do("where", active, torsion, 0.0)),
        "conjugation": do("sum", do("where", active, conjugation, 0.0)),
    }
    if adjoint is None:
        return energies
    centre_j, centre_k = quads.j, quads.k
    rows = _active_rows(active)
    if rows is not None:
        # Every derivative below is masked by ``active``: drop the other
        # rows (the masked zeros they would add change no sum).
        (
            active, a, c, b, centre_j, centre_k, flat,
            boa_ij, boa_jk, boa_kl, d_ji, d_jk, d_kl,
            sin_ijk, sin_jkl, cos_omega, cos2omega, degenerate, norm2,
            unnorm_cos, unnorm_sin, ac, cb, ab, r_jk, r_jk2, triple,
            cross_jk_kl, exp_tor1, exp_tor3, exp_tor4, f11, fn10, fn12, cv,
            conjugation,
        ) = (
            value[rows]
            for value in (
                active, a, c, b, centre_j, centre_k, flat,
                boa_ij, boa_jk, boa_kl, d_ji, d_jk, d_kl,
                sin_ijk, sin_jkl, cos_omega, cos2omega, degenerate, norm2,
                unnorm_cos, unnorm_sin, ac, cb, ab, r_jk, r_jk2, triple,
                cross_jk_kl, exp_tor1, exp_tor3, exp_tor4, f11, fn10, fn12,
                cv, conjugation,
            )
        )
        # ``parameter`` reads the reassigned ``flat``; drop the full gathers.
        gathered.clear()

    def masked(value: Any) -> Any:
        return do("where", active, value, 0.0)

    sines = sin_ijk * sin_jkl
    p_cot1 = parameter("p_cot1")
    # Scalar derivatives of torsion + conjugation.
    exps = [do("exp", -p_tor2 * boa) for boa in (boa_ij, boa_jk, boa_kl)]
    ones = [1.0 - e for e in exps]
    g_boa = [
        masked(
            cv * sines * p_tor2 * exps[0] * ones[1] * ones[2]
            + conjugation * (-2.0 * p_cot2 * (boa_ij - 1.5))
        ),
        masked(
            cv * sines * p_tor2 * ones[0] * exps[1] * ones[2]
            + conjugation * (-2.0 * p_cot2 * (boa_jk - 1.5))
        ),
        masked(
            cv * sines * p_tor2 * ones[0] * ones[1] * exps[2]
            + conjugation * (-2.0 * p_cot2 * (boa_kl - 1.5))
        ),
    ]
    dcv_domega = 0.5 * (
        parameter("V1")
        - 4.0 * parameter("V2") * exp_tor1 * cos_omega
        + parameter("V3") * (12.0 * cos_omega * cos_omega - 3.0)
    )
    g_omega = masked(
        fn10 * sines * dcv_domega
        + p_cot1 * fn12 * 2.0 * cos_omega * sines
    )
    g_sines = fn10 * cv + p_cot1 * fn12 * (cos_omega * cos_omega - 1.0)
    g_sin_ijk = masked(g_sines * sin_jkl)
    g_sin_jkl = masked(g_sines * sin_ijk)
    half_v2 = 0.5 * parameter("V2")
    g_exp1 = masked(fn10 * sines * half_v2 * (1.0 - cos2omega))
    g_inner = g_exp1 * exp_tor1 * parameter("p_tor1") * 2.0 * (
        2.0 - state.bo_pi[c] - f11
    )
    g_bo_pi = -g_inner
    g_f11 = -g_inner
    g_dboc = g_f11 * ratio_slope(exp_tor3, exp_tor4, p_tor3, p_tor4)

    adjoint.scatter("bo", g_boa[0], a)
    adjoint.scatter("bo", g_boa[1], c)
    adjoint.scatter("bo", g_boa[2], b)
    adjoint.scatter("bo_pi", g_bo_pi, c)
    adjoint.scatter("total", g_dboc, centre_j)
    adjoint.scatter("total", g_dboc, centre_k)

    # Geometry: the two bond angles and the dihedral.
    cos1, d1_ji, d1_jk = cos_gradient(d_ji, d_jk)
    cos2, d2_mjk, d2_kl = cos_gradient(-d_jk, d_kl)
    g_cos1 = -g_sin_ijk * cos1 / do("where", sin_ijk > 0.0, sin_ijk, 1.0)
    g_cos2 = -g_sin_jkl * cos2 / do("where", sin_jkl > 0.0, sin_jkl, 1.0)
    g_ji = g_cos1[:, None] * d1_ji
    g_jk = g_cos1[:, None] * d1_jk - g_cos2[:, None] * d2_mjk
    g_kl = g_cos2[:, None] * d2_kl

    safe2 = do("where", degenerate, 1.0, norm2)
    inv3 = 1.0 / (safe2 * do("sqrt", safe2))
    live = do("where", degenerate, 0.0, g_omega)
    g_uc = live * unnorm_sin * unnorm_sin * inv3
    g_us = -live * unnorm_cos * unnorm_sin * inv3
    g_ji = g_ji + g_uc[:, None] * (
        -cb[:, None] * d_jk + r_jk2[:, None] * d_kl
    ) + (-g_us * r_jk)[:, None] * cross_jk_kl
    g_kl = g_kl + g_uc[:, None] * (
        -ac[:, None] * d_jk + r_jk2[:, None] * d_ji
    ) + (-g_us * r_jk)[:, None] * _cross(d_ji, d_jk)
    g_jk = (
        g_jk
        + g_uc[:, None]
        * (
            -cb[:, None] * d_ji
            - ac[:, None] * d_kl
            + 2.0 * ab[:, None] * d_jk
        )
        + (-g_us * triple / r_jk)[:, None] * d_jk
        + (-g_us * r_jk)[:, None] * _cross(d_kl, d_ji)
    )
    adjoint.scatter("bond_vec", g_ji, a)
    adjoint.scatter("bond_vec", g_jk, c)
    adjoint.scatter("bond_vec", g_kl, b)
    return energies
