"""Torsion and four-body conjugation energies.

Follows LAMMPS ``reaxff_torsion_angles.cpp``: every central bond ``j - k``
is used once, ``cos(omega)`` is the dihedral cosine of ``i-j-k-l`` (trans
gives -1).
"""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import BondState
from arrayff.models.reaxff.params import GP
from arrayff.models.reaxff.terms.angles import bond_angle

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


def torsions(
    system: System,
    state: BondState,
    topology: Any,
    params: dict[str, Any],
    *,
    thb_cut: float,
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
    unnorm_cos = -_dot(d_ji, d_jk) * _dot(d_jk, d_kl) + r_jk2 * _dot(d_ji, d_kl)
    unnorm_sin = -do("sqrt", r_jk2) * _dot(d_ji, _cross(d_jk, d_kl))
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

    def parameter(name: str) -> Any:
        return table[name][si, sj, sk, sl]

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
    return {
        "torsion": do("sum", do("where", active, torsion, 0.0)),
        "conjugation": do("sum", do("where", active, conjugation, 0.0)),
    }
