"""Hydrogen bond energy (``reaxff_hydrogen_bonds.cpp``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from arrayff.core.dispatch import do
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import Adjoint, BondState
from arrayff.models.reaxff.terms.angles import cos_gradient
from arrayff.neighbors.pairs import PairView

__all__ = ["hydrogen_bonds"]

#: Minimum bond order of the donor-hydrogen bond (LAMMPS ``HB_THRESHOLD``).
HB_THRESHOLD = 1e-2


def _active_rows(mask: Any) -> np.ndarray | None:
    """Active hydrogen-bond indices on eager NumPy; ``None`` under tracing."""
    if type(mask) is np.ndarray:
        return np.flatnonzero(mask)
    return None


def hydrogen_bonds(
    system: System,
    state: BondState,
    view: PairView,
    topology: Any,
    params: dict[str, Any],
    *,
    hbond_cut: float,
    adjoint: Adjoint | None = None,
) -> Any:
    """``p_hb1 (1 - exp(-p_hb2 BO)) exp(-p_hb3 (...)) sin^4(theta / 2)``."""
    table = params["hbond"]
    species = system.species
    bond, edge = topology.hb_bond, topology.hb_edge
    r_jk = view.r[edge]
    bo = state.bo[bond]
    active = do("logical_and", bo >= HB_THRESHOLD, r_jk <= hbond_cut)
    rows = _active_rows(active)
    if rows is not None:
        if len(rows) == 0:
            return 0.0
        bond = bond[rows]
        edge = edge[rows]
        r_jk = r_jk[rows]
        bo = bo[rows]
        active = active[rows]
    d_ji = state.vectors[bond]
    d_jk = view.vectors[edge]
    cos = do("sum", d_ji * d_jk, axis=-1) / (state.r[bond] * r_jk)
    cos = do("clip", cos, -1.0, 1.0)
    sin4 = (0.5 * (1.0 - cos)) ** 2
    donor = species[topology.bond_target[bond]]
    hydrogen = species[topology.bond_source[bond]]
    acceptor = species[view.neighbour[edge]]

    def parameter(name: str) -> Any:
        return table[name][donor, hydrogen, acceptor]

    r0 = parameter("r0_hb")
    p_hb1, p_hb2, p_hb3 = (
        parameter("p_hb1"),
        parameter("p_hb2"),
        parameter("p_hb3"),
    )
    exp_bo = do("exp", -p_hb2 * bo)
    exp_r = do("exp", -p_hb3 * (r0 / r_jk + r_jk / r0 - 2.0))
    energy = p_hb1 * (1.0 - exp_bo) * exp_r * sin4
    if adjoint is not None:

        def masked(value: Any) -> Any:
            return do("where", active, value, 0.0)

        g_bo = masked(p_hb1 * p_hb2 * exp_bo * exp_r * sin4)
        adjoint.scatter("bo", g_bo, bond)
        g_r = masked(energy * (-p_hb3) * (1.0 / r0 - r0 / (r_jk * r_jk)))
        adjoint.scatter("edge_r", g_r, edge)
        _, d_first, d_second = cos_gradient(d_ji, d_jk, limit=1.0)
        g_cos = masked(
            p_hb1 * (1.0 - exp_bo) * exp_r * (-0.5) * (1.0 - cos)
        )
        g_cos = g_cos[:, None]
        adjoint.scatter("bond_vec", g_cos * d_first, bond)
        adjoint.scatter("edge_vec", g_cos * d_second, edge)
    return do("sum", do("where", active, energy, 0.0))
