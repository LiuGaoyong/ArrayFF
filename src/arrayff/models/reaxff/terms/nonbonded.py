"""Van der Waals, Coulomb and polarization energies.

Follows LAMMPS ``reaxff_nonbonded.cpp``.  The Coulomb constant
``C_ele = 332.06371`` kcal/mol A/e^2 and the eV to kcal/mol factor 23.02 of
the polarization energy are the values LAMMPS uses.
"""

from __future__ import annotations

from typing import Any

from arrayff.core.dispatch import do
from arrayff.core.switching import reaxff_taper
from arrayff.core.system import System
from arrayff.models.reaxff.bond_order import Adjoint
from arrayff.models.reaxff.params import GP
from arrayff.neighbors.pairs import PairView

__all__ = ["C_ELE", "EV_TO_KCAL", "coulomb", "polarization", "van_der_waals"]

C_ELE = 332.06371
EV_TO_KCAL = 23.02


def _taper(
    view: PairView, swa: float, swb: float
) -> tuple[Any, Any, Any]:
    """``(r, Tap, dTap/dr)`` with both zero outside ``(0, swb)``."""
    inside = do("logical_and", view.r < swb, view.r > 0.0)
    r = do("where", inside, view.r, swb)
    value, slope = reaxff_taper(r, swb, swa)
    return (
        r,
        do("where", inside, value, 0.0),
        do("where", inside, slope, 0.0),
    )


def van_der_waals(
    system: System,
    view: PairView,
    params: dict[str, Any],
    *,
    swa: float,
    swb: float,
    vdw_type: int,
    adjoint: Adjoint | None = None,
) -> Any:
    """Morse-type van der Waals (optionally shielded) plus inner wall."""
    pair, gp = params["pair"], params["gp"]
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    r, taper, dtaper = _taper(view, swa, swb)
    alpha = pair["alpha"][si, sj]
    r_vdw = pair["r_vdW"][si, sj]
    if vdw_type in (1, 3):
        p_vdw1 = gp[GP.p_vdw1]
        gamma_w = pair["gamma_w"][si, sj]
        safe_gamma = do("where", gamma_w > 0.0, gamma_w, 1.0)
        fn13 = (r**p_vdw1 + (1.0 / safe_gamma) ** p_vdw1) ** (1.0 / p_vdw1)
        dfn13 = fn13 ** (1.0 - p_vdw1) * r ** (p_vdw1 - 1.0)
    else:
        fn13 = r
        dfn13 = 1.0
    exp1 = do("exp", alpha * (1.0 - fn13 / r_vdw))
    exp2 = do("exp", 0.5 * alpha * (1.0 - fn13 / r_vdw))
    depth = pair["D"][si, sj]
    energy = depth * (exp1 - 2.0 * exp2)
    slope = -depth * alpha / r_vdw * (exp1 - exp2) * dfn13
    if vdw_type in (2, 3):
        rcore = pair["rcore"][si, sj]
        safe_rcore = do("where", rcore > 0.0, rcore, 1.0)
        acore = pair["acore"][si, sj]
        core = pair["ecore"][si, sj] * do(
            "exp", acore * (1.0 - r / safe_rcore)
        )
        energy = energy + core
        slope = slope - acore / safe_rcore * core
    if adjoint is not None:
        adjoint.add("edge_r", 0.5 * (dtaper * energy + taper * slope))
    return 0.5 * do("sum", taper * energy)


def coulomb(
    system: System,
    view: PairView,
    params: dict[str, Any],
    charges: Any,
    *,
    swa: float,
    swb: float,
    adjoint: Adjoint | None = None,
) -> Any:
    """Shielded, tapered Coulomb energy of the equilibrated charges.

    The derivative is taken at fixed charges (Hellmann-Feynman).
    """
    gamma = params["atom"]["gamma"]
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    r, taper, dtaper = _taper(view, swa, swb)
    screening = (gamma[si] * gamma[sj]) ** -1.5
    denominator = (r * r * r + screening) ** (1.0 / 3.0)
    qq = view.gather_i(charges) * view.gather_j(charges)
    if adjoint is not None:
        inverse = 1.0 / denominator
        slope = dtaper * inverse - taper * r * r * inverse**4
        adjoint.add("edge_r", 0.5 * C_ELE * qq * slope)
    return 0.5 * C_ELE * do("sum", qq * taper / denominator)


def polarization(system: System, params: dict[str, Any], charges: Any) -> Any:
    """``23.02 (chi q + eta q^2)`` (``eta`` from the force field file)."""
    atom = params["atom"]
    species = system.species
    return EV_TO_KCAL * do(
        "sum",
        atom["chi"][species] * charges
        + atom["eta"][species] * charges * charges,
    )
