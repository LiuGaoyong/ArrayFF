"""MEAM with reference-structure pair potentials and elliptical screening.

The kernel runs on the cached pair table and on the
:class:`~arrayff.neighbors._manybody.TripletList` built from it, and goes
through :func:`~arrayff.core.dispatch.do`, so it works on every backend.
Forces and stress are closed-form (``analytic``, see ``_meam_gradient``) and
stay differentiable in the parameters; ``method="autodiff"`` differentiates
the energy instead.  Per-atom energies are the embedding energy plus half of
every screened pair.

* ``rho^(0..3)`` partial densities and ``G(Gamma)`` follow LAMMPS
  ``pair_style meam`` (``ibar`` and ``augt1``).  ``t`` of the centre atom
  is used for ``Gamma``.
* The pair potential is the one implied by the fcc / bcc reference crystal
  of the centre atom: an atom with ``Z`` neighbours at ``r`` has the Rose
  energy.
* ``S_ij`` multiplies ``s_ijk`` over every third atom ``k`` inside the
  ellipse ``C = Cmax``.  ``k`` lies within ``sqrt(ebound) * r_ij`` of both
  ends, so the table radius is ``rc * sqrt(max ebound)``.
"""

from __future__ import annotations

import dataclasses as dc
import math
from typing import Any

import numpy as np

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.io.meam_library import (
    MEAMElement,
    read_library,
    read_meam_file,
)
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors._manybody import build_triplets
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["MEAM"]

_CMIN = 2.0
_CMAX = 2.8


def _units(lattice: str) -> np.ndarray:
    """Unit vectors to the nearest neighbours of the reference lattice."""
    if lattice == "fcc":
        vectors = []
        for axis in range(3):
            for left in (-1.0, 1.0):
                for right in (-1.0, 1.0):
                    vector = np.zeros(3)
                    vector[(axis + 1) % 3] = left
                    vector[(axis + 2) % 3] = right
                    vectors.append(vector / math.sqrt(2.0))
        return np.asarray(vectors)
    if lattice == "bcc":
        return np.array(
            [
                [sx, sy, sz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        ) / math.sqrt(3.0)
    raise NotImplementedError(f"MEAM lattice {lattice!r} is not implemented")


def _nearest(element: MEAMElement) -> float:
    if element.lattice == "fcc":
        return element.alat / math.sqrt(2.0)
    if element.lattice == "bcc":
        return element.alat * math.sqrt(3.0) / 2.0
    raise NotImplementedError(element.lattice)


def _shell_sums(lattice: str) -> tuple[float, float, float]:
    """``(s1, s2, s3)``: angular sums of the reference shell.

    For equal weights ``w`` on every neighbour the partial densities are
    ``rho_l = w_l^2 * s_l``.
    """
    units = _units(lattice)
    first = units.sum(axis=0)
    second = units.T @ units
    third = np.einsum("ja,jb,jc->abc", units, units, units)
    s1 = float(first @ first)
    s2 = float(np.sum(second**2) - len(units) ** 2 / 3.0)
    s3 = float(np.sum(third**2) - 0.6 * s1)
    return s1, s2, s3


def _ebound(cmax: float) -> float:
    return cmax * cmax / (4.0 * (cmax - 1.0))


# -- kernels (backend agnostic, ``do`` only) ---------------------------------
def _radial_cutoff(r: Any, rc: float, delr: float) -> Any:
    """1 below ``rc - delr``, ``(1 - (1 - x)^4)^2`` across, 0 beyond ``rc``."""
    x = (rc - r) / delr
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    return (1.0 - (1.0 - x) ** 4) ** 2


def _rose(r: Any, re: Any, alpha: Any, ec: Any) -> Any:
    astar = alpha * (r / re - 1.0)
    return -ec * (1.0 + astar) * do("exp", -astar)


def _g(gamma: Any, ibar: Any, choices: tuple[int, ...]) -> Any:
    """``G(Gamma)`` for every ``ibar`` form present (see LAMMPS docs)."""

    def one(value: int) -> Any:
        if value in (0, 4):
            shifted = 1.0 + gamma
            safe = do("where", shifted > 1e-12, shifted, shifted * 0.0 + 1e-12)
            return do("sqrt", safe)
        if value == 1:
            return do("exp", 0.5 * gamma)
        if value == 3:
            return 2.0 / (1.0 + do("exp", -gamma))
        if value == -5:
            shifted = 1.0 + gamma
            ones = gamma * 0.0 + 1.0
            sign = do("where", shifted >= 0.0, ones, -ones)
            magnitude = do("abs", shifted)
            tiny = ones * 1e-30
            safe = do("where", magnitude > 1e-30, magnitude, tiny)
            return sign * do("sqrt", safe)
        raise NotImplementedError(f"MEAM ibar={value} is not implemented")

    result = one(choices[0])
    for value in choices[1:]:
        result = do("where", ibar == value, one(value), result)
    return result


def _background(rho0, rho1, rho2, rho3, t, ibar, choices):
    """``rho0 G(Gamma)``, zero where there is no density."""
    occupied = rho0 > 0.0
    safe = do("where", occupied, rho0, rho0 * 0.0 + 1.0)
    gamma = (t[..., 1] * rho1 + t[..., 2] * rho2 + t[..., 3] * rho3) / (
        safe * safe
    )
    return do("where", occupied, rho0 * _g(gamma, ibar, choices), rho0 * 0.0)


def _embedding(background, reference, asub, esub):
    ratio = background / reference
    positive = ratio > 0.0
    safe = do("where", positive, ratio, ratio * 0.0 + 1.0)
    value = asub * esub * ratio * do("log", safe)
    return do("where", positive, value, ratio * 0.0)


def _shell_density(r, species, params, rc, delr, choices):
    """Background density of the reference shell of ``species`` at ``r``."""
    re = params["re"][species]
    rozero = params["rozero"][species]
    beta = params["beta"][species]
    fc = _radial_cutoff(r, rc, delr)
    scaled = r / re - 1.0
    w = [rozero * do("exp", -beta[..., k] * scaled) * fc for k in range(4)]
    rho0 = params["z"][species] * w[0]
    rho1 = params["s1"][species] * w[1] ** 2
    rho2 = params["s2"][species] * w[2] ** 2
    rho3 = params["s3"][species] * w[3] ** 2
    t = params["t"][species]
    ibar = params["ibar"][species]
    return _background(rho0, rho1, rho2, rho3, t, ibar, choices)


def _reference_density(params, rc, delr, choices):
    """``(S,)`` background density of each element's reference crystal.

    It is the shell density at ``r = re``, computed from ``params`` so it
    follows (and is differentiable in) ``re``, ``rozero``, ``beta``, ``t``.
    """
    return _shell_density(
        params["re"], params["index"], params, rc, delr, choices
    )


def _phi(r, species, params, reference, rc, delr, choices):
    """Pair potential of the reference crystal of ``species``.

    ``reference`` is the reference density of ``species`` (per entry).
    """
    rho = _shell_density(r, species, params, rc, delr, choices)
    embedding = _embedding(
        rho,
        reference,
        params["asub"][species],
        params["esub"][species],
    )
    rose = _rose(
        r,
        params["re"][species],
        params["alpha"][species],
        params["esub"][species],
    )
    return 2.0 / params["z"][species] * (rose - embedding)


def _switch(xik, xjk, cmin, cmax):
    """``s_ijk``: 1 outside the ellipse, the switch of ``C`` inside it."""
    difference = xik - xjk
    denominator = 1.0 - difference * difference
    bound = cmax * cmax / (4.0 * (cmax - 1.0))
    outside = (denominator <= 1e-8) | (xik > bound) | (xjk > bound)
    safe = do("where", outside, denominator * 0.0 + 1.0, denominator)
    c = (2.0 * (xik + xjk) - difference * difference - 1.0) / safe
    x = (c - cmin) / (cmax - cmin)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    value = (1.0 - (1.0 - x) ** 4) ** 2
    return do("where", outside, value * 0.0 + 1.0, value)


# -- closed-form derivatives (``analytic``) ----------------------------------
# Each ``*_terms`` helper returns the value of its energy counterpart above
# together with its derivative, written out by hand; ``_meam_gradient``
# chains them into ``dE / d(edge vector)`` (embedding -> partial densities
# -> edge weights and unit vectors, pair term, cutoff, and the screening
# factors of every triplet).


def _cutoff_terms(r, rc, delr):
    """:func:`_radial_cutoff` and its derivative ``d fc / dr``."""
    x = (rc - r) / delr
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    slope = -8.0 * inner * tail / delr
    return inner * inner, do("where", live, slope, slope * 0.0)


def _g_terms(gamma, ibar, choices):
    """``G(Gamma)`` of :func:`_g` and ``dG / dGamma``."""

    def one(value: int) -> tuple[Any, Any]:
        if value in (0, 4):
            shifted = 1.0 + gamma
            live = shifted > 1e-12
            safe = do("where", live, shifted, shifted * 0.0 + 1e-12)
            root = do("sqrt", safe)
            return root, do("where", live, 0.5 / root, root * 0.0)
        if value == 1:
            g = do("exp", 0.5 * gamma)
            return g, 0.5 * g
        if value == 3:
            decay = do("exp", -gamma)
            denominator = 1.0 + decay
            return (
                2.0 / denominator,
                2.0 * decay / (denominator * denominator),
            )
        if value == -5:
            shifted = 1.0 + gamma
            ones = gamma * 0.0 + 1.0
            sign = do("where", shifted >= 0.0, ones, -ones)
            magnitude = do("abs", shifted)
            live = magnitude > 1e-30
            root = do("sqrt", do("where", live, magnitude, ones * 1e-30))
            return sign * root, do("where", live, 0.5 / root, root * 0.0)
        raise NotImplementedError(f"MEAM ibar={value} is not implemented")

    value, slope = one(choices[0])
    for choice in choices[1:]:
        g, dg = one(choice)
        chosen = ibar == choice
        value = do("where", chosen, g, value)
        slope = do("where", chosen, dg, slope)
    return value, slope


def _background_terms(rho0, rho1, rho2, rho3, t, ibar, choices):
    """:func:`_background` and its derivatives in ``rho0`` .. ``rho3``."""
    occupied = rho0 > 0.0
    safe = do("where", occupied, rho0, rho0 * 0.0 + 1.0)
    gamma = (t[..., 1] * rho1 + t[..., 2] * rho2 + t[..., 3] * rho3) / (
        safe * safe
    )
    g, dg = _g_terms(gamma, ibar, choices)
    zero = rho0 * 0.0
    value = do("where", occupied, rho0 * g, zero)
    d0 = do("where", occupied, g - 2.0 * gamma * dg, zero)
    scale = do("where", occupied, dg / safe, zero)
    return value, d0, [scale * t[..., order] for order in (1, 2, 3)]


def _embedding_terms(background, reference, asub, esub):
    """:func:`_embedding` and its derivative in ``background``."""
    ratio = background / reference
    positive = ratio > 0.0
    log = do("log", do("where", positive, ratio, ratio * 0.0 + 1.0))
    scale = asub * esub
    zero = ratio * 0.0
    value = do("where", positive, scale * ratio * log, zero)
    slope = do("where", positive, scale * (log + 1.0) / reference, zero)
    return value, slope


def _shell_terms(r, species, params, rc, delr, choices):
    """:func:`_shell_density` and its derivative in ``r``."""
    re = params["re"][species]
    rozero = params["rozero"][species]
    beta = params["beta"][species]
    fc, dfc = _cutoff_terms(r, rc, delr)
    scaled = r / re - 1.0
    w, dw = [], []
    for k in range(4):
        base = rozero * do("exp", -beta[..., k] * scaled)
        w.append(base * fc)
        dw.append(base * (dfc - beta[..., k] / re * fc))
    z = params["z"][species]
    sums = [params[name][species] for name in ("s1", "s2", "s3")]
    rho = [s * w[k + 1] ** 2 for k, s in enumerate(sums)]
    value, d0, dl = _background_terms(
        z * w[0],
        rho[0],
        rho[1],
        rho[2],
        params["t"][species],
        params["ibar"][species],
        choices,
    )
    slope = d0 * z * dw[0]
    for k, s in enumerate(sums):
        slope = slope + dl[k] * 2.0 * s * w[k + 1] * dw[k + 1]
    return value, slope


def _phi_terms(r, species, params, reference, rc, delr, choices):
    """:func:`_phi` and its derivative in ``r``."""
    rho, drho = _shell_terms(r, species, params, rc, delr, choices)
    esub = params["esub"][species]
    embedding, slope = _embedding_terms(
        rho, reference, params["asub"][species], esub
    )
    re = params["re"][species]
    alpha = params["alpha"][species]
    astar = alpha * (r / re - 1.0)
    decay = do("exp", -astar)
    rose = -esub * (1.0 + astar) * decay
    drose = esub * alpha / re * astar * decay
    factor = 2.0 / params["z"][species]
    return factor * (rose - embedding), factor * (drose - slope * drho)


def _switch_terms(xik, xjk, cmin, cmax):
    """:func:`_switch` and its derivatives in ``xik`` and ``xjk``."""
    difference = xik - xjk
    square = difference * difference
    denominator = 1.0 - square
    bound = cmax * cmax / (4.0 * (cmax - 1.0))
    outside = (denominator <= 1e-8) | (xik > bound) | (xjk > bound)
    safe = do("where", outside, denominator * 0.0 + 1.0, denominator)
    numerator = 2.0 * (xik + xjk) - square - 1.0
    width = cmax - cmin
    x = (numerator / safe - cmin) / width
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    zero = x * 0.0
    value = do("where", outside, zero + 1.0, inner * inner)
    dsdc = do("where", live, 8.0 * inner * tail / width, zero)
    dsdc = do("where", outside, zero, dsdc)
    cross = 2.0 * difference * numerator / (safe * safe)
    dik = dsdc * ((2.0 - 2.0 * difference) / safe + cross)
    djk = dsdc * ((2.0 + 2.0 * difference) / safe - cross)
    return value, dik, djk


def _screening_terms(view, nbrs, species, params):
    """:func:`_screening` plus the triplet terms its derivative needs."""
    triplets = nbrs.triplets
    count = int(view.r.shape[0])
    if triplets is None or int(triplets.center.shape[0]) == 0:
        return view.r * 0.0 + 1.0, None
    first = triplets.edge_first
    second = triplets.edge_second
    d_first = view.vectors[first]
    d_second = view.vectors[second]
    r1 = do("sum", d_first * d_first, axis=-1)
    r2 = do("sum", d_second * d_second, axis=-1)
    gap = d_second - d_first
    r12 = do("sum", gap * gap, axis=-1)
    centre = species[triplets.center]
    s_first = species[triplets.first]
    s_second = species[triplets.second]
    cmin, cmax = params["cmin"], params["cmax"]
    one, a1, b1 = _switch_terms(
        r2 / r1,
        r12 / r1,
        cmin[centre, s_first, s_second],
        cmax[centre, s_first, s_second],
    )
    two, a2, b2 = _switch_terms(
        r1 / r2,
        r12 / r2,
        cmin[centre, s_second, s_first],
        cmax[centre, s_second, s_first],
    )
    factors = do("concatenate", [one, two], axis=0)
    edges = do("concatenate", [first, second], axis=0)
    blocked = factors <= 0.0
    safe = do("where", blocked, factors * 0.0 + 1.0, factors)
    total = segment_sum(do("log", safe), edges, count)
    hits = segment_sum(
        do("where", blocked, factors * 0.0 + 1.0, factors * 0.0),
        edges,
        count,
    )
    screen = do("where", hits > 0.0, total * 0.0, do("exp", total))
    parts = (first, second, d_first, d_second, gap, r1, r2, r12)
    slopes = (a1, b1, a2, b2, blocked, safe)
    return screen, (parts, slopes)


def _screening_gradient(g_screen, screen, terms, count):
    """``(E, 3)`` gradient on the edge vectors through ``S_ij``.

    ``g_screen`` is ``dE / dS`` per edge.  ``dS_ij / ds_ijk = S_ij / s_ijk``
    (zero when ``S_ij = 0``); each ``s_ijk`` depends on the squared lengths
    of ``i -> j``, ``i -> k`` and ``j -> k``, so it moves all three atoms.
    """
    (first, second, d_first, d_second, gap, r1, r2, r12), slopes = terms
    a1, b1, a2, b2, blocked, safe = slopes
    weight = g_screen * screen
    half = int(first.shape[0])
    ratio = do("where", blocked, safe * 0.0, 1.0 / safe)
    q1 = weight[first] * ratio[:half]
    q2 = weight[second] * ratio[half:]
    g_r1 = -q1 * (a1 * r2 + b1 * r12) / (r1 * r1) + q2 * a2 / r2
    g_r2 = -q2 * (a2 * r1 + b2 * r12) / (r2 * r2) + q1 * a1 / r1
    g_r12 = q1 * b1 / r1 + q2 * b2 / r2
    across = 2.0 * g_r12[:, None] * gap
    g_first = 2.0 * g_r1[:, None] * d_first - across
    g_second = 2.0 * g_r2[:, None] * d_second + across
    return segment_sum(
        do("concatenate", [g_first, g_second], axis=0),
        do("concatenate", [first, second], axis=0),
        count,
    )


def _meam_gradient(system, nbrs, params, rc, delr, choices):
    """``(energies (N,), dE / d(edge vector) (E, 3), pair view)``."""
    species = system.species
    view = pair_view(system, nbrs.pairs)
    r = view.r
    count = int(r.shape[0])
    centre = view.gather_i(species)
    neighbour = view.gather_j(species)
    screen, terms = _screening_terms(view, nbrs, species, params)
    fc, dfc = _cutoff_terms(r, rc, delr)
    weight = screen * fc
    re = params["re"][neighbour]
    beta = params["beta"][neighbour]
    rozero = params["rozero"][neighbour]
    scaled = r / re - 1.0
    base = [
        rozero * do("exp", -beta[..., order] * scaled) for order in range(4)
    ]
    w = [value * weight for value in base]
    unit = view.vectors / r[:, None]
    outer = unit[:, :, None] * unit[:, None, :]
    cubic = outer[:, :, :, None] * unit[:, None, None, :]
    rho0 = view.to_atoms(w[0])
    linear = view.to_atoms(w[1][:, None] * unit)
    tensor2 = view.to_atoms(
        do("reshape", w[2][:, None, None] * outer, (count, 9))
    )
    trace2 = view.to_atoms(w[2])
    tensor3 = view.to_atoms(
        do("reshape", w[3][:, None, None, None] * cubic, (count, 27))
    )
    linear3 = view.to_atoms(w[3][:, None] * unit)
    rho1 = do("sum", linear * linear, axis=-1)
    rho2 = do("sum", tensor2 * tensor2, axis=-1) - trace2 * trace2 / 3.0
    rho3 = do("sum", tensor3 * tensor3, axis=-1) - 0.6 * do(
        "sum", linear3 * linear3, axis=-1
    )
    background, d0, dl = _background_terms(
        rho0,
        rho1,
        rho2,
        rho3,
        params["t"][species],
        params["ibar"][species],
        choices,
    )
    reference = _reference_density(params, rc, delr, choices)
    embedding, slope = _embedding_terms(
        background,
        reference[species],
        params["asub"][species],
        params["esub"][species],
    )
    phi, dphi = _phi_terms(
        r, centre, params, reference[centre], rc, delr, choices
    )
    energies = embedding + view.to_atoms(0.5 * phi * weight)
    # dE / d rho_l of the centre atom, gathered onto its edges.
    f0 = view.gather_i(slope * d0)
    f1 = view.gather_i(slope * dl[0])
    f2 = view.gather_i(slope * dl[1])
    f3 = view.gather_i(slope * dl[2])
    a = view.gather_i(linear)
    bu = do(
        "sum",
        do("reshape", view.gather_i(tensor2), (count, 3, 3))
        * unit[:, None, :],
        axis=-1,
    )
    cuu = do(
        "sum",
        do("reshape", view.gather_i(tensor3), (count, 3, 9))
        * do("reshape", outer, (count, 1, 9)),
        axis=-1,
    )
    d = view.gather_i(linear3)
    trace = view.gather_i(trace2)
    au = do("sum", a * unit, axis=-1)
    ubu = do("sum", bu * unit, axis=-1)
    ucuu = do("sum", cuu * unit, axis=-1)
    du = do("sum", d * unit, axis=-1)
    g_w = [
        f0,
        2.0 * f1 * au,
        f2 * (2.0 * ubu - 2.0 * trace / 3.0),
        f3 * (2.0 * ucuu - 1.2 * du),
    ]
    g_unit = (
        (2.0 * f1 * w[1])[:, None] * a
        + (4.0 * f2 * w[2])[:, None] * bu
        + (f3 * w[3])[:, None] * (6.0 * cuu - 1.2 * d)
    )
    g_weight = 0.5 * phi
    g_r = 0.5 * dphi * weight
    for order in range(4):
        g_weight = g_weight + g_w[order] * base[order]
        g_r = g_r - g_w[order] * beta[..., order] / re * w[order]
    g_r = g_r + g_weight * screen * dfc
    along = do("sum", g_unit * unit, axis=-1)
    gradient = g_r[:, None] * unit + (
        g_unit - along[:, None] * unit
    ) / r[:, None]
    if terms is not None:
        gradient = gradient + _screening_gradient(
            g_weight * fc, screen, terms, count
        )
    return energies, gradient, view


def _screening(view, nbrs, species, params):
    """``S_ij`` of every edge (1 when no third atom is near the bond)."""
    triplets = nbrs.triplets
    count = int(view.r.shape[0])
    if triplets is None or int(triplets.center.shape[0]) == 0:
        return view.r * 0.0 + 1.0
    first = triplets.edge_first
    second = triplets.edge_second
    d_first = view.vectors[first]
    d_second = view.vectors[second]
    r1 = do("sum", d_first * d_first, axis=-1)
    r2 = do("sum", d_second * d_second, axis=-1)
    gap = d_second - d_first
    r12 = do("sum", gap * gap, axis=-1)
    centre = species[triplets.center]
    s_first = species[triplets.first]
    s_second = species[triplets.second]
    cmin, cmax = params["cmin"], params["cmax"]
    # Bond i->first screened by second, and bond i->second by first.
    one = _switch(
        r2 / r1,
        r12 / r1,
        cmin[centre, s_first, s_second],
        cmax[centre, s_first, s_second],
    )
    two = _switch(
        r1 / r2,
        r12 / r2,
        cmin[centre, s_second, s_first],
        cmax[centre, s_second, s_first],
    )
    factors = do("concatenate", [one, two], axis=0)
    edges = do("concatenate", [first, second], axis=0)
    blocked = factors <= 0.0
    logs = do("log", do("where", blocked, factors * 0.0 + 1.0, factors))
    zeros = do("where", blocked, factors * 0.0 + 1.0, factors * 0.0)
    total = segment_sum(logs, edges, count)
    hits = segment_sum(zeros, edges, count)
    return do("where", hits > 0.0, total * 0.0, do("exp", total))


class MEAM(Potential[dict[str, Any]]):
    """MEAM from a LAMMPS library and an optional parameter file.

    Parameters
    ----------
    library, meam:
        Paths of ``library.meam`` and the parameter file (``Cu.meam``).
    elements:
        Library names in pair-coeff order, e.g. ``("Cu",)``.
    """

    name = "meam"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=False,
    )

    def __init__(
        self,
        library: str,
        meam: str | None = None,
        elements: tuple[str, ...] | list[str] = ("Cu",),
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        builder: str = "scipy",
        skin: float = 0.5,
        jit: bool = False,
        method: str = "auto",
    ) -> None:
        self.library = read_library(library)
        self.file = read_meam_file(meam)
        self.element_names = tuple(elements)
        unknown = [
            name for name in self.element_names if name not in self.library
        ]
        if unknown:
            raise KeyError(f"MEAM library has no {unknown}")
        self._slot = {
            self.library[name].atomic_number: slot
            for slot, name in enumerate(self.element_names)
        }
        self.rc = float(self.file.rc)
        self.delr = float(self.file.delr)
        largest = max(
            [_CMAX, *(float(value) for value in self.file.cmax.values())]
        )
        # Screening atoms sit within sqrt(ebound) * r_ij <= that of the
        # centre, so the table must reach that far.
        reach = self.rc * math.sqrt(max(1.0, _ebound(largest)))
        self._choices = tuple(
            sorted({int(self.library[n].ibar) for n in self.element_names})
        )
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        super().__init__(
            reach,
            backend=backend,
            dtype=dtype,
            device=device,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout="edges",
        )

    # -- parameters ---------------------------------------------------------
    def _element(self, number: int) -> MEAMElement:
        try:
            return self.library[self.element_names[self._slot[int(number)]]]
        except KeyError:
            raise KeyError(
                f"Element Z={number} is not in the MEAM elements "
                f"{self.element_names}"
            ) from None

    def _ts(self, element: MEAMElement) -> np.ndarray:
        values = np.array(element.t, dtype=float)
        if int(self.file.augt1):
            values[1] = values[1] + 0.6 * values[3]
        return values

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        found = [self._element(z) for z in key]
        slots = [self._slot[z] for z in key]
        sums = np.array([_shell_sums(e.lattice) for e in found])
        size = len(key)
        cmin = np.full((size, size, size), _CMIN)
        cmax = np.full((size, size, size), _CMAX)
        for a in range(size):
            for b in range(size):
                lo, hi = sorted((slots[a], slots[b]))
                for c in range(size):
                    cmin[a, b, c] = self.file.cmin.get(
                        (lo, hi, slots[c]), _CMIN
                    )
                    cmax[a, b, c] = self.file.cmax.get(
                        (lo, hi, slots[c]), _CMAX
                    )
        data = {
            "re": np.array([_nearest(e) for e in found]),
            "rozero": np.array([e.rozero for e in found]),
            "beta": np.array([e.beta for e in found], dtype=float),
            "t": np.array([self._ts(e) for e in found]),
            "z": np.array([float(e.z) for e in found]),
            "alpha": np.array([e.alpha for e in found]),
            "esub": np.array([e.esub for e in found]),
            "asub": np.array([e.asub for e in found]),
            "s1": sums[:, 0],
            "s2": sums[:, 1],
            "s3": sums[:, 2],
            "cmin": cmin,
            "cmax": cmax,
        }
        params = {name: self._to_backend(value) for name, value in data.items()}
        params["ibar"] = self._to_backend(
            np.array([int(e.ibar) for e in found], dtype=np.int64)
        )
        params["index"] = self._to_backend(np.arange(size, dtype=np.int64))
        self._param_cache[key] = params
        return params

    # -- neighbour tables ---------------------------------------------------
    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        pairs = nbrs.pairs.to_backend("numpy")
        view = pair_view(system, pairs)
        triplets = build_triplets(
            pairs, np.asarray(view.r), self.cutoff + self.skin
        )
        return dc.replace(
            nbrs, triplets=triplets.to_backend(self.backend, self.device)
        )

    # -- kernels --------------------------------------------------------------
    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        """Energies, and closed-form forces and stress when asked for.

        ``dE / d(edge vector)`` comes from :func:`_meam_gradient`; an edge
        ``i -> j`` pushes ``+g`` on ``i`` and ``-g`` on ``j``, and the
        virial is ``sum d_ij (x) g_ij`` (the strain derivative).
        """
        out: dict[str, Any] = {}
        if "forces" not in want and "stress" not in want:
            energies = self.per_atom_energy(system, nbrs, params)
        else:
            energies, gradient, view = _meam_gradient(
                system, nbrs, params, self.rc, self.delr, self._choices
            )
            if "forces" in want:
                out["forces"] = view.to_atoms(gradient) - segment_sum(
                    gradient, view.neighbour, view.n_atoms
                )
            if "stress" in want:
                outer = view.vectors[:, :, None] * gradient[:, None, :]
                if system.n_graphs == 1:
                    virial = do("sum", outer, axis=0)[None]
                else:
                    virial = graph_sum(view.to_atoms(outer), system)
                virial = 0.5 * (virial + do("swapaxes", virial, -1, -2))
                out["stress"] = virial / graph_volume(system)[:, None, None]
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        return out

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        species = system.species
        view = pair_view(system, nbrs.pairs)
        r = view.r
        centre = view.gather_i(species)
        neighbour = view.gather_j(species)
        weight = _screening(view, nbrs, species, params) * _radial_cutoff(
            r, self.rc, self.delr
        )
        re = params["re"][neighbour]
        beta = params["beta"][neighbour]
        rozero = params["rozero"][neighbour]
        scaled = r / re - 1.0
        w = [
            rozero * do("exp", -beta[..., order] * scaled) * weight
            for order in range(4)
        ]
        unit = view.vectors / r[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        cubic = outer[:, :, :, None] * unit[:, None, None, :]
        count = int(r.shape[0])
        rho0 = view.to_atoms(w[0])
        linear = view.to_atoms(w[1][:, None] * unit)
        tensor2 = view.to_atoms(
            do("reshape", w[2][:, None, None] * outer, (count, 9))
        )
        trace2 = view.to_atoms(w[2])
        tensor3 = view.to_atoms(
            do("reshape", w[3][:, None, None, None] * cubic, (count, 27))
        )
        linear3 = view.to_atoms(w[3][:, None] * unit)
        rho1 = do("sum", linear * linear, axis=-1)
        rho2 = do("sum", tensor2 * tensor2, axis=-1) - trace2 * trace2 / 3.0
        rho3 = do("sum", tensor3 * tensor3, axis=-1) - 0.6 * do(
            "sum", linear3 * linear3, axis=-1
        )
        background = _background(
            rho0,
            rho1,
            rho2,
            rho3,
            params["t"][species],
            params["ibar"][species],
            self._choices,
        )
        reference = _reference_density(
            params, self.rc, self.delr, self._choices
        )
        embedding = _embedding(
            background,
            reference[species],
            params["asub"][species],
            params["esub"][species],
        )
        phi = _phi(
            r,
            centre,
            params,
            reference[centre],
            self.rc,
            self.delr,
            self._choices,
        )
        pair = view.to_atoms(0.5 * phi * weight)
        return embedding + pair
