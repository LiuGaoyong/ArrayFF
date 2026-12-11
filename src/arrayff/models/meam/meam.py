"""MEAM with reference-structure pair potentials and elliptical screening.

The kernel runs on the cached pair table and on the
:class:`~arrayff.neighbors._manybody.TripletList` built from it, and goes
through :func:`~arrayff.core.dispatch.do`, so it works on every backend.
Forces and stress are closed-form (``analytic``, see ``_meam_terms``) and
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
import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from ase import Atoms

from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.meam_library import (
    MEAMElement,
    read_library,
    read_meam_file,
)
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors._manybody import TripletList, build_triplets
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


def _prune_triplets(
    triplets: TripletList,
    vectors: np.ndarray,
    rc: float,
    bound: float,
    margin: float,
) -> TripletList:
    """Drop the triplets whose ``s_ijk`` cannot matter (numpy, build time).

    A triplet carries the bond ``i -> first`` screened by ``second`` and
    the bond ``i -> second`` screened by ``first``.  One direction is dead
    while its bond is at least ``rc`` long (``fc = dfc = 0`` multiply every
    use of that ``S_ij``) or a screening distance squared exceeds
    ``bound * r_ij^2`` (``s_ijk = 1``, all slopes 0, see
    :func:`_switch_terms`).  A triplet goes when both directions are dead
    for every distance within ``margin`` (the Verlet skin) of today's, so
    the pruned table stays exact while the neighbour cache reuses it.
    """
    if len(triplets) == 0:
        return triplets
    first = np.asarray(triplets.edge_first)
    second = np.asarray(triplets.edge_second)
    # Relative slack for rounding (also in float32 kernels); errs on keep.
    slack = 1e-4
    length = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    # Per edge: can it be a bond inside rc, and the distance beyond which
    # a third atom is outside its ellipse (``far`` is ``d > reach``).
    near = length - margin < rc * (1.0 + slack)
    if math.isinf(bound):
        # No ellipse test: only ``rc`` decides, so skip the gap distances.
        index = np.flatnonzero(near[first] | near[second])
        if len(index) == len(first):
            return triplets
        return _take_triplets(triplets, index)
    reach = margin + math.sqrt(bound * (1.0 + slack)) * (length + margin)
    reach2 = reach * reach
    one = near[first] & (length[second] <= reach[first])
    two = near[second] & (length[first] <= reach[second])
    index = np.flatnonzero(one | two)
    a, b = first[index], second[index]
    gap = vectors[b] - vectors[a]
    across = np.einsum("ij,ij->i", gap, gap)
    alive = (one[index] & (across <= reach2[a])) | (
        two[index] & (across <= reach2[b])
    )
    index = index[alive]
    if len(index) == len(first):
        return triplets
    return _take_triplets(triplets, index)


def _take_triplets(triplets: TripletList, index: np.ndarray) -> TripletList:
    """The triplets at positions ``index`` (numpy)."""
    values = {}
    for field in dc.fields(triplets):
        value = getattr(triplets, field.name)
        if value is not None:
            values[field.name] = np.take(np.asarray(value), index)
    return TripletList(**values)


# -- kernels (backend agnostic, ``do`` only) ---------------------------------
# A single forward pass.  Each ``*_terms`` helper returns its value together
# with the hand-written derivative the closed-form forces need, or ``None``
# in place of the derivative when ``slopes=False`` (energies and the
# autodiff path).  :func:`_meam_terms` chains them (embedding -> partial
# densities -> edge weights and unit vectors, pair term, cutoff, and the
# screening factors of every triplet); ``per_atom_energy`` and ``analytic``
# both call it, so the energy has one source.


def _cutoff_terms(r, rc, delr, slopes=True) -> tuple[Any, Any]:
    """``fc`` and ``d fc / dr``.

    ``fc`` is 1 below ``rc - delr``, ``(1 - (1 - x)^4)^2`` across, 0 beyond
    ``rc``.
    """
    x = (rc - r) / delr
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    if not slopes:
        return inner * inner, None
    slope = -8.0 * inner * tail / delr
    return inner * inner, do("where", live, slope, slope * 0.0)


def _g_terms(gamma, ibar, choices, slopes=True) -> tuple[Any, Any]:
    """``G(Gamma)`` for every ``ibar`` form present and ``dG / dGamma``.

    The forms follow the LAMMPS docs.
    """

    def one(value: int) -> tuple[Any, Any]:
        if value in (0, 4):
            shifted = 1.0 + gamma
            live = shifted > 1e-12
            safe = do("where", live, shifted, shifted * 0.0 + 1e-12)
            root = do("sqrt", safe)
            if not slopes:
                return root, None
            return root, do("where", live, 0.5 / root, root * 0.0)
        if value == 1:
            g = do("exp", 0.5 * gamma)
            return g, (0.5 * g if slopes else None)
        if value == 3:
            decay = do("exp", -gamma)
            denominator = 1.0 + decay
            if not slopes:
                return 2.0 / denominator, None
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
            if not slopes:
                return sign * root, None
            return sign * root, do("where", live, 0.5 / root, root * 0.0)
        raise NotImplementedError(f"MEAM ibar={value} is not implemented")

    value, slope = one(choices[0])
    for choice in choices[1:]:
        g, dg = one(choice)
        chosen = ibar == choice
        value = do("where", chosen, g, value)
        if slopes:
            slope = do("where", chosen, dg, slope)
    return value, slope


def _g(gamma: Any, ibar: Any, choices: tuple[int, ...]) -> Any:
    """``G(Gamma)`` alone (the value of :func:`_g_terms`)."""
    return _g_terms(gamma, ibar, choices, slopes=False)[0]


def _background_terms(
    rho0, rho1, rho2, rho3, t, ibar, choices, slopes=True
) -> tuple[Any, Any, Any]:
    """``rho0 G(Gamma)`` (zero where there is no density) and its
    derivatives in ``rho0`` and in ``rho1`` .. ``rho3``."""
    occupied = rho0 > 0.0
    safe = do("where", occupied, rho0, rho0 * 0.0 + 1.0)
    gamma = (t[..., 1] * rho1 + t[..., 2] * rho2 + t[..., 3] * rho3) / (
        safe * safe
    )
    g, dg = _g_terms(gamma, ibar, choices, slopes)
    zero = rho0 * 0.0
    value = do("where", occupied, rho0 * g, zero)
    if not slopes:
        return value, None, None
    d0 = do("where", occupied, g - 2.0 * gamma * dg, zero)
    scale = do("where", occupied, dg / safe, zero)
    return value, d0, [scale * t[..., order] for order in (1, 2, 3)]


def _embedding_terms(
    background, reference, asub, esub, slopes=True
) -> tuple[Any, Any]:
    """Embedding energy and its derivative in ``background``."""
    ratio = background / reference
    positive = ratio > 0.0
    log = do("log", do("where", positive, ratio, ratio * 0.0 + 1.0))
    scale = asub * esub
    zero = ratio * 0.0
    value = do("where", positive, scale * ratio * log, zero)
    if not slopes:
        return value, None
    slope = do("where", positive, scale * (log + 1.0) / reference, zero)
    return value, slope


def _shell_terms(
    r, species, params, rc, delr, choices, slopes=True, cutoff=None
) -> tuple[Any, Any]:
    """Background density of the reference shell of ``species`` at ``r``,
    and its derivative in ``r``."""
    re = params["re"][species]
    rozero = params["rozero"][species]
    beta = params["beta"][species]
    fc, dfc = _cutoff_terms(r, rc, delr, slopes) if cutoff is None else cutoff
    scaled = r / re - 1.0
    z = params["z"][species]
    if params.get("zero_angular_ref", False):
        base0 = rozero * do("exp", -beta[..., 0] * scaled)
        value = z * base0 * fc
        if not slopes:
            return value, None
        dw0 = base0 * (dfc - beta[..., 0] / re * fc)
        return value, z * dw0
    w, dw = [], []
    for k in range(4):
        base = rozero * do("exp", -beta[..., k] * scaled)
        w.append(base * fc)
        if slopes:
            dw.append(base * (dfc - beta[..., k] / re * fc))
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
        slopes,
    )
    if not slopes:
        return value, None
    slope = d0 * z * dw[0]
    for k, s in enumerate(sums):
        slope = slope + dl[k] * 2.0 * s * w[k + 1] * dw[k + 1]
    return value, slope


def _reference_density(params, rc, delr, choices):
    """``(S,)`` background density of each element's reference crystal.

    It is the shell density at ``r = re``, computed from ``params`` so it
    follows (and is differentiable in) ``re``, ``rozero``, ``beta``, ``t``.
    """
    return _shell_terms(
        params["re"], params["index"], params, rc, delr, choices, False
    )[0]


def _phi_terms(
    r, species, params, reference, rc, delr, choices, slopes=True, cutoff=None
) -> tuple[Any, Any]:
    """Pair potential of the reference crystal of ``species`` and its
    derivative in ``r``.

    ``reference`` is the reference density of ``species`` (per entry).
    """
    rho, drho = _shell_terms(
        r, species, params, rc, delr, choices, slopes, cutoff=cutoff
    )
    esub = params["esub"][species]
    embedding, slope = _embedding_terms(
        rho, reference, params["asub"][species], esub, slopes
    )
    re = params["re"][species]
    alpha = params["alpha"][species]
    astar = alpha * (r / re - 1.0)
    decay = do("exp", -astar)
    rose = -esub * (1.0 + astar) * decay
    factor = 2.0 / params["z"][species]
    if not slopes:
        return factor * (rose - embedding), None
    drose = esub * alpha / re * astar * decay
    return factor * (rose - embedding), factor * (drose - slope * drho)


def _switch_terms(xik, xjk, cmin, cmax, slopes=True) -> tuple[Any, Any, Any]:
    """``s_ijk`` and its derivatives in ``xik`` and ``xjk``.

    ``s_ijk`` is 1 outside the ellipse and the switch of ``C`` inside it.
    """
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
    if not slopes:
        return value, None, None
    dsdc = do("where", live, 8.0 * inner * tail / width, zero)
    dsdc = do("where", outside, zero, dsdc)
    cross = 2.0 * difference * numerator / (safe * safe)
    dik = dsdc * ((2.0 - 2.0 * difference) / safe + cross)
    djk = dsdc * ((2.0 + 2.0 * difference) / safe - cross)
    return value, dik, djk


def _screening_terms(
    view, nbrs, species, params, slopes=True
) -> tuple[Any, Any]:
    """``S_ij`` of every edge (1 when no third atom is near the bond), plus
    the triplet terms its derivative needs (``None`` without slopes)."""
    triplets = nbrs.triplets
    count = int(view.r.shape[0])
    if triplets is None or int(triplets.center.shape[0]) == 0:
        return view.r * 0.0 + 1.0, None
    first = triplets.edge_first
    second = triplets.edge_second
    d_first = view.vectors[first]
    d_second = view.vectors[second]
    r2_edges = view.r * view.r
    r1 = r2_edges[first]
    r2 = r2_edges[second]
    gap = d_second - d_first
    r12 = do("sum", gap * gap, axis=-1)
    centre = species[triplets.center]
    s_first = species[triplets.first]
    s_second = species[triplets.second]
    cmin, cmax = params["cmin"], params["cmax"]
    # Bond i->first screened by second, and bond i->second by first.
    one, a1, b1 = _switch_terms(
        r2 / r1,
        r12 / r1,
        cmin[centre, s_first, s_second],
        cmax[centre, s_first, s_second],
        slopes,
    )
    two, a2, b2 = _switch_terms(
        r1 / r2,
        r12 / r2,
        cmin[centre, s_second, s_first],
        cmax[centre, s_second, s_first],
        slopes,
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
    if not slopes:
        return screen, None
    parts = (first, second, d_first, d_second, gap, r1, r2, r12)
    return screen, (parts, (a1, b1, a2, b2, blocked, safe))


def _screening(view, nbrs, species, params):
    """``S_ij`` alone (the value of :func:`_screening_terms`)."""
    return _screening_terms(view, nbrs, species, params, slopes=False)[0]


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
    return segment_sum(g_first, first, count) + segment_sum(
        g_second, second, count
    )


def _meam_terms(system, nbrs, params, rc, delr, choices, derivatives):
    """``(energies (N,), dE / d(edge vector) (E, 3), pair view)``.

    With ``derivatives=False`` the gradient is ``None`` and no slope is
    computed; the energies are the same expressions either way.
    """
    species = system.species
    view = pair_view(system, nbrs.pairs)
    r = view.r
    count = int(r.shape[0])
    centre = view.gather_i(species)
    neighbour = view.gather_j(species)
    screen, terms = _screening_terms(view, nbrs, species, params, derivatives)
    fc, dfc = _cutoff_terms(r, rc, delr, derivatives)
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
    ux, uy, uz = unit[:, 0], unit[:, 1], unit[:, 2]
    uxx, uyy, uzz = ux * ux, uy * uy, uz * uz
    uxy, uxz, uyz = ux * uy, ux * uz, uy * uz
    # Exploit total symmetry of u_a u_b (6 unique) and u_a u_b u_c (10 unique)
    # to cut tensor2/tensor3 scatter-gather bandwidth by 33% / 63%.
    u2_sym = do("stack", [uxx, uyy, uzz, uxy, uxz, uyz], axis=-1)
    u3_sym = do(
        "stack",
        [
            uxx * ux,
            uyy * uy,
            uzz * uz,
            uxx * uy,
            uxx * uz,
            ux * uyy,
            uyy * uz,
            ux * uzz,
            uy * uzz,
            uxy * uz,
        ],
        axis=-1,
    )
    rho0 = view.to_atoms(w[0])
    linear = view.to_atoms(w[1][:, None] * unit)
    tensor2 = view.to_atoms(w[2][:, None] * u2_sym)
    trace2 = view.to_atoms(w[2])
    tensor3 = view.to_atoms(w[3][:, None] * u3_sym)
    linear3 = view.to_atoms(w[3][:, None] * unit)
    rho1 = do("sum", linear * linear, axis=-1)
    t2_sq = tensor2 * tensor2
    rho2 = (
        t2_sq[:, 0]
        + t2_sq[:, 1]
        + t2_sq[:, 2]
        + 2.0 * (t2_sq[:, 3] + t2_sq[:, 4] + t2_sq[:, 5])
        - trace2 * trace2 / 3.0
    )
    t3_sq = tensor3 * tensor3
    rho3 = (
        t3_sq[:, 0]
        + t3_sq[:, 1]
        + t3_sq[:, 2]
        + 3.0
        * (
            t3_sq[:, 3]
            + t3_sq[:, 4]
            + t3_sq[:, 5]
            + t3_sq[:, 6]
            + t3_sq[:, 7]
            + t3_sq[:, 8]
        )
        + 6.0 * t3_sq[:, 9]
        - 0.6 * do("sum", linear3 * linear3, axis=-1)
    )
    background, d0, dl = _background_terms(
        rho0,
        rho1,
        rho2,
        rho3,
        params["t"][species],
        params["ibar"][species],
        choices,
        derivatives,
    )
    reference = _reference_density(params, rc, delr, choices)
    embedding, slope = _embedding_terms(
        background,
        reference[species],
        params["asub"][species],
        params["esub"][species],
        derivatives,
    )
    phi, dphi = _phi_terms(
        r,
        centre,
        params,
        reference[centre],
        rc,
        delr,
        choices,
        derivatives,
        cutoff=(fc, dfc),
    )
    energies = embedding + view.to_atoms(0.5 * phi * weight)
    if not derivatives:
        return energies, None, view
    # dE / d rho_l of the centre atom, gathered onto its edges.
    f0 = view.gather_i(slope * d0)
    f1 = view.gather_i(slope * dl[0])
    f2 = view.gather_i(slope * dl[1])
    f3 = view.gather_i(slope * dl[2])
    a = view.gather_i(linear)
    b_sym = view.gather_i(tensor2)
    b00, b11, b22 = b_sym[:, 0], b_sym[:, 1], b_sym[:, 2]
    b01, b02, b12 = b_sym[:, 3], b_sym[:, 4], b_sym[:, 5]
    bu = do(
        "stack",
        [
            b00 * ux + b01 * uy + b02 * uz,
            b01 * ux + b11 * uy + b12 * uz,
            b02 * ux + b12 * uy + b22 * uz,
        ],
        axis=-1,
    )
    c_sym = view.gather_i(tensor3)
    c000, c111, c222 = c_sym[:, 0], c_sym[:, 1], c_sym[:, 2]
    c001, c002, c011 = c_sym[:, 3], c_sym[:, 4], c_sym[:, 5]
    c112, c022, c122 = c_sym[:, 6], c_sym[:, 7], c_sym[:, 8]
    c012 = c_sym[:, 9]
    cuu = do(
        "stack",
        [
            c000 * uxx
            + c011 * uyy
            + c022 * uzz
            + 2.0 * (c001 * uxy + c002 * uxz + c012 * uyz),
            c001 * uxx
            + c111 * uyy
            + c122 * uzz
            + 2.0 * (c011 * uxy + c012 * uxz + c112 * uyz),
            c002 * uxx
            + c112 * uyy
            + c222 * uzz
            + 2.0 * (c012 * uxy + c022 * uxz + c122 * uyz),
        ],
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
    data_subdir: ClassVar[str] = "meam"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=False,
    )

    def __init__(
        self,
        library: str | pathlib.Path,
        meam: str | pathlib.Path | None = None,
        elements: tuple[str, ...] | list[str] = ("Cu",),
        *,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        self.library = read_library(
            resolve_potential(library, self.data_subdir)
        )
        meam_path = (
            None
            if meam is None
            else resolve_potential(meam, self.data_subdir)
        )
        self.file = read_meam_file(meam_path)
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
        self._name_slot = {
            name: slot for slot, name in enumerate(self.element_names)
        }
        self.rc = float(self.file.rc)
        self.delr = float(self.file.delr)
        largest = max(
            [_CMAX, *(float(value) for value in self.file.cmax.values())]
        )
        # Screening atoms sit within sqrt(ebound) * r_ij <= that of the
        # centre, so the table must reach that far.
        reach = self.rc * math.sqrt(max(1.0, _ebound(largest)))
        #: Prune triplets on the ellipse too (``False``: on ``rc`` alone,
        #: for trainable Cmin / Cmax), see :func:`_prune_triplets`.
        self._prune_ellipse = True
        #: Pair table the cached triplet tables were built for, see _table.
        self._triplets_for: Neighbors | None = None
        self._extended: Neighbors | None = None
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
            element_map=element_map,
        )

    # -- parameters ---------------------------------------------------------
    def _slot_of(self, number: int) -> int:
        z = int(number)
        if z in self._symbol_lookup:
            name = self._symbol_lookup[z]
            if name in self._name_slot:
                return self._name_slot[name]
        mapped = self._z_lookup.get(z, z)
        if mapped in self._slot:
            return self._slot[mapped]
        raise KeyError(
            f"Element Z={number} is not in the MEAM elements "
            f"{self.element_names}"
        )

    def _element(self, number: int) -> MEAMElement:
        return self.library[self.element_names[self._slot_of(number)]]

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
        slots = [self._slot_of(z) for z in key]
        found = [self.library[self.element_names[s]] for s in slots]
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
        params["zero_angular_ref"] = bool(np.all(sums == 0.0))
        self._param_cache[key] = params
        return params

    # -- neighbour tables ---------------------------------------------------
    def _verlet_pairs(self, atoms: Atoms) -> Neighbors:
        """The cached Verlet pair table, without triplets.

        Monte Carlo cluster updates only read the pairs, so a rebuild there
        does not pay for the triplets of the whole system.  In memo mode
        (training) the full tables are memoised per structure instead.
        """
        if self._neighbors.memoizing:
            return super()._table(atoms)
        return self._neighbors.get(
            atoms,
            self._cutoff_for(atoms),
            lambda radius: Neighbors(pairs=self._build_table(atoms, radius)),
            self._table_options(),
        )

    def _table(self, atoms: Atoms) -> Neighbors:
        """Pairs from :meth:`_verlet_pairs` plus triplets built on demand.

        The triplets are tied to the pair table object: they are rebuilt
        with it and kept while the cache reuses it (an in-place wrap fix
        only rewrites image shifts, which triplets do not store).
        """
        if self._neighbors.memoizing:
            return super()._table(atoms)
        nbrs = self._verlet_pairs(atoms)
        if self._triplets_for is not nbrs or self._extended is None:
            # Prune at the cache's reference positions (those of the build,
            # or of the last wrap fix, which match the current shifts):
            # every later geometry stays within ``skin / 2`` of them.
            reference = atoms.copy()
            anchor = self._neighbors._positions
            if anchor is not None:
                reference.positions = anchor
            self._extended = self._extend_neighbors(
                System.from_atoms(reference), nbrs
            )
            self._triplets_for = nbrs
        return self._extended

    def clear_cache(self) -> None:
        super().clear_cache()
        self._triplets_for = None
        self._extended = None

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        return self._with_triplets(system, nbrs, self.skin)

    def _extend_once(self, system: System, nbrs: Neighbors) -> Neighbors:
        """:meth:`_extend_neighbors` for a table evaluated exactly once.

        Prunes without the Verlet margin: valid only for today's positions.
        """
        return self._with_triplets(system, nbrs, 0.0)

    def _with_triplets(
        self, system: System, nbrs: Neighbors, margin: float
    ) -> Neighbors:
        pairs = nbrs.pairs.to_backend("numpy")
        view = pair_view(system, pairs)
        triplets = build_triplets(
            pairs, np.asarray(view.r), self.cutoff + self.skin
        )
        # Read the file now: callers may swap ``self.file`` after __init__.
        bound = math.inf
        if self._prune_ellipse:
            bound = max(
                _ebound(float(value))
                for value in (_CMAX, *self.file.cmax.values())
            )
        triplets = _prune_triplets(
            triplets, np.asarray(view.vectors), self.rc, bound, margin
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

        ``dE / d(edge vector)`` comes from :func:`_meam_terms`; an edge
        ``i -> j`` pushes ``+g`` on ``i`` and ``-g`` on ``j``, and the
        virial is ``sum d_ij (x) g_ij`` (the strain derivative).
        """
        out: dict[str, Any] = {}
        derivatives = "forces" in want or "stress" in want
        energies, gradient, view = _meam_terms(
            system, nbrs, params, self.rc, self.delr, self._choices, derivatives
        )
        if gradient is not None:
            if "forces" in want:
                out["forces"] = view.to_atoms(gradient) - segment_sum(
                    gradient, view.neighbour, view.n_atoms
                )
            if "stress" in want:
                if system.n_graphs == 1:
                    virial = do(
                        "einsum", "ei,ej->ij", view.vectors, gradient
                    )[None]
                else:
                    outer = view.vectors[:, :, None] * gradient[:, None, :]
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
        return _meam_terms(
            system, nbrs, params, self.rc, self.delr, self._choices, False
        )[0]
