"""MEAM (1NN and 2NN) with reference-structure pair potentials and screening.

The kernel runs on the cached pair table and on the
:class:`~arrayff.neighbors._manybody.TripletList` built from it, and goes
through :func:`~arrayff.core.dispatch.do`, so it works on every backend.
Forces and stress are closed-form (``analytic``, see ``_meam_terms``) and
stay differentiable in the parameters; ``method="autodiff"`` differentiates
the energy instead.  Per-atom energies are the embedding energy plus half of
every screened pair.

Supports:
* 1NN and 2NN (``nn2=1``) reference-crystal pair potentials (Lee & Baskes);
* Reference lattices ``fcc``, ``bcc``, ``hcp``, ``dia``, ``sc``, ``dim``,
  ``b1``, ``b2``, ``l12`` (pure elements and binary alloy reference pairs);
* ``erose_form`` (0, 1, 2) with ``attrac`` / ``repuls`` anharmonic terms;
* ``ialloy`` (0, 1, 2) angular weighting, ``augt1`` and ``ibar`` (0/1/3/4/-5).
"""

from __future__ import annotations

import dataclasses as dc
import math
import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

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
#: Number of 2NN recursion terms matching LAMMPS ``meam_setup_done.cpp``.
_NN2_TERMS = 10


@dc.dataclass(frozen=True)
class _LatticeSpec:
    """Geometric constants of a MEAM reference crystal."""

    re_factor: float  # re / alat
    z1: float
    z2: float
    a2: float  # r2 / r1
    cref: float  # screening ellipse parameter C for 2NN atoms
    nscr: int  # number of 1NN atoms screening each 2NN bond
    s1: float
    s2: float
    s3: float


_LATTICE_SPECS: dict[str, _LatticeSpec] = {
    "fcc": _LatticeSpec(
        1.0 / math.sqrt(2.0), 12.0, 6.0, math.sqrt(2.0), 1.0, 4, 0.0, 0.0, 0.0
    ),
    "bcc": _LatticeSpec(
        math.sqrt(3.0) / 2.0,
        8.0,
        6.0,
        2.0 / math.sqrt(3.0),
        2.0,
        4,
        0.0,
        0.0,
        0.0,
    ),
    "hcp": _LatticeSpec(
        1.0, 12.0, 6.0, math.sqrt(2.0), 1.0, 4, 0.0, 0.0, 1.0 / 3.0
    ),
    "dia": _LatticeSpec(
        math.sqrt(3.0) / 4.0,
        4.0,
        12.0,
        math.sqrt(8.0 / 3.0),
        0.5,
        1,
        0.0,
        0.0,
        32.0 / 9.0,
    ),
    "sc": _LatticeSpec(1.0, 6.0, 12.0, math.sqrt(2.0), 1.0, 2, 0.0, 0.0, 0.0),
    "dim": _LatticeSpec(1.0, 1.0, 0.0, 1.0, 2.0, 0, 1.0, 2.0 / 3.0, 0.4),
    "b1": _LatticeSpec(0.5, 6.0, 12.0, math.sqrt(2.0), 1.0, 2, 0.0, 0.0, 0.0),
    "b2": _LatticeSpec(
        math.sqrt(3.0) / 2.0,
        8.0,
        6.0,
        2.0 / math.sqrt(3.0),
        2.0,
        4,
        0.0,
        0.0,
        0.0,
    ),
    "l12": _LatticeSpec(
        1.0 / math.sqrt(2.0), 12.0, 6.0, math.sqrt(2.0), 1.0, 4, 0.0, 0.0, 0.0
    ),
}


def _lattice_spec(lattice: str) -> _LatticeSpec:
    key = lattice.lower()
    if key not in _LATTICE_SPECS:
        raise NotImplementedError(
            f"MEAM lattice {lattice!r} is not implemented"
        )
    return _LATTICE_SPECS[key]


def _nearest_factor(lattice: str) -> float:
    """``re / alat`` of the reference lattice."""
    return _lattice_spec(lattice).re_factor


def _nearest(element: MEAMElement) -> float:
    return element.alat * _nearest_factor(element.lattice)


def _shell_sums(lattice: str) -> tuple[float, float, float]:
    """``(s1, s2, s3)``: angular sums of the reference shell."""
    spec = _lattice_spec(lattice)
    return spec.s1, spec.s2, spec.s3


def _fcut_scalar(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    tail = 1.0 - x
    inner = 1.0 - tail * tail * tail * tail
    return inner * inner


def _screen_2nn(cref: float, nscr: int, cmin: float, cmax: float) -> float:
    """Reference-crystal 2NN screening factor ``S_2nn``."""
    if nscr <= 0 or cmax <= cmin:
        return 0.0
    s = _fcut_scalar((cref - cmin) / (cmax - cmin))
    return float(s**nscr)


def _ebound(cmax: float) -> float:
    if cmax <= 2.0:
        return 1.0
    return cmax * cmax / (4.0 * (cmax - 1.0))


def _prune_triplets(
    triplets: TripletList,
    vectors: np.ndarray,
    rc: float,
    bound: float,
    margin: float,
) -> TripletList:
    """Drop the triplets whose ``s_ijk`` cannot matter (numpy, build time)."""
    if len(triplets) == 0:
        return triplets
    first = np.asarray(triplets.edge_first)
    second = np.asarray(triplets.edge_second)
    slack = 1e-4
    length = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    near = length - margin < rc * (1.0 + slack)
    if math.isinf(bound):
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


def _cutoff_terms(r, rc, delr, slopes=True) -> tuple[Any, Any]:
    """``fc`` and ``d fc / dr``."""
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
    """``G(Gamma)`` for every ``ibar`` form present and ``dG / dGamma``."""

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
            arg = do(
                "where",
                -gamma > 100.0,
                gamma * 0.0 + 100.0,
                do("where", -gamma < -100.0, gamma * 0.0 - 100.0, -gamma),
            )
            decay = do("exp", arg)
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
    """``rho0 G(Gamma)`` and its derivatives in ``rho0`` and ``rho1..3``."""
    occupied = rho0 > 1e-30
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


def _rose_terms(
    r, re, alpha, esub, attrac, repuls, erose_form, slopes=True
) -> tuple[Any, Any]:
    """Universal Rose equation of state and ``d E_u / d r``."""
    rr = r / re
    astar = alpha * (rr - 1.0)
    decay = do("exp", -astar)
    d = do("where", astar < 0.0, repuls, attrac)
    a2 = astar * astar
    a3 = a2 * astar
    if erose_form == 2:
        poly = 1.0 + astar + d * a3
        val = -esub * poly * decay
        if not slopes:
            return val, None
        dpoly_da = 1.0 + 3.0 * d * a2
        dval = -esub * (dpoly_da - poly) * decay * (alpha / re)
        return val, dval
    # erose_form == 0 (default) or 1
    inv_rr = 1.0 / rr
    a3_term = d * a3 * inv_rr
    poly = 1.0 + astar + a3_term
    val = -esub * poly * decay
    if not slopes:
        return val, None
    da_dr = alpha / re
    dpoly_dr = da_dr + d * (
        3.0 * a2 * da_dr * inv_rr - a3 * (inv_rr * inv_rr / re)
    )
    dval = -esub * (dpoly_dr - poly * da_dr) * decay
    return val, dval


def _shell_terms(
    r, species, params, rc, delr, choices, slopes=True, cutoff=None
) -> tuple[Any, Any]:
    """Background density of the pure-element reference crystal at ``r``.

    Follows LAMMPS ``meam_setup_done.cpp``: no pair cutoff ``fc`` enters the
    reference crystal density, and when ``nn2`` is active the 2NN shell
    ``z2 * s2nn * rho0(a2 * r)`` is included.
    """
    re = params["re"][species]
    rozero = params["rozero"][species]
    beta = params["beta"][species]
    scaled = r / re - 1.0
    z = params["z"][species]
    z2 = params["z2"][species]
    a2 = params["a2"][species]
    s2nn = params["s2nn"][species]
    has_nn2 = bool(params.get("has_nn2", False))

    base0 = rozero * do("exp", -beta[..., 0] * scaled)
    rho0 = z * base0
    drho0 = -z * (beta[..., 0] / re) * base0 if slopes else None
    if has_nn2:
        scaled2 = (a2 * r) / re - 1.0
        base0_2 = rozero * do("exp", -beta[..., 0] * scaled2)
        z2s = z2 * s2nn
        rho0 = rho0 + z2s * base0_2
        if slopes:
            drho0 = drho0 - z2s * (beta[..., 0] * a2 / re) * base0_2

    if params.get("zero_angular_ref", False):
        return rho0, drho0

    w = [base0]
    dw = [-(beta[..., 0] / re) * base0] if slopes else []
    for k in range(1, 4):
        base = rozero * do("exp", -beta[..., k] * scaled)
        w.append(base)
        if slopes:
            dw.append(-(beta[..., k] / re) * base)
    sums = [params[name][species] for name in ("s1", "s2", "s3")]
    rho = [s * w[k + 1] ** 2 for k, s in enumerate(sums)]
    value, d0, dl = _background_terms(
        rho0,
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
    slope = d0 * drho0
    for k, s in enumerate(sums):
        slope = slope + dl[k] * 2.0 * s * w[k + 1] * dw[k + 1]
    return value, slope


def _reference_density(params, rc, delr, choices):
    """``(S,)`` equilibrium reference background density ``rho0_ref``.

    Matches LAMMPS ``meam_setup_done.cpp``: ``rho0_re`` includes the 2NN shell
    when active; for ``ibar <= 0`` ``rho_ref0 = rho0_re``, while for
    ``ibar > 0`` it is multiplied by ``G(Gamma_ref)`` where ``Gamma_ref`` uses
    the 1NN coordination ``Z1^2`` denominator.
    """
    rozero = params["rozero"]
    z1 = params["z"]
    rho0_re = z1 * rozero
    if params.get("has_nn2", False):
        a2 = params["a2"]
        beta0 = params["beta"][..., 0]
        rho0_re = rho0_re + (
            params["z2"]
            * params["s2nn"]
            * rozero
            * do("exp", -beta0 * (a2 - 1.0))
        )
    if params.get("zero_angular_ref", False):
        return rho0_re
    t = params["t"]
    gam_ref = (
        t[..., 1] * params["s1"]
        + t[..., 2] * params["s2"]
        + t[..., 3] * params["s3"]
    ) / (z1 * z1)
    g_ref = _g(gam_ref, params["ibar"], choices)
    return do("where", params["ibar"] > 0, rho0_re * g_ref, rho0_re)


def _psi_single_terms(
    r, species, params, reference, rc, delr, choices, slopes=True
) -> tuple[Any, Any]:
    """``(2 / Z1) * (E_u(r) - F(rho_ref(r)))`` and its derivative in ``r``."""
    rho, drho = _shell_terms(r, species, params, rc, delr, choices, slopes)
    esub = params["esub"][species]
    embedding, slope = _embedding_terms(
        rho, reference, params["asub"][species], esub, slopes
    )
    rose, drose = _rose_terms(
        r,
        params["re"][species],
        params["alpha"][species],
        esub,
        params["attrac_self"][species],
        params["repuls_self"][species],
        int(params.get("erose_form", 0)),
        slopes,
    )
    factor = 2.0 / params["z"][species]
    if not slopes:
        return factor * (rose - embedding), None
    return factor * (rose - embedding), factor * (drose - slope * drho)


def _phi_terms(
    r, species, params, reference, rc, delr, choices, slopes=True, cutoff=None
) -> tuple[Any, Any]:
    """Pure-element pair potential ``phi_{aa}(r)`` and ``d phi / d r``.

    When 2NN is enabled (``has_nn2=True``), evaluates the 11-term Lee & Baskes
    series ``sum_{k=0}^{10} (-Z2 S_2nn / Z1)^k psi(a2^k r)``.
    """
    phi, dphi = _psi_single_terms(
        r, species, params, reference, rc, delr, choices, slopes
    )
    if not params.get("has_nn2", False):
        return phi, dphi
    z1 = params["z"][species]
    z2 = params["z2"][species]
    a2 = params["a2"][species]
    s2nn = params["s2nn"][species]
    ratio = -(z2 * s2nn) / z1
    scale_r = a2
    weight = ratio
    for _ in range(_NN2_TERMS):
        rk = scale_r * r
        pk, dpk = _psi_single_terms(
            rk, species, params, reference, rc, delr, choices, slopes
        )
        phi = phi + weight * pk
        if slopes:
            dphi = dphi + (weight * scale_r) * dpk
        scale_r = scale_r * a2
        weight = weight * ratio
    return phi, dphi


def _alloy_shell_terms(
    r,
    centre,
    neighbour,
    z1,
    z2,
    a2,
    s2_self,
    s1_lat,
    s2_lat,
    s3_lat,
    params,
    choices,
    slopes=True,
) -> tuple[Any, Any]:
    """Reference background density of ``centre`` in an AB reference crystal.

    1NN shell consists of ``z1`` atoms of ``neighbour`` at ``r``; when 2NN is
    active, the 2NN shell consists of ``z2 * s2_self`` atoms of ``centre`` at
    ``a2 * r``.
    """
    re_n = params["re"][neighbour]
    ro_n = params["rozero"][neighbour]
    beta_n = params["beta"][neighbour]
    sc_n = r / re_n - 1.0
    base0_n = ro_n * do("exp", -beta_n[..., 0] * sc_n)
    rho0 = z1 * base0_n
    drho0 = -z1 * (beta_n[..., 0] / re_n) * base0_n if slopes else None

    if params.get("has_nn2", False):
        re_c = params["re"][centre]
        ro_c = params["rozero"][centre]
        beta0_c = params["beta"][centre][..., 0]
        sc_c = (a2 * r) / re_c - 1.0
        base0_c = ro_c * do("exp", -beta0_c * sc_c)
        z2s = z2 * s2_self
        rho0 = rho0 + z2s * base0_c
        if slopes:
            drho0 = drho0 - z2s * (beta0_c * a2 / re_c) * base0_c

    w = [base0_n]
    dw = [-(beta_n[..., 0] / re_n) * base0_n] if slopes else []
    for k in range(1, 4):
        bk = ro_n * do("exp", -beta_n[..., k] * sc_n)
        w.append(bk)
        if slopes:
            dw.append(-(beta_n[..., k] / re_n) * bk)

    sums = (s1_lat, s2_lat, s3_lat)
    rho = [s * (w[k + 1] ** 2) for k, s in enumerate(sums)]
    # In AB reference crystal, ialloy==0 averages over 1NN neighbours, so the
    # centre's effective t in the AB reference lattice is the neighbour's t;
    # ialloy==2 uses the centre's own t.
    t_ref = (
        params["t"][neighbour]
        if int(params.get("ialloy", 0)) == 0
        else params["t"][centre]
    )
    value, d0, dl = _background_terms(
        rho0,
        rho[0],
        rho[1],
        rho[2],
        t_ref,
        params["ibar"][centre],
        choices,
        slopes,
    )
    if not slopes:
        return value, None
    slope = d0 * drho0
    for k, s in enumerate(sums):
        slope = slope + dl[k] * 2.0 * s * w[k + 1] * dw[k + 1]
    return value, slope


def _phi_pair_terms(
    r, centre, neighbour, params, reference, rc, delr, choices, slopes=True
) -> tuple[Any, Any]:
    """Pair potential ``phi_{ab}(r)`` for pure and alloy pairs."""
    phi_same, dphi_same = _phi_terms(
        r, centre, params, reference[centre], rc, delr, choices, slopes
    )
    if not params.get("has_alloy_pairs", False):
        return phi_same, dphi_same

    same = centre == neighbour
    z1 = params["pair_z1"][centre, neighbour]
    z2 = params["pair_z2"][centre, neighbour]
    a2 = params["pair_a2"][centre, neighbour]
    s2_c = params["pair_s2_a"][centre, neighbour]
    s2_n = params["pair_s2_b"][centre, neighbour]
    s1_l = params["pair_s1"][centre, neighbour]
    s2_l = params["pair_s2"][centre, neighbour]
    s3_l = params["pair_s3"][centre, neighbour]

    rho_c, drho_c = _alloy_shell_terms(
        r,
        centre,
        neighbour,
        z1,
        z2,
        a2,
        s2_c,
        s1_l,
        s2_l,
        s3_l,
        params,
        choices,
        slopes,
    )
    rho_n, drho_n = _alloy_shell_terms(
        r,
        neighbour,
        centre,
        z1,
        z2,
        a2,
        s2_n,
        s1_l,
        s2_l,
        s3_l,
        params,
        choices,
        slopes,
    )
    emb_c, demb_c = _embedding_terms(
        rho_c,
        reference[centre],
        params["asub"][centre],
        params["esub"][centre],
        slopes,
    )
    emb_n, demb_n = _embedding_terms(
        rho_n,
        reference[neighbour],
        params["asub"][neighbour],
        params["esub"][neighbour],
        slopes,
    )
    rose_ab, drose_ab = _rose_terms(
        r,
        params["pair_re"][centre, neighbour],
        params["pair_alpha"][centre, neighbour],
        params["pair_ec"][centre, neighbour],
        params["pair_attrac"][centre, neighbour],
        params["pair_repuls"][centre, neighbour],
        int(params.get("erose_form", 0)),
        slopes,
    )
    inv_z1 = 1.0 / z1
    phi_ab = inv_z1 * (2.0 * rose_ab - emb_c - emb_n)
    dphi_ab = (
        inv_z1 * (2.0 * drose_ab - demb_c * drho_c - demb_n * drho_n)
        if slopes
        else None
    )

    if params.get("has_nn2", False):
        r2 = a2 * r
        phi_cc, dphi_cc = _phi_terms(
            r2, centre, params, reference[centre], rc, delr, choices, slopes
        )
        phi_nn, dphi_nn = _phi_terms(
            r2,
            neighbour,
            params,
            reference[neighbour],
            rc,
            delr,
            choices,
            slopes,
        )
        pref2 = 0.5 * z2 * inv_z1
        phi_ab = phi_ab - pref2 * (s2_c * phi_cc + s2_n * phi_nn)
        if slopes:
            dphi_ab = dphi_ab - (pref2 * a2) * (s2_c * dphi_cc + s2_n * dphi_nn)

    phi = do("where", same, phi_same, phi_ab)
    if not slopes:
        return phi, None
    dphi = do("where", same, dphi_same, dphi_ab)
    return phi, dphi


def _switch_terms(
    xik, xjk, cmin, cmax, slopes=True, bound=None
) -> tuple[Any, Any, Any]:
    """``s_ijk`` and its derivatives in ``xik`` and ``xjk``."""
    difference = xik - xjk
    square = difference * difference
    denominator = 1.0 - square
    if bound is None:
        safe_cm = do("where", cmax > 2.0, cmax, cmax * 0.0 + 2.0)
        bound = do(
            "where",
            cmax > 2.0,
            safe_cm * safe_cm / (4.0 * (safe_cm - 1.0)),
            cmax * 0.0 + 1.0,
        )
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


def _switch_terms_compact(
    xik, xjk, cmin_tab, cmax_tab, bound, c_idx, s1_idx, s2_idx, slopes=True
) -> tuple[np.ndarray, Any, Any, Any] | None:
    """Sparse eager-NumPy version of :func:`_switch_terms`.

    Compacts to triplets inside the screening ellipse before gathering
    ``cmin``/``cmax`` and computing the polynomial and its derivatives.
    Returns ``None`` on traced backends.
    """
    difference = xik - xjk
    square = difference * difference
    denominator = 1.0 - square
    in_ellipse = (denominator > 1e-8) & (xik <= bound) & (xjk <= bound)
    idx = _active_indices(in_ellipse)
    if idx is None:
        return None
    xik_a = xik[idx]
    xjk_a = xjk[idx]
    diff_a = difference[idx]
    sq_a = square[idx]
    denom_a = denominator[idx]
    if cmin_tab.shape[0] == 1:
        cmin_a = cmin_tab[0, 0, 0]
        cmax_a = cmax_tab[0, 0, 0]
    else:
        ca = c_idx[idx]
        s1a = s1_idx[idx]
        s2a = s2_idx[idx]
        cmin_a = cmin_tab[ca, s1a, s2a]
        cmax_a = cmax_tab[ca, s1a, s2a]
    numerator = 2.0 * (xik_a + xjk_a) - sq_a - 1.0
    width = cmax_a - cmin_a
    x = (numerator / denom_a - cmin_a) / width
    live = (x > 0.0) & (x < 1.0)
    x = do("where", x < 0.0, x * 0.0, do("where", x > 1.0, x * 0.0 + 1.0, x))
    tail = (1.0 - x) ** 3
    inner = 1.0 - tail * (1.0 - x)
    value = inner * inner
    if not slopes:
        return idx, value, None, None
    dsdc = do("where", live, 8.0 * inner * tail / width, x * 0.0)
    cross = 2.0 * diff_a * numerator / (denom_a * denom_a)
    dik = dsdc * ((2.0 - 2.0 * diff_a) / denom_a + cross)
    djk = dsdc * ((2.0 + 2.0 * diff_a) / denom_a - cross)
    return idx, value, dik, djk


def _active_indices(mask: Any) -> np.ndarray | None:
    """Active row indices on eager NumPy; ``None`` under tracing."""
    if type(mask) is np.ndarray:
        return np.flatnonzero(mask)
    return None


def _numpy_triplet_r12(
    vectors: Any, first: Any, second: Any
) -> np.ndarray | None:
    """Compute ``||v[second] - v[first]||^2`` without ``(T, 3)`` temporaries."""
    if type(vectors) is not np.ndarray:
        return None
    vx = np.ascontiguousarray(vectors[:, 0])
    vy = np.ascontiguousarray(vectors[:, 1])
    vz = np.ascontiguousarray(vectors[:, 2])
    dx = vx[second] - vx[first]
    r12 = dx * dx
    dy = vy[second] - vy[first]
    r12 += dy * dy
    dz = vz[second] - vz[first]
    r12 += dz * dz
    return r12


def _screening_terms(
    view, nbrs, species, params, slopes=True
) -> tuple[Any, Any]:
    """``S_ij`` of every edge plus triplet derivative cache."""
    triplets = nbrs.triplets
    count = int(view.r.shape[0])
    if triplets is None or int(triplets.center.shape[0]) == 0:
        return view.r * 0.0 + 1.0, None
    first = triplets.edge_first
    second = triplets.edge_second
    r2_edges = view.r * view.r
    r1 = r2_edges[first]
    r2 = r2_edges[second]
    cmin, cmax = params["cmin"], params["cmax"]
    ebound = params.get("ebound")
    single_elem = int(cmin.shape[0]) == 1

    r12_np = _numpy_triplet_r12(view.vectors, first, second)
    if r12_np is not None and ebound is not None:
        r12: Any = r12_np
        if single_elem:
            centre = s_first = s_second = None
            b1_tab = ebound[0, 0, 0]
            b2_tab = b1_tab
        else:
            centre = species[triplets.center]
            s_first = species[triplets.first]
            s_second = species[triplets.second]
            b1_tab = ebound[centre, s_first, s_second]
            b2_tab = ebound[centre, s_second, s_first]
        comp1 = _switch_terms_compact(
            r2 / r1,
            r12 / r1,
            cmin,
            cmax,
            b1_tab,
            centre,
            s_first,
            s_second,
            slopes,
        )
        assert comp1 is not None
        comp2 = _switch_terms_compact(
            r1 / r2,
            r12 / r2,
            cmin,
            cmax,
            b2_tab,
            centre,
            s_second,
            s_first,
            slopes,
        )
        assert comp2 is not None
        idx1, val1, dik1, djk1 = comp1
        idx2, val2, dik2, djk2 = comp2
        a1_act = _active_indices(val1 < 1.0)
        a2_act = _active_indices(val2 < 1.0)
        assert a1_act is not None and a2_act is not None
        factors = do("concatenate", [val1[a1_act], val2[a2_act]], axis=0)
        edges = do(
            "concatenate",
            [first[idx1[a1_act]], second[idx2[a2_act]]],
            axis=0,
        )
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
        l1 = _active_indices((val1 > 0.0) & (val1 < 1.0))
        l2 = _active_indices((val2 > 0.0) & (val2 < 1.0))
        assert l1 is not None and l2 is not None
        i1 = idx1[l1]
        i2 = idx2[l2]
        e_a = do("concatenate", [first[i1], second[i2]], axis=0)
        e_b = do("concatenate", [second[i1], first[i2]], axis=0)
        d_a = view.vectors[e_a]
        d_b = view.vectors[e_b]
        r_a = r2_edges[e_a]
        r_b = r2_edges[e_b]
        r_ab = do("concatenate", [r12[i1], r12[i2]], axis=0)
        val_l = do("concatenate", [val1[l1], val2[l2]], axis=0)
        a_l = do("concatenate", [dik1[l1], dik2[l2]], axis=0)
        b_l = do("concatenate", [djk1[l1], djk2[l2]], axis=0)
        return screen, (
            "compact",
            (e_a, e_b, d_a, d_b, r_a, r_b, r_ab, val_l, a_l, b_l),
        )

    d_first = view.vectors[first]
    d_second = view.vectors[second]
    gap = d_second - d_first
    r12 = do("sum", gap * gap, axis=-1)
    centre = species[triplets.center]
    s_first = species[triplets.first]
    s_second = species[triplets.second]
    b1_tab = ebound[centre, s_first, s_second] if ebound is not None else None
    b2_tab = ebound[centre, s_second, s_first] if ebound is not None else None
    cmin1 = cmin[centre, s_first, s_second]
    cmax1 = cmax[centre, s_first, s_second]
    cmin2 = cmin[centre, s_second, s_first]
    cmax2 = cmax[centre, s_second, s_first]
    one, a1, b1 = _switch_terms(r2 / r1, r12 / r1, cmin1, cmax1, slopes, b1_tab)
    two, a2, b2 = _switch_terms(r1 / r2, r12 / r2, cmin2, cmax2, slopes, b2_tab)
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
    """``(E, 3)`` gradient on the edge vectors through ``S_ij``."""
    weight = g_screen * screen
    if terms[0] == "compact":
        e_a, e_b, d_a, d_b, r_a, r_b, r_ab, val_l, a_l, b_l = terms[1]
        q = weight[e_a] / val_l
        g_ra = -q * (a_l * r_b + b_l * r_ab) / (r_a * r_a)
        g_rb = q * a_l / r_a
        g_rab = q * b_l / r_a
        across = 2.0 * g_rab[:, None] * (d_b - d_a)
        g_a = 2.0 * g_ra[:, None] * d_a - across
        g_b = 2.0 * g_rb[:, None] * d_b + across
        return segment_sum(g_a, e_a, count) + segment_sum(g_b, e_b, count)
    (first, second, d_first, d_second, gap, r1, r2, r12), slopes = terms
    a1, b1, a2, b2, blocked, safe = slopes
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
    """``(energies (N,), dE / d(edge vector) (E, 3), pair view)``."""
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

    ialloy = int(params.get("ialloy", 0))
    use_avg_t = params.get("has_alloy_pairs", False) and ialloy != 2
    t_nb = params["t"][neighbour]
    if use_avg_t:
        occupied = rho0 > 0.0
        safe_r0 = do("where", occupied, rho0, rho0 * 0.0 + 1.0)
        if ialloy == 0:
            t_num = view.to_atoms(w[0][:, None] * t_nb)
            t_eff = do(
                "where",
                occupied[:, None],
                t_num / safe_r0[:, None],
                params["t"][species],
            )
            t_den_1 = None
        else:
            # ialloy == 1: sum(t_j^2 w0) / sum(t_j w0)
            t_den_1 = view.to_atoms(w[0][:, None] * t_nb)
            t_num_1 = view.to_atoms(w[0][:, None] * (t_nb * t_nb))
            nonzero_d = do("abs", t_den_1) > 1e-30
            safe_d = do("where", nonzero_d, t_den_1, t_den_1 * 0.0 + 1.0)
            t_eff = do(
                "where", nonzero_d, t_num_1 / safe_d, params["t"][species]
            )
    else:
        t_eff = params["t"][species]
        t_den_1 = None
        occupied = None
        safe_r0 = None

    background, d0, dl = _background_terms(
        rho0,
        rho1,
        rho2,
        rho3,
        t_eff,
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
    phi, dphi = _phi_pair_terms(
        r, centre, neighbour, params, reference, rc, delr, choices, derivatives
    )
    energies = embedding + view.to_atoms(0.5 * phi * weight)
    if not derivatives:
        return energies, None, view

    f0 = view.gather_i(slope * d0)
    f1 = view.gather_i(slope * dl[0])
    f2 = view.gather_i(slope * dl[1])
    f3 = view.gather_i(slope * dl[2])

    # Extra chain-rule term through t_eff(w0) when ialloy == 0 or 1.
    if use_avg_t:
        assert occupied is not None and safe_r0 is not None
        gamma = (
            t_eff[:, 1] * rho1 + t_eff[:, 2] * rho2 + t_eff[:, 3] * rho3
        ) / (safe_r0 * safe_r0)
        _, dg = _g_terms(gamma, params["ibar"][species], choices, True)
        pref_t = do("where", occupied, slope * dg / safe_r0, rho0 * 0.0)
        pref_edge = view.gather_i(pref_t)
        r_list = [view.gather_i(rho1), view.gather_i(rho2), view.gather_i(rho3)]
        t_i = view.gather_i(t_eff)
        if ialloy == 0:
            inv_r0_e = view.gather_i(
                do("where", occupied, 1.0 / safe_r0, rho0 * 0.0)
            )
            dt_w0 = (t_nb - t_i) * inv_r0_e[:, None]
        else:
            assert t_den_1 is not None
            d_edge = view.gather_i(t_den_1)
            nz = do("abs", d_edge) > 1e-30
            sd = do("where", nz, d_edge, d_edge * 0.0 + 1.0)
            dt_w0 = do("where", nz, t_nb * (t_nb - t_i) / sd, t_nb * 0.0)
        for k_ord in range(3):
            f0 = f0 + pref_edge * r_list[k_ord] * dt_w0[:, k_ord + 1]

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
    gradient = (
        g_r[:, None] * unit + (g_unit - along[:, None] * unit) / r[:, None]
    )
    if terms is not None:
        gradient = gradient + _screening_gradient(
            g_weight * fc, screen, terms, count
        )
    return energies, gradient, view


class MEAM(Potential[dict[str, Any]]):
    """MEAM (1NN / 2NN) from a LAMMPS library and an optional parameter file."""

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
            None if meam is None else resolve_potential(meam, self.data_subdir)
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
        reach = self.rc * math.sqrt(max(1.0, _ebound(largest)))
        self._prune_ellipse = True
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
        if 0 < mapped < len(chemical_symbols):
            sym = chemical_symbols[mapped]
            if sym in self._name_slot:
                return self._name_slot[sym]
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

    def _lookup_pair(
        self,
        table: Mapping[tuple[int, int], Any],
        s1: int,
        s2: int,
        default: Any,
    ) -> Any:
        if (s1, s2) in table:
            return table[(s1, s2)]
        if (s2, s1) in table:
            return table[(s2, s1)]
        return default

    def _lookup_triple(
        self,
        table: Mapping[tuple[int, int, int], float],
        s1: int,
        s2: int,
        s3: int,
        default: float,
    ) -> float:
        lo, hi = (s1, s2) if s1 <= s2 else (s2, s1)
        if (s1, s2, s3) in table:
            return float(table[(s1, s2, s3)])
        if (s2, s1, s3) in table:
            return float(table[(s2, s1, s3)])
        if (lo, hi, s3) in table:
            return float(table[(lo, hi, s3)])
        return default

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        slots = [self._slot_of(z) for z in key]
        found = [self.library[self.element_names[s]] for s in slots]
        specs = [_lattice_spec(e.lattice) for e in found]
        size = len(key)

        cmin = np.full((size, size, size), _CMIN)
        cmax = np.full((size, size, size), _CMAX)
        for a in range(size):
            for b in range(size):
                for c in range(size):
                    cmin[a, b, c] = self._lookup_triple(
                        self.file.cmin, slots[a], slots[b], slots[c], _CMIN
                    )
                    cmax[a, b, c] = self._lookup_triple(
                        self.file.cmax, slots[a], slots[b], slots[c], _CMAX
                    )

        re_arr = np.array(
            [
                float(self._lookup_pair(self.file.re, s, s, _nearest(e)))
                for s, e in zip(slots, found)
            ]
        )
        ec_arr = np.array(
            [
                float(self._lookup_pair(self.file.ec, s, s, e.esub))
                for s, e in zip(slots, found)
            ]
        )
        alpha_arr = np.array(
            [
                float(self._lookup_pair(self.file.alpha_pair, s, s, e.alpha))
                for s, e in zip(slots, found)
            ]
        )
        rozero_arr = np.array(
            [
                float(self.file.rho0.get(s, e.rozero))
                for s, e in zip(slots, found)
            ]
        )
        attrac_self = np.array(
            [
                float(self._lookup_pair(self.file.attrac, s, s, 0.0))
                for s in slots
            ]
        )
        repuls_self = np.array(
            [
                float(self._lookup_pair(self.file.repuls, s, s, 0.0))
                for s in slots
            ]
        )
        nn2_self = np.array(
            [int(self._lookup_pair(self.file.nn2, s, s, 0)) for s in slots]
        )
        s2nn_arr = np.array(
            [
                _screen_2nn(
                    specs[i].cref,
                    specs[i].nscr,
                    float(cmin[i, i, i]),
                    float(cmax[i, i, i]),
                )
                if nn2_self[i]
                else 0.0
                for i in range(size)
            ]
        )

        # Pair reference tables for alloy pairs (a != b).
        pair_re = np.zeros((size, size))
        pair_alpha = np.zeros((size, size))
        pair_ec = np.zeros((size, size))
        pair_attrac = np.zeros((size, size))
        pair_repuls = np.zeros((size, size))
        pair_z1 = np.ones((size, size))
        pair_z2 = np.zeros((size, size))
        pair_a2 = np.ones((size, size))
        pair_s2_a = np.zeros((size, size))
        pair_s2_b = np.zeros((size, size))
        pair_s1 = np.zeros((size, size))
        pair_s2 = np.zeros((size, size))
        pair_s3 = np.zeros((size, size))
        any_pair_nn2 = bool(np.any(nn2_self > 0))

        for a in range(size):
            for b in range(size):
                sa, sb = slots[a], slots[b]
                if a == b:
                    sp = specs[a]
                    pair_re[a, b] = re_arr[a]
                    pair_alpha[a, b] = alpha_arr[a]
                    pair_ec[a, b] = ec_arr[a]
                    pair_attrac[a, b] = attrac_self[a]
                    pair_repuls[a, b] = repuls_self[a]
                    pair_z1[a, b] = float(found[a].z)
                    pair_z2[a, b] = sp.z2
                    pair_a2[a, b] = sp.a2
                    pair_s2_a[a, b] = s2nn_arr[a]
                    pair_s2_b[a, b] = s2nn_arr[a]
                    pair_s1[a, b], pair_s2[a, b], pair_s3[a, b] = (
                        sp.s1,
                        sp.s2,
                        sp.s3,
                    )
                    continue
                lat_ab = str(
                    self._lookup_pair(
                        self.file.lattce, sa, sb, found[a].lattice
                    )
                )
                sp = _lattice_spec(lat_ab)
                pair_re[a, b] = float(
                    self._lookup_pair(
                        self.file.re, sa, sb, 0.5 * (re_arr[a] + re_arr[b])
                    )
                )
                pair_alpha[a, b] = float(
                    self._lookup_pair(
                        self.file.alpha_pair,
                        sa,
                        sb,
                        0.5 * (alpha_arr[a] + alpha_arr[b]),
                    )
                )
                pair_ec[a, b] = float(
                    self._lookup_pair(
                        self.file.ec, sa, sb, 0.5 * (ec_arr[a] + ec_arr[b])
                    )
                )
                pair_attrac[a, b] = float(
                    self._lookup_pair(self.file.attrac, sa, sb, 0.0)
                )
                pair_repuls[a, b] = float(
                    self._lookup_pair(self.file.repuls, sa, sb, 0.0)
                )
                pair_z1[a, b] = sp.z1
                pair_z2[a, b] = sp.z2
                pair_a2[a, b] = sp.a2
                pair_s1[a, b], pair_s2[a, b], pair_s3[a, b] = (
                    sp.s1,
                    sp.s2,
                    sp.s3,
                )
                nn2_ab = int(self._lookup_pair(self.file.nn2, sa, sb, 0))
                if nn2_ab:
                    any_pair_nn2 = True
                    # In B1/B2/dia, 2NN of a is a screened by b, and 2NN of b
                    # is b screened by a.
                    pair_s2_a[a, b] = _screen_2nn(
                        sp.cref,
                        sp.nscr,
                        float(cmin[a, a, b]),
                        float(cmax[a, a, b]),
                    )
                    pair_s2_b[a, b] = _screen_2nn(
                        sp.cref,
                        sp.nscr,
                        float(cmin[b, b, a]),
                        float(cmax[b, b, a]),
                    )

        sums = np.array([[sp.s1, sp.s2, sp.s3] for sp in specs])
        data = {
            "re": re_arr,
            "rozero": rozero_arr,
            "beta": np.array([e.beta for e in found], dtype=float),
            "t": np.array([self._ts(e) for e in found]),
            "z": np.array([float(e.z) for e in found]),
            "z2": np.array([sp.z2 for sp in specs]),
            "a2": np.array([sp.a2 for sp in specs]),
            "s2nn": s2nn_arr,
            "alpha": alpha_arr,
            "esub": ec_arr,
            "asub": np.array([e.asub for e in found]),
            "attrac_self": attrac_self,
            "repuls_self": repuls_self,
            "s1": sums[:, 0],
            "s2": sums[:, 1],
            "s3": sums[:, 2],
            "cmin": cmin,
            "cmax": cmax,
            "ebound": np.where(
                cmax > 2.0,
                cmax * cmax / np.where(cmax > 2.0, 4.0 * (cmax - 1.0), 1.0),
                1.0,
            ),
            "pair_re": pair_re,
            "pair_alpha": pair_alpha,
            "pair_ec": pair_ec,
            "pair_attrac": pair_attrac,
            "pair_repuls": pair_repuls,
            "pair_z1": pair_z1,
            "pair_z2": pair_z2,
            "pair_a2": pair_a2,
            "pair_s2_a": pair_s2_a,
            "pair_s2_b": pair_s2_b,
            "pair_s1": pair_s1,
            "pair_s2": pair_s2,
            "pair_s3": pair_s3,
        }
        params: dict[str, Any] = {
            name: self._to_backend(value) for name, value in data.items()
        }
        params["ibar"] = self._to_backend(
            np.array([int(e.ibar) for e in found], dtype=np.int64)
        )
        params["index"] = self._to_backend(np.arange(size, dtype=np.int64))
        params["zero_angular_ref"] = bool(np.all(sums == 0.0))
        params["has_nn2"] = any_pair_nn2
        params["has_alloy_pairs"] = size > 1
        params["erose_form"] = int(self.file.erose_form)
        params["ialloy"] = int(self.file.ialloy)
        params["mix_ref_t"] = int(self.file.mix_ref_t)
        self._param_cache[key] = params
        return params

    # -- neighbour tables ---------------------------------------------------
    def _verlet_pairs(self, atoms: Atoms) -> Neighbors:
        if self._neighbors.memoizing:
            return super()._table(atoms)
        return self._neighbors.get(
            atoms,
            self._cutoff_for(atoms),
            lambda radius: Neighbors(pairs=self._build_table(atoms, radius)),
            self._table_options(),
        )

    def _table(self, atoms: Atoms) -> Neighbors:
        if self._neighbors.memoizing:
            return super()._table(atoms)
        nbrs = self._verlet_pairs(atoms)
        if self._triplets_for is not nbrs or self._extended is None:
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
        return self._with_triplets(system, nbrs, 0.0)

    def _with_triplets(
        self, system: System, nbrs: Neighbors, margin: float
    ) -> Neighbors:
        pairs = nbrs.pairs.to_backend("numpy")
        view = pair_view(system, pairs)
        triplets = build_triplets(
            pairs, np.asarray(view.r), self.cutoff + self.skin
        )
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
                    virial = do("einsum", "ei,ej->ij", view.vectors, gradient)[
                        None
                    ]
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
