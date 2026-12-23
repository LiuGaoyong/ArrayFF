"""MEAM reference crystal geometry, Rose EOS, and reference pair potentials."""

from __future__ import annotations

import dataclasses as dc
import math
from typing import Any

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.io.meam_library import MEAMElement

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


# -- backend-agnostic kernels (``do`` only) ----------------------------------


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
    background, reference, asub, esub, slopes=True, emb_lin_neg=0
) -> tuple[Any, Any]:
    """Embedding energy and its derivative in ``background``."""
    ratio = background / reference
    positive = ratio > 0.0
    log = do("log", do("where", positive, ratio, ratio * 0.0 + 1.0))
    scale = asub * esub
    if emb_lin_neg:
        neg_val = -scale * ratio
        value = do("where", positive, scale * ratio * log, neg_val)
        if not slopes:
            return value, None
        neg_slope = -scale / reference
        slope = do(
            "where", positive, scale * (log + 1.0) / reference, neg_slope
        )
        return value, slope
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
    a2 = astar * astar
    a3 = a2 * astar
    if erose_form == 2:
        d = do("where", astar < 0.0, repuls, attrac)
        poly = 1.0 + astar + d * a3
        val = -esub * poly * decay
        if not slopes:
            return val, None
        dpoly_da = 1.0 + 3.0 * d * a2
        dval = -esub * (dpoly_da - poly) * decay * (alpha / re)
        return val, dval
    if erose_form == 1:
        inv_r = 1.0 / r
        da_dr = alpha / re
        coeff = -attrac + repuls * inv_r
        poly = 1.0 + astar + coeff * a3
        val = -esub * poly * decay
        if not slopes:
            return val, None
        dcoeff_dr = -repuls * inv_r * inv_r
        dpoly_dr = da_dr + dcoeff_dr * a3 + coeff * (3.0 * a2 * da_dr)
        dval = -esub * (dpoly_dr - poly * da_dr) * decay
        return val, dval
    # erose_form == 0 (default)
    d = do("where", astar < 0.0, repuls, attrac)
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
    r, species, params, choices, slopes=True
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


def _reference_density(params, choices):
    """``(S,)`` equilibrium reference background density ``rho0_ref``.

    Matches LAMMPS ``meam_setup_done.cpp``: ``rho0_re`` includes the 2NN shell
    when active; for ``ibar <= 0`` ``rho_ref0 = rho0_re``, while for
    ``ibar > 0`` it is multiplied by ``G(Gamma_ref)`` where ``Gamma_ref`` uses
    the 1NN coordination ``Z1^2`` denominator.
    """
    rozero = params["rozero"]
    z1 = params["z"]
    rho0_re = z1 * rozero
    if int(params.get("bkgd_dyn", 0)):
        return rho0_re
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
    r, species, params, reference, choices, slopes=True
) -> tuple[Any, Any]:
    """``(2 / Z1) * (E_u(r) - F(rho_ref(r)))`` and its derivative in ``r``."""
    rho, drho = _shell_terms(r, species, params, choices, slopes)
    esub = params["esub"][species]
    embedding, slope = _embedding_terms(
        rho,
        reference,
        params["asub"][species],
        esub,
        slopes,
        int(params.get("emb_lin_neg", 0)),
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
    r, species, params, reference, choices, slopes=True
) -> tuple[Any, Any]:
    """Pure-element pair potential ``phi_{aa}(r)`` and ``d phi / d r``.

    When 2NN is enabled (``has_nn2=True``), evaluates the 11-term Lee & Baskes
    series ``sum_{k=0}^{10} (-Z2 S_2nn / Z1)^k psi(a2^k r)`` with hoisted
    species tables and reused ``base0(a2^k r)`` exponentials across terms.
    """
    if int(r.shape[0]) == 0:
        return r * 0.0, (r * 0.0 if slopes else None)
    if not params.get("has_nn2", False):
        return _psi_single_terms(
            r, species, params, reference, choices, slopes
        )

    zero_ang = bool(params.get("zero_angular_ref", False))
    single_elem = int(params["re"].shape[0]) == 1
    if single_elem:
        s2nn_s = params["s2nn"][0]
        re_s = params["re"][0]
        ro_s = params["rozero"][0]
        beta_s = params["beta"][0]
        beta0_s = beta_s[0]
        z1_s = params["z"][0]
        z2_s = params["z2"][0]
        a2_s = params["a2"][0]
        esub_s = params["esub"][0]
        asub_s = params["asub"][0]
        alpha_s = params["alpha"][0]
        att_s = params["attrac_self"][0]
        rep_s = params["repuls_self"][0]
        ref_s = reference[0] if getattr(reference, "ndim", 0) > 0 else reference
        erose_form = int(params.get("erose_form", 0))
        if zero_ang:
            z2s = z2_s * s2nn_s
            inv_re = 1.0 / re_s
            b0_inv_re = beta0_s * inv_re
            b0_a2_inv_re = b0_inv_re * a2_s
            factor = 2.0 / z1_s
            ratio = -z2s / z1_s
            b_cur = ro_s * do("exp", -beta0_s * (r * inv_re - 1.0))
            scale_r: Any = 1.0
            weight: Any = 1.0
            phi: Any = r * 0.0
            dphi: Any = r * 0.0 if slopes else None
            for k in range(_NN2_TERMS + 1):
                rk = r if k == 0 else scale_r * r
                b_next = ro_s * do(
                    "exp", -beta0_s * ((a2_s * rk) * inv_re - 1.0)
                )
                rho0 = z1_s * b_cur + z2s * b_next
                emb, demb = _embedding_terms(
                    rho0,
                    ref_s,
                    asub_s,
                    esub_s,
                    slopes,
                    int(params.get("emb_lin_neg", 0)),
                )
                rose, drose = _rose_terms(
                    rk, re_s, alpha_s, esub_s, att_s, rep_s, erose_form, slopes
                )
                pk = factor * (rose - emb)
                phi = phi + (pk if k == 0 else weight * pk)
                if slopes:
                    drho0 = (
                        -z1_s * b0_inv_re * b_cur
                        - z2s * b0_a2_inv_re * b_next
                    )
                    dpk = factor * (drose - demb * drho0)
                    dphi = dphi + (dpk if k == 0 else (weight * scale_r) * dpk)
                b_cur = b_next
                scale_r = scale_r * a2_s
                weight = weight * ratio
            return phi, dphi

    phi, dphi = _psi_single_terms(
        r, species, params, reference, choices, slopes
    )
    s2nn = params["s2nn"][species]
    nz = active_indices(s2nn != 0.0, keep_empty=True)
    if nz is not None:
        if int(nz.shape[0]) == 0:
            return phi, dphi
        if int(nz.shape[0]) < int(r.shape[0]):
            r_nz = r[nz]
            sp_nz = species[nz]
            ref_nz = reference[nz]
            z1 = params["z"][sp_nz]
            z2 = params["z2"][sp_nz]
            a2 = params["a2"][sp_nz]
            ratio = -(z2 * s2nn[nz]) / z1
            scale_r = a2
            weight = ratio
            phi_add = r_nz * 0.0
            dphi_add = r_nz * 0.0 if slopes else None
            for _ in range(_NN2_TERMS):
                pk, dpk = _psi_single_terms(
                    scale_r * r_nz,
                    sp_nz,
                    params,
                    ref_nz,
                    choices,
                    slopes,
                )
                phi_add = phi_add + weight * pk
                if slopes:
                    dphi_add = dphi_add + (weight * scale_r) * dpk
                scale_r = scale_r * a2
                weight = weight * ratio
            n_e = int(r.shape[0])
            phi = phi + segment_sum(phi_add, nz, n_e)
            if slopes:
                dphi = dphi + segment_sum(dphi_add, nz, n_e)
            return phi, dphi
    z1 = params["z"][species]
    z2 = params["z2"][species]
    a2 = params["a2"][species]
    ratio = -(z2 * s2nn) / z1
    scale_r = a2
    weight = ratio
    for _ in range(_NN2_TERMS):
        rk = scale_r * r
        pk, dpk = _psi_single_terms(
            rk, species, params, reference, choices, slopes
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
    # In a 1:1 AB reference crystal (all 1NN neighbours are ``neighbour``),
    # both ialloy==0 and ialloy==1 yield effective t equal to the neighbour's t;
    # ialloy==2 uses the centre's own t.
    t_ref = (
        params["t"][neighbour]
        if int(params.get("ialloy", 0)) in (0, 1)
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


def _l12_phi_ab(
    r, centre, neighbour, params, reference, choices, slopes=True
) -> tuple[Any, Any]:
    """Cross-species pair potential ``phi_{ab}(r)`` for an L1_2 (A3B) crystal.

    In L1_2 (A3B), each majority A atom has 8 A + 4 B 1NN at ``r`` and 6 A 2NN
    at ``sqrt(2) * r`` (screened by 2 A + 2 B -> ``s2_a``); each minority B
    atom has 12 A 1NN at ``r`` and 6 B 2NN at ``sqrt(2) * r`` (screened by
    4 A -> ``s2_b``).  The 4 B neighbours of A lie in a single cubic plane,
    producing a non-zero quadrupole term ``rho2_A = (8/3) * (w2_A - w2_B)^2``
    (weighted by ``t2`` under ``ialloy == 1``).
    """
    maj = params["pair_l12_maj"][centre, neighbour]
    min_s = params["pair_l12_min"][centre, neighbour]
    s2_a = params["pair_s2_a"][centre, neighbour]
    s2_b = params["pair_s2_b"][centre, neighbour]
    a2 = math.sqrt(2.0)

    re_a = params["re"][maj]
    re_b = params["re"][min_s]
    ro_a = params["rozero"][maj]
    ro_b = params["rozero"][min_s]
    beta_a = params["beta"][maj]
    beta_b = params["beta"][min_s]
    sc_a = r / re_a - 1.0
    sc_b = r / re_b - 1.0

    w0_a = ro_a * do("exp", -beta_a[..., 0] * sc_a)
    w0_b = ro_b * do("exp", -beta_b[..., 0] * sc_b)
    dw0_a = -(beta_a[..., 0] / re_a) * w0_a if slopes else None
    dw0_b = -(beta_b[..., 0] / re_b) * w0_b if slopes else None

    rho0_a = 8.0 * w0_a + 4.0 * w0_b
    rho0_b = 12.0 * w0_a
    drho0_a = 8.0 * dw0_a + 4.0 * dw0_b if slopes else None
    drho0_b = 12.0 * dw0_a if slopes else None

    has_nn2 = bool(params.get("has_nn2", False))
    if has_nn2:
        r2 = a2 * r
        w0_a2 = ro_a * do("exp", -beta_a[..., 0] * (r2 / re_a - 1.0))
        w0_b2 = ro_b * do("exp", -beta_b[..., 0] * (r2 / re_b - 1.0))
        rho0_a = rho0_a + 6.0 * s2_a * w0_a2
        rho0_b = rho0_b + 6.0 * s2_b * w0_b2
        if slopes:
            drho0_a = drho0_a - (6.0 * a2 * s2_a * beta_a[..., 0] / re_a) * (
                w0_a2
            )
            drho0_b = drho0_b - (6.0 * a2 * s2_b * beta_b[..., 0] / re_b) * (
                w0_b2
            )

    w2_a = ro_a * do("exp", -beta_a[..., 2] * sc_a)
    w2_b = ro_b * do("exp", -beta_b[..., 2] * sc_b)
    dw2_a = -(beta_a[..., 2] / re_a) * w2_a if slopes else None
    dw2_b = -(beta_b[..., 2] / re_b) * w2_b if slopes else None

    ialloy = int(params.get("ialloy", 0))
    t2_a = params["t"][maj][..., 2]
    t2_b = params["t"][min_s][..., 2]
    dt2_eff = None
    drho2_a: Any = None
    if ialloy == 2:
        diff2 = w2_a - w2_b
        rho2_a = (8.0 / 3.0) * diff2 * diff2
        if slopes:
            assert dw2_a is not None and dw2_b is not None
            drho2_a = (16.0 / 3.0) * diff2 * (dw2_a - dw2_b)
        t2_eff = t2_a
    elif ialloy == 0:
        diff2 = w2_a - w2_b
        rho2_a = (8.0 / 3.0) * diff2 * diff2
        if slopes:
            assert dw2_a is not None and dw2_b is not None
            drho2_a = (16.0 / 3.0) * diff2 * (dw2_a - dw2_b)
        wa1 = 8.0 * w0_a
        wb1 = 4.0 * w0_b
        den1 = wa1 + wb1
        t2_eff = (wa1 * t2_a + wb1 * t2_b) / den1
        if slopes:
            assert dw0_a is not None and dw0_b is not None
            dwa1 = 8.0 * dw0_a
            dwb1 = 4.0 * dw0_b
            dt2_eff = ((dwa1 * wb1 - wa1 * dwb1) * (t2_a - t2_b)) / (
                den1 * den1
            )
    else:
        diff2 = t2_a * w2_a - t2_b * w2_b
        rho2_a = (8.0 / 3.0) * diff2 * diff2
        if slopes:
            assert dw2_a is not None and dw2_b is not None
            drho2_a = (16.0 / 3.0) * diff2 * (t2_a * dw2_a - t2_b * dw2_b)
        wa1 = 8.0 * w0_a
        wb1 = 4.0 * w0_b
        num1 = wa1 * t2_a + wb1 * t2_b
        den1 = wa1 * (t2_a * t2_a) + wb1 * (t2_b * t2_b)
        nz = den1 > 1e-30
        sden1 = do("where", nz, den1, den1 * 0.0 + 1.0)
        t2_eff = do("where", nz, num1 / sden1, num1 * 0.0)
        if slopes:
            assert dw0_a is not None and dw0_b is not None
            dnum1 = 8.0 * dw0_a * t2_a + 4.0 * dw0_b * t2_b
            dden1 = 8.0 * dw0_a * (t2_a * t2_a) + 4.0 * dw0_b * (t2_b * t2_b)
            dt2_eff = do(
                "where", nz, (dnum1 - t2_eff * dden1) / sden1, num1 * 0.0
            )

    zeros = r * 0.0
    ones = zeros + 1.0
    t_a_vec = do("stack", [ones, zeros, t2_eff, zeros], axis=-1)
    rho_a, d0_a, dl_a = _background_terms(
        rho0_a, zeros, rho2_a, zeros, t_a_vec, params["ibar"][maj], choices,
        slopes,
    )
    rho_b, d0_b, _ = _background_terms(
        rho0_b,
        zeros,
        zeros,
        zeros,
        params["t"][min_s],
        params["ibar"][min_s],
        choices,
        slopes,
    )
    if slopes:
        drho_a = d0_a * drho0_a + dl_a[1] * drho2_a
        if dt2_eff is not None:
            gamma_a = (t2_eff * rho2_a) / (rho0_a * rho0_a)
            _, dg_a = _g_terms(gamma_a, params["ibar"][maj], choices, True)
            drho_a = drho_a + (dg_a / rho0_a) * rho2_a * dt2_eff
        drho_b = d0_b * drho0_b
    else:
        drho_a = None
        drho_b = None

    emb_a, demb_a = _embedding_terms(
        rho_a,
        reference[maj],
        params["asub"][maj],
        params["esub"][maj],
        slopes,
        int(params.get("emb_lin_neg", 0)),
    )
    emb_b, demb_b = _embedding_terms(
        rho_b,
        reference[min_s],
        params["asub"][min_s],
        params["esub"][min_s],
        slopes,
        int(params.get("emb_lin_neg", 0)),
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
    phi_aa1, dphi_aa1 = _phi_terms(
        r, maj, params, reference[maj], choices, slopes
    )
    phi_ab = (
        (1.0 / 3.0) * rose_ab
        - 0.25 * emb_a
        - (1.0 / 12.0) * emb_b
        - phi_aa1
    )
    dphi_ab = (
        (1.0 / 3.0) * drose_ab
        - 0.25 * demb_a * drho_a
        - (1.0 / 12.0) * demb_b * drho_b
        - dphi_aa1
        if slopes
        else None
    )
    if has_nn2:
        r2 = a2 * r
        phi_aa2, dphi_aa2 = _phi_terms(
            r2, maj, params, reference[maj], choices, slopes
        )
        phi_bb2, dphi_bb2 = _phi_terms(
            r2, min_s, params, reference[min_s], choices, slopes
        )
        phi_ab = phi_ab - 0.75 * s2_a * phi_aa2 - 0.25 * s2_b * phi_bb2
        if slopes:
            dphi_ab = dphi_ab - a2 * (
                0.75 * s2_a * dphi_aa2 + 0.25 * s2_b * dphi_bb2
            )
    return phi_ab, dphi_ab


def _ab_phi_ab(
    r, centre, neighbour, params, reference, choices, slopes=True
) -> tuple[Any, Any]:
    """Cross-species pair potential ``phi_{ab}(r)`` for 1:1 AB crystals."""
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
        int(params.get("emb_lin_neg", 0)),
    )
    emb_n, demb_n = _embedding_terms(
        rho_n,
        reference[neighbour],
        params["asub"][neighbour],
        params["esub"][neighbour],
        slopes,
        int(params.get("emb_lin_neg", 0)),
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
            r2, centre, params, reference[centre], choices, slopes
        )
        phi_nn, dphi_nn = _phi_terms(
            r2,
            neighbour,
            params,
            reference[neighbour],
            choices,
            slopes,
        )
        pref2 = 0.5 * z2 * inv_z1
        phi_ab = phi_ab - pref2 * (s2_c * phi_cc + s2_n * phi_nn)
        if slopes:
            dphi_ab = dphi_ab - (pref2 * a2) * (
                s2_c * dphi_cc + s2_n * dphi_nn
            )
    return phi_ab, dphi_ab


def _alloy_phi_ab(
    r, centre, neighbour, params, reference, choices, slopes=True
) -> tuple[Any, Any]:
    """Cross-species pair potential ``phi_{ab}(r)`` for 1:1 AB and L1_2."""
    if not params.get("has_l12_pairs", False):
        return _ab_phi_ab(
            r, centre, neighbour, params, reference, choices, slopes
        )
    is_l12 = params["pair_is_l12"][centre, neighbour] != 0
    l12_idx = active_indices(is_l12, keep_empty=True)
    if l12_idx is not None:
        ab_idx = active_indices(~is_l12, keep_empty=True)
        assert ab_idx is not None
        n_l12 = int(l12_idx.shape[0])
        n_ab = int(ab_idx.shape[0])
        if n_l12 == 0:
            return _ab_phi_ab(
                r, centre, neighbour, params, reference, choices, slopes
            )
        if n_ab == 0:
            return _l12_phi_ab(
                r, centre, neighbour, params, reference, choices, slopes
            )
        n_e = int(r.shape[0])
        phi_l, dphi_l = _l12_phi_ab(
            r[l12_idx],
            centre[l12_idx],
            neighbour[l12_idx],
            params,
            reference,
            choices,
            slopes,
        )
        phi_a, dphi_a = _ab_phi_ab(
            r[ab_idx],
            centre[ab_idx],
            neighbour[ab_idx],
            params,
            reference,
            choices,
            slopes,
        )
        phi = segment_sum(phi_l, l12_idx, n_e) + segment_sum(
            phi_a, ab_idx, n_e
        )
        if not slopes:
            return phi, None
        dphi = segment_sum(dphi_l, l12_idx, n_e) + segment_sum(
            dphi_a, ab_idx, n_e
        )
        return phi, dphi

    phi_l, dphi_l = _l12_phi_ab(
        r, centre, neighbour, params, reference, choices, slopes
    )
    phi_a, dphi_a = _ab_phi_ab(
        r, centre, neighbour, params, reference, choices, slopes
    )
    phi = do("where", is_l12, phi_l, phi_a)
    if not slopes:
        return phi, None
    dphi = do("where", is_l12, dphi_l, dphi_a)
    return phi, dphi


def _apply_zbl_blend(
    r, centre, neighbour, phi, dphi, params, slopes=True
) -> tuple[Any, Any]:
    """Blend short-range ``phi`` with LAMMPS ``MEAM::zbl`` on ``a* < -1``."""
    if not params.get("has_zbl", False) or int(r.shape[0]) == 0:
        return phi, dphi
    zbl_on = params["pair_zbl"][centre, neighbour] != 0
    if params.get("has_alloy_pairs", False):
        re_ab = params["pair_re"][centre, neighbour]
        alpha_ab = params["pair_alpha"][centre, neighbour]
    else:
        re_ab = params["re"][centre]
        alpha_ab = params["alpha"][centre]
    astar = alpha_ab * (r / re_ab - 1.0)
    blend = do("logical_and", zbl_on, astar < -1.0)
    x = 0.5 * (astar + 3.0)
    in_mid = do("logical_and", x > 0.0, x < 1.0)
    x_c = do("where", x <= 0.0, 0.0, do("where", x >= 1.0, 1.0, x))
    t = 1.0 - x_c
    t3 = t * t * t
    inner = 1.0 - t3 * t
    f = inner * inner

    za = params["z_elem"][centre]
    zb = params["z_elem"][neighbour]
    a_scr = 0.4685 / (za**0.23 + zb**0.23)
    r_safe = do("where", r > 1e-12, r, r * 0.0 + 1.0)
    inv_r = 1.0 / r_safe
    y = r_safe / a_scr
    e1 = do("exp", -3.1998 * y)
    e2 = do("exp", -0.94229 * y)
    e3 = do("exp", -0.4029 * y)
    e4 = do("exp", -0.20162 * y)
    scr = 0.18175 * e1 + 0.50986 * e2 + 0.28022 * e3 + 0.028171 * e4
    pref = 14.3997 * za * zb
    phi_zbl = pref * inv_r * scr
    phi_out = do("where", blend, f * phi + (1.0 - f) * phi_zbl, phi)
    if not slopes:
        return phi_out, None
    dscr_dr = -(
        0.18175 * 3.1998 * e1
        + 0.50986 * 0.94229 * e2
        + 0.28022 * 0.4029 * e3
        + 0.028171 * 0.20162 * e4
    ) / a_scr
    dphi_zbl = pref * inv_r * (dscr_dr - scr * inv_r)
    df_dx = do("where", in_mid, 8.0 * inner * t3, 0.0)
    df_dr = df_dx * (0.5 * alpha_ab / re_ab)
    dphi_out = do(
        "where",
        blend,
        f * dphi + (1.0 - f) * dphi_zbl + df_dr * (phi - phi_zbl),
        dphi,
    )
    return phi_out, dphi_out


def _phi_pair_terms(
    r, centre, neighbour, params, reference, choices, slopes=True
) -> tuple[Any, Any]:
    """Pair potential ``phi_{ab}(r)`` for pure and alloy pairs."""
    if int(r.shape[0]) == 0:
        return r * 0.0, (r * 0.0 if slopes else None)
    if not params.get("has_alloy_pairs", False):
        phi, dphi = _phi_terms(
            r, centre, params, reference[centre], choices, slopes
        )
        return _apply_zbl_blend(
            r, centre, neighbour, phi, dphi, params, slopes
        )

    same = centre == neighbour
    same_idx = active_indices(same, keep_empty=True)
    if same_idx is not None:
        diff_idx = active_indices(~same, keep_empty=True)
        assert diff_idx is not None
        n_same = int(same_idx.shape[0])
        n_diff = int(diff_idx.shape[0])
        if n_diff == 0:
            phi, dphi = _phi_terms(
                r, centre, params, reference[centre], choices, slopes
            )
            return _apply_zbl_blend(
                r, centre, neighbour, phi, dphi, params, slopes
            )
        if n_same == 0:
            phi, dphi = _alloy_phi_ab(
                r,
                centre,
                neighbour,
                params,
                reference,
                choices,
                slopes,
            )
            return _apply_zbl_blend(
                r, centre, neighbour, phi, dphi, params, slopes
            )
        n_e = int(r.shape[0])
        c_s = centre[same_idx]
        phi_s, dphi_s = _phi_terms(
            r[same_idx], c_s, params, reference[c_s], choices, slopes
        )
        phi_d, dphi_d = _alloy_phi_ab(
            r[diff_idx],
            centre[diff_idx],
            neighbour[diff_idx],
            params,
            reference,
            choices,
            slopes,
        )
        phi = segment_sum(phi_s, same_idx, n_e) + segment_sum(
            phi_d, diff_idx, n_e
        )
        if not slopes:
            return _apply_zbl_blend(
                r, centre, neighbour, phi, None, params, False
            )
        dphi = segment_sum(dphi_s, same_idx, n_e) + segment_sum(
            dphi_d, diff_idx, n_e
        )
        return _apply_zbl_blend(
            r, centre, neighbour, phi, dphi, params, True
        )

    phi_same, dphi_same = _phi_terms(
        r, centre, params, reference[centre], choices, slopes
    )
    phi_ab, dphi_ab = _alloy_phi_ab(
        r, centre, neighbour, params, reference, choices, slopes
    )
    phi = do("where", same, phi_same, phi_ab)
    if not slopes:
        return _apply_zbl_blend(
            r, centre, neighbour, phi, None, params, False
        )
    dphi = do("where", same, dphi_same, dphi_ab)
    return _apply_zbl_blend(r, centre, neighbour, phi, dphi, params, True)
