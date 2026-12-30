"""Grimme DFT-D3 two-body dispersion correction across array backends.

Implements DFT-D3 with Becke-Johnson (``"bj"`` / ``"bjm"``) and zero
(``"zero"`` / ``"zerom"``) damping using the bundled 95-element Grimme
reference table (``arrayff/data/dispersion/param_dftd3.npz``).

All array kernels (:func:`_dftd3_terms`, :meth:`DFTD3.per_atom_energy`,
:meth:`DFTD3.analytic`) dispatch exclusively through
:func:`arrayff.core.dispatch.do`, so the same code runs and differentiates
on NumPy, autograd, PyTorch and JAX (including ``jit=True``) and composes
with any short-ranged or ML potential via :class:`CompositePotential`
(e.g. ``build_potential("reaxff+d3")`` or ``build_potential("nequip+d3")``).
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from ase import units

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.switching import quintic_switch
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import half_edge_table, pair_view

__all__ = ["D3_FUNCTIONALS", "DFTD3"]

_BOHR_TO_ANGSTROM: float = float(units.Bohr)
_INV_BOHR: float = 1.0 / _BOHR_TO_ANGSTROM
_HARTREE_TO_EV: float = float(units.Hartree)
_D3_K1: float = 16.0
_D3_K3: float = -4.0

#: Published DFT-D3 damping presets ``(damping, functional) -> params``.
#: Keys are ``s6``, ``s8``, ``a1``, ``a2`` for BJ/BJM damping and
#: ``s6``, ``s8``, ``rs6``, ``rs8``, ``alp`` for zero/zerom damping.
#: Note: for ``"zerom"`` (modified zero damping, Smith et al. 2016), ``rs8``
#: stores the ``beta`` shift parameter while ``s_{r,8} = 1.0``.
D3_FUNCTIONALS: dict[tuple[str, str], dict[str, float]] = {
    ("bj", "pbe"): {
        "s6": 1.0,
        "s8": 0.7875,
        "a1": 0.4289,
        "a2": 4.4407,
    },
    ("bj", "rpbe"): {
        "s6": 1.0,
        "s8": 0.8318,
        "a1": 0.1820,
        "a2": 4.0094,
    },
    ("bj", "b3lyp"): {
        "s6": 1.0,
        "s8": 1.9889,
        "a1": 0.3981,
        "a2": 4.4211,
    },
    ("bj", "pbe0"): {
        "s6": 1.0,
        "s8": 1.2177,
        "a1": 0.4145,
        "a2": 4.8593,
    },
    ("bjm", "pbe"): {
        "s6": 1.0,
        "s8": 0.358940,
        "a1": 0.012092,
        "a2": 5.938951,
    },
    ("zero", "pbe"): {
        "s6": 1.0,
        "s8": 0.722,
        "rs6": 1.217,
        "rs8": 1.0,
        "alp": 14.0,
    },
    ("zero", "rpbe"): {
        "s6": 1.0,
        "s8": 0.514,
        "rs6": 0.872,
        "rs8": 1.0,
        "alp": 14.0,
    },
    ("zero", "b3lyp"): {
        "s6": 1.0,
        "s8": 1.703,
        "rs6": 1.261,
        "rs8": 1.0,
        "alp": 14.0,
    },
    ("zerom", "pbe"): {
        "s6": 1.0,
        "s8": 0.0,
        "rs6": 2.340218,
        "rs8": 0.129434,
        "alp": 14.0,
    },
}


@lru_cache(maxsize=4)
def _load_d3_table(path_str: str) -> dict[str, np.ndarray]:
    with np.load(path_str) as data:
        return {
            "c6ab": np.array(data["c6ab"], dtype=np.float64),
            "r0ab": np.array(data["r0ab"], dtype=np.float64),
            "rcov": np.array(data["rcov"], dtype=np.float64),
            "r2r4": np.array(data["r2r4"], dtype=np.float64),
        }


def _species_damping_tables(
    params: dict[str, Any], damping: str
) -> dict[str, Any]:
    """Precompute ``(S, S)`` species-pair damping constants (differentiable)."""
    rcov = params["rcov"]
    r2r4 = params["r2r4"]
    three_q = 3.0 * (r2r4[:, None] * r2r4[None, :])
    s8 = params["s8"]
    out: dict[str, Any] = {
        "rcov_ss": rcov[:, None] + rcov[None, :],
        "s6": params["s6"],
        "s8_three_q": s8 * three_q,
    }
    if damping in ("bj", "bjm"):
        r_bj = params["a1"] * do("sqrt", three_q) + params["a2"]
        rb2 = r_bj * r_bj
        rb6 = rb2 * rb2 * rb2
        out["rb6"] = rb6
        out["rb8"] = rb6 * rb2
    elif damping == "zero":
        r0 = params["r0ab"]
        out["rs6_r0"] = params["rs6"] * r0
        out["rs8_r0"] = params["rs8"] * r0
        out["alp6"] = params["alp"]
        out["alp8"] = params["alp"] + 2.0
    else:
        r0 = params["r0ab"]
        out["inv_r0"] = 1.0 / r0
        out["inv_rs6_r0"] = 1.0 / (params["rs6"] * r0)
        out["r0_beta"] = params["rs8"] * r0
        out["alp6"] = params["alp"]
        out["alp8"] = params["alp"] + 2.0
    return out


def _radial_damping(
    r_bohr: Any,
    si: Any,
    sj: Any,
    tables: dict[str, Any],
    *,
    damping: str,
    single_species: bool,
    need_grad: bool,
) -> tuple[Any, Any]:
    """Compute ``(radial, dradial_drb)`` using precomputed ``(S, S)`` tables."""
    s6 = tables["s6"]
    s8_tq = (
        tables["s8_three_q"][0, 0]
        if single_species
        else tables["s8_three_q"][si, sj]
    )
    r2 = r_bohr * r_bohr
    r6 = r2 * r2 * r2
    r8 = r6 * r2

    if damping in ("bj", "bjm"):
        rb6 = tables["rb6"][0, 0] if single_species else tables["rb6"][si, sj]
        rb8 = tables["rb8"][0, 0] if single_species else tables["rb8"][si, sj]
        f6 = 1.0 / (r6 + rb6)
        f8 = 1.0 / (r8 + rb8)
        radial = s6 * f6 + s8_tq * f8
        if not need_grad:
            return radial, None
        df6 = -6.0 * (r2 * r2 * r_bohr) * (f6 * f6)
        df8 = -8.0 * (r6 * r_bohr) * (f8 * f8)
        return radial, s6 * df6 + s8_tq * df8

    if damping == "zero":
        inv_rb = 1.0 / r_bohr
        rs6_r0 = (
            tables["rs6_r0"][0, 0]
            if single_species
            else tables["rs6_r0"][si, sj]
        )
        rs8_r0 = (
            tables["rs8_r0"][0, 0]
            if single_species
            else tables["rs8_r0"][si, sj]
        )
        alp6 = tables["alp6"]
        alp8 = tables["alp8"]
        t6 = rs6_r0 * inv_rb
        t8 = rs8_r0 * inv_rb
        d6 = 1.0 / (1.0 + 6.0 * (t6**alp6))
        d8 = 1.0 / (1.0 + 6.0 * (t8**alp8))
        f6 = d6 / r6
        f8 = d8 / r8
        radial = s6 * f6 + s8_tq * f8
        if not need_grad:
            return radial, None
        df6 = (f6 * inv_rb) * (alp6 * (1.0 - d6) - 6.0)
        df8 = (f8 * inv_rb) * (alp8 * (1.0 - d8) - 8.0)
        return radial, s6 * df6 + s8_tq * df8

    # "zerom" (modified zero damping)
    inv_r0 = (
        tables["inv_r0"][0, 0] if single_species else tables["inv_r0"][si, sj]
    )
    inv_rs6_r0 = (
        tables["inv_rs6_r0"][0, 0]
        if single_species
        else tables["inv_rs6_r0"][si, sj]
    )
    r0_beta = (
        tables["r0_beta"][0, 0]
        if single_species
        else tables["r0_beta"][si, sj]
    )
    alp6 = tables["alp6"]
    alp8 = tables["alp8"]
    t6_raw = r_bohr * inv_rs6_r0 + r0_beta
    t8_raw = r_bohr * inv_r0 + r0_beta
    t6_pos = t6_raw > 0.0
    t8_pos = t8_raw > 0.0
    t6 = do("where", t6_pos, t6_raw, 0.0)
    t8 = do("where", t8_pos, t8_raw, 0.0)
    t6_p = t6**alp6
    t8_p = t8**alp8
    d6 = t6_p / (t6_p + 6.0)
    d8 = t8_p / (t8_p + 6.0)
    f6 = d6 / r6
    f8 = d8 / r8
    radial = s6 * f6 + s8_tq * f8
    if not need_grad:
        return radial, None
    inv_rb = 1.0 / r_bohr
    t6_safe = do("where", t6_pos, t6, 1.0)
    t8_safe = do("where", t8_pos, t8, 1.0)
    dd6 = do(
        "where",
        t6_pos,
        d6 * (1.0 - d6) * (alp6 / t6_safe) * inv_rs6_r0,
        0.0,
    )
    dd8 = do(
        "where",
        t8_pos,
        d8 * (1.0 - d8) * (alp8 / t8_safe) * inv_r0,
        0.0,
    )
    df6 = dd6 / r6 - 6.0 * f6 * inv_rb
    df8 = dd8 / r8 - 8.0 * f8 * inv_rb
    return radial, s6 * df6 + s8_tq * df8


def _atom_c6_weights(
    cn: Any,
    species: Any,
    params: dict[str, Any],
    *,
    need_grad: bool,
) -> tuple[Any, Any, Any, Any]:
    """Per-atom softmax weights ``p (N, M)`` and contracted ``A (N, S, M)``."""
    cn_ref = params["cn_ref"][species]  # (N, M)
    cn_valid = params["cn_valid"][species]  # (N, M)
    diff = cn[:, None] - cn_ref
    logits = _D3_K3 * (diff * diff)
    logits_m = do("where", cn_valid, logits, -1.0e30)
    l_max = do("max", logits_m, axis=-1, keepdims=True)
    exp_l = do("where", cn_valid, do("exp", logits_m - l_max), 0.0)
    z = do("sum", exp_l, axis=-1, keepdims=True)
    p = exp_l / do("where", z > 0.0, z, 1.0)  # (N, M)

    c6_mat = params["c6_mat"]  # (S, S, M, M)
    n_species = int(c6_mat.shape[0])
    if n_species == 1:
        a_mat = do("matmul", p, c6_mat[0, 0])  # (N, M)
    else:
        a_mat = do("einsum", "na,nsab->nsb", p, c6_mat[species])  # (N, S, M)

    if not need_grad:
        return p, a_mat, None, None

    # dp_a/dCN = p_a * (l'_a - sum_k p_k l'_k), l'_a = 2 * k3 * (CN - cn_ref_a)
    lp = (2.0 * _D3_K3) * diff
    lp_mean = do("sum", p * lp, axis=-1, keepdims=True)
    dp = p * (lp - lp_mean)  # (N, M)
    if n_species == 1:
        da_mat = do("matmul", dp, c6_mat[0, 0])  # (N, M)
    else:
        da_mat = do("einsum", "na,nsab->nsb", dp, c6_mat[species])  # (N, S, M)
    return p, a_mat, dp, da_mat


def _pair_virial(
    vec: Any, coeff: Any, src: Any, system: System, *, half: bool
) -> Any:
    """``(B, 3, 3)`` virial for edge vectors and radial coefficients."""
    scale = 1.0 if half else 0.5
    if system.n_graphs == 1:
        total = do("matmul", do("transpose", coeff[:, None] * vec), vec)
        return scale * do("reshape", total, (1, 3, 3))
    outer = coeff[:, None, None] * (vec[:, :, None] * vec[:, None, :])
    return scale * segment_sum(outer, system.batch[src], system.n_graphs)


def _dftd3_terms(
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    *,
    damping: str,
    cutoff: float,
    cuton: float,
    cn_cutoff: float,
    cn_cuton: float,
    smoothing: bool,
    need_grad: bool,
    need_stress: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """Pure array-API DFT-D3 kernel returning ``(pv, e_atom, forces, virial)``.

    Uses exact per-atom ``(N, M)`` C6 factorization (zero ``(E, 25)`` arrays),
    precomputed ``(S, S)`` damping tables, ``active_indices`` compaction for
    both ``cn_cutoff`` and ``cutoff``, and canonical half-edge symmetry on
    eager symmetric edge lists.
    """
    separable = bool(params.get("separable", False))
    half_table = half_edge_table(nbrs.pairs) if separable else None
    is_half = half_table is not None
    pv = pair_view(system, half_table if is_half else nbrs.pairs)
    n_atoms = pv.n_atoms
    species = system.species
    n_species = int(params["rcov"].shape[0])
    single_species = n_species == 1
    tables = _species_damping_tables(params, damping)
    rcov_ss = tables["rcov_ss"]

    r_ang = pv.r
    in_disp = pv.valid((r_ang > 0.0) & (r_ang < cutoff))
    in_cn = pv.valid((r_ang > 0.0) & (r_ang < cn_cutoff))
    cn_subset_of_disp = cn_cutoff <= cutoff

    # -- 1. Dispersion edges (compacted to r < cutoff when eager)
    disp_idx = None if pv.padded else active_indices(in_disp, keep_empty=True)
    if disp_idx is not None:
        r_d = r_ang[disp_idx]
        src_d = pv.centre[disp_idx]
        tgt_d = pv.neighbour[disp_idx]
        si_d = None if single_species else species[src_d]
        sj_d = None if single_species else species[tgt_d]
        r_d_bohr = r_d * _INV_BOHR
        if smoothing and cuton < cutoff:
            s_disp, ds_disp = quintic_switch(r_d, cuton, cutoff)
        else:
            s_disp = do("ones_like", r_d)
            ds_disp = do("zeros_like", r_d)
    else:
        r_d = do("where", in_disp, r_ang, 1.0)
        src_d = pv.centre
        tgt_d = pv.neighbour
        si_d = None if single_species else pv.gather_i(species)
        sj_d = None if single_species else pv.gather_j(species)
        r_d_bohr = r_d * _INV_BOHR
        if smoothing and cuton < cutoff:
            s_disp, ds_disp = quintic_switch(r_d, cuton, cutoff)
        else:
            s_disp = do("ones_like", r_d)
            ds_disp = do("zeros_like", r_d)
        s_disp = do("where", in_disp, s_disp, 0.0)
        ds_disp = do("where", in_disp, ds_disp, 0.0)

    # -- 2. Coordination numbers CN_i (reuse disp_idx subset when cn <= cutoff)
    sub_cn_idx = None
    if disp_idx is not None and cn_subset_of_disp:
        sub_cn_idx = active_indices(r_d < cn_cutoff, keep_empty=True)
        cn_idx = disp_idx[sub_cn_idx] if sub_cn_idx is not None else None
    else:
        cn_idx = None if pv.padded else active_indices(in_cn, keep_empty=True)

    if sub_cn_idx is not None:
        r_cn = r_d[sub_cn_idx]
        src_cn = src_d[sub_cn_idx]
        tgt_cn = tgt_d[sub_cn_idx]
        r_cn_bohr = r_cn * _INV_BOHR
        if single_species:
            rcov_cn = rcov_ss[0, 0]
        else:
            rcov_cn = rcov_ss[species[src_cn], species[tgt_cn]]
        if smoothing and cn_cuton < cn_cutoff:
            s_cn, ds_cn = quintic_switch(r_cn, cn_cuton, cn_cutoff)
        else:
            s_cn = do("ones_like", r_cn)
            ds_cn = do("zeros_like", r_cn)
        u_cn = do("clip", _D3_K1 * (rcov_cn / r_cn_bohr - 1.0), -60.0, 60.0)
        sig_cn = 1.0 / (1.0 + do("exp", -u_cn))
        cn_pair = sig_cn * s_cn
        if is_half:
            cn = segment_sum(cn_pair, src_cn, n_atoms) + segment_sum(
                cn_pair, tgt_cn, n_atoms
            )
        else:
            cn = segment_sum(cn_pair, src_cn, n_atoms)
    elif cn_idx is not None:
        r_cn = r_ang[cn_idx]
        src_cn = pv.centre[cn_idx]
        tgt_cn = pv.neighbour[cn_idx]
        r_cn_bohr = r_cn * _INV_BOHR
        if single_species:
            rcov_cn = rcov_ss[0, 0]
        else:
            rcov_cn = rcov_ss[species[src_cn], species[tgt_cn]]
        if smoothing and cn_cuton < cn_cutoff:
            s_cn, ds_cn = quintic_switch(r_cn, cn_cuton, cn_cutoff)
        else:
            s_cn = do("ones_like", r_cn)
            ds_cn = do("zeros_like", r_cn)
        u_cn = do("clip", _D3_K1 * (rcov_cn / r_cn_bohr - 1.0), -60.0, 60.0)
        sig_cn = 1.0 / (1.0 + do("exp", -u_cn))
        cn_pair = sig_cn * s_cn
        if is_half:
            cn = segment_sum(cn_pair, src_cn, n_atoms) + segment_sum(
                cn_pair, tgt_cn, n_atoms
            )
        else:
            cn = segment_sum(cn_pair, src_cn, n_atoms)
    else:
        r_safe_cn = do("where", in_cn, r_ang, 1.0)
        r_cn_bohr = r_safe_cn * _INV_BOHR
        if single_species:
            rcov_cn = rcov_ss[0, 0]
        else:
            rcov_cn = rcov_ss[pv.gather_i(species), pv.gather_j(species)]
        if smoothing and cn_cuton < cn_cutoff:
            s_cn, ds_cn = quintic_switch(r_safe_cn, cn_cuton, cn_cutoff)
        else:
            s_cn = do("ones_like", r_safe_cn)
            ds_cn = do("zeros_like", r_safe_cn)
        s_cn = do("where", in_cn, s_cn, 0.0)
        ds_cn = do("where", in_cn, ds_cn, 0.0)
        u_cn = do("clip", _D3_K1 * (rcov_cn / r_cn_bohr - 1.0), -60.0, 60.0)
        sig_cn = 1.0 / (1.0 + do("exp", -u_cn))
        cn_pair = sig_cn * s_cn
        cn = pv.to_atoms(cn_pair)
        r_cn = r_safe_cn
        src_cn = pv.centre
        tgt_cn = pv.neighbour

    radial, dradial_drb = _radial_damping(
        r_d_bohr,
        si_d,
        sj_d,
        tables,
        damping=damping,
        single_species=single_species,
        need_grad=need_grad,
    )
    g_c6 = -_HARTREE_TO_EV * s_disp * radial

    # -- 3. C6(CN_i, CN_j) & dE/dCN_i
    if separable:
        p_atom, a_atom, _, da_atom = _atom_c6_weights(
            cn, species, params, need_grad=need_grad
        )
        m_ref = int(p_atom.shape[1])
        if pv.padded:
            p_j = p_atom[tgt_d]  # (N, K, M)
            if single_species:
                c6 = do("sum", a_atom[:, None, :] * p_j, axis=-1)
            else:
                # Gather A[i, sj, :] of shape (N, K, M).
                n_idx = do("arange", n_atoms, like=species)[:, None]
                a_ij = a_atom[n_idx, sj_d]
                c6 = do("sum", a_ij * p_j, axis=-1)
        else:
            p_j = p_atom[tgt_d]  # (Ed, M)
            if single_species:
                c6 = do("sum", a_atom[src_d] * p_j, axis=-1)
            else:
                c6 = do("sum", a_atom[src_d, sj_d] * p_j, axis=-1)

        phi = c6 * g_c6
        if pv.padded:
            e_atom = 0.5 * pv.to_atoms(phi)
        elif is_half:
            e_atom = 0.5 * (
                segment_sum(phi, src_d, n_atoms)
                + segment_sum(phi, tgt_d, n_atoms)
            )
        else:
            e_atom = 0.5 * segment_sum(phi, src_d, n_atoms)

        if not need_grad:
            return pv, e_atom, None, None

        # Atom-level contraction for dE/dCN_i (never materializes (Ed, M) dA).
        if pv.padded:
            if single_species:
                h_atom = do("sum", g_c6[..., None] * p_j, axis=1)  # (N, M)
                de_dcn = do("sum", da_atom * h_atom, axis=-1)
            else:
                n_idx = do("arange", n_atoms, like=species)[:, None]
                da_ij = da_atom[n_idx, sj_d]
                dc6_dcni = do("sum", da_ij * p_j, axis=-1)
                de_dcn = pv.to_atoms(g_c6 * dc6_dcni)
        elif single_species:
            gp_j = g_c6[:, None] * p_j
            if is_half:
                h_atom = segment_sum(gp_j, src_d, n_atoms) + segment_sum(
                    g_c6[:, None] * p_atom[src_d], tgt_d, n_atoms
                )
            else:
                h_atom = segment_sum(gp_j, src_d, n_atoms)
            de_dcn = do("sum", da_atom * h_atom, axis=-1)
        elif n_species <= 16:
            # Scatter g_c6 * p_j into flat (N * S, M) buckets.
            flat_i = src_d * n_species + sj_d
            h_flat = segment_sum(
                g_c6[:, None] * p_j, flat_i, n_atoms * n_species
            )
            if is_half:
                flat_j = tgt_d * n_species + si_d
                h_flat = h_flat + segment_sum(
                    g_c6[:, None] * p_atom[src_d], flat_j, n_atoms * n_species
                )
            h_nsm = do("reshape", h_flat, (n_atoms, n_species, m_ref))
            de_dcn = do("sum", da_atom * h_nsm, axis=(1, 2))
        else:
            dc6_i = do("sum", da_atom[src_d, sj_d] * p_j, axis=-1)
            if is_half:
                dc6_j = do(
                    "sum", da_atom[tgt_d, si_d] * p_atom[src_d], axis=-1
                )
                de_dcn = segment_sum(
                    g_c6 * dc6_i, src_d, n_atoms
                ) + segment_sum(g_c6 * dc6_j, tgt_d, n_atoms)
            else:
                de_dcn = segment_sum(g_c6 * dc6_i, src_d, n_atoms)
    else:
        # Fallback for non-rectangular custom parameter tables.
        si_fb = pv.gather_i(species) if disp_idx is None else species[src_d]
        sj_fb = pv.gather_j(species) if disp_idx is None else species[tgt_d]
        cn_i = pv.gather_i(cn) if disp_idx is None else cn[src_d]
        cn_j = pv.gather_j(cn) if disp_idx is None else cn[tgt_d]
        c6_ref = params["c6_ref"][si_fb, sj_fb]
        cn1_ref = params["cn1_ref"][si_fb, sj_fb]
        cn2_ref = params["cn2_ref"][si_fb, sj_fb]
        c6_valid = c6_ref > 0.0
        diff_i = cn_i[..., None] - cn1_ref
        diff_j = cn_j[..., None] - cn2_ref
        logits = _D3_K3 * (diff_i * diff_i + diff_j * diff_j)
        logits_m = do("where", c6_valid, logits, -1.0e30)
        l_max = do("max", logits_m, axis=-1, keepdims=True)
        exp_l = do("where", c6_valid, do("exp", logits_m - l_max), 0.0)
        z_sum = do("sum", exp_l, axis=-1, keepdims=True)
        w = exp_l / do("where", z_sum > 0.0, z_sum, 1.0)
        c6 = do("sum", w * c6_ref, axis=-1)
        phi = c6 * g_c6
        e_atom = (
            0.5 * pv.to_atoms(phi)
            if disp_idx is None
            else 0.5 * segment_sum(phi, src_d, n_atoms)
        )
        if not need_grad:
            return pv, e_atom, None, None
        dc6_dcni = do(
            "sum",
            w * (c6_ref - c6[..., None]) * (2.0 * _D3_K3 * diff_i),
            axis=-1,
        )
        de_dcn = (
            pv.to_atoms(g_c6 * dc6_dcni)
            if disp_idx is None
            else segment_sum(g_c6 * dc6_dcni, src_d, n_atoms)
        )

    # -- 4. Analytic forces and virial (dispersion + CN chain rule)
    dphi_dr = -_HARTREE_TO_EV * c6 * (
        ds_disp * radial + s_disp * dradial_drb * _INV_BOHR
    )
    if disp_idx is None:
        dphi_dr = do("where", in_disp, dphi_dr, 0.0)
    coeff_disp = dphi_dr / r_d

    dsig_drb = -sig_cn * (1.0 - sig_cn) * (
        _D3_K1 * rcov_cn / (r_cn_bohr * r_cn_bohr)
    )
    dcn_dr = ds_cn * sig_cn + s_cn * dsig_drb * _INV_BOHR
    if cn_idx is None:
        dcn_dr = do("where", in_cn, dcn_dr, 0.0)
    de_dcn_sum = (
        pv.gather_i(de_dcn) + pv.gather_j(de_dcn)
        if cn_idx is None
        else de_dcn[src_cn] + de_dcn[tgt_cn]
    )
    coeff_cn = (de_dcn_sum * dcn_dr) / r_cn

    if pv.padded:
        coeff = do("where", in_disp, coeff_disp + coeff_cn, 0.0)
        forces = pv.forces(coeff)
        virial = pv.virial(coeff, system) if need_stress else None
        return pv, e_atom, forces, virial

    vec_d = pv.vectors if disp_idx is None else pv.vectors[disp_idx]
    if sub_cn_idx is not None:
        # Fuse 1D coeff_cn into coeff_disp to halve (E, 3) force scatters and
        # avoid a duplicate virial contraction.
        coeff_tot = coeff_disp + segment_sum(
            coeff_cn, sub_cn_idx, int(r_d.shape[0])
        )
        g_tot = coeff_tot[:, None] * vec_d
        if is_half:
            forces = segment_sum(g_tot, src_d, n_atoms) - segment_sum(
                g_tot, tgt_d, n_atoms
            )
        else:
            forces = segment_sum(g_tot, src_d, n_atoms)
        virial = (
            _pair_virial(vec_d, coeff_tot, src_d, system, half=is_half)
            if need_stress
            else None
        )
        return pv, e_atom, forces, virial

    if disp_idx is None and cn_idx is None:
        coeff_tot = coeff_disp + coeff_cn
        g_tot = coeff_tot[:, None] * vec_d
        forces = segment_sum(g_tot, src_d, n_atoms)
        virial = (
            _pair_virial(vec_d, coeff_tot, src_d, system, half=is_half)
            if need_stress
            else None
        )
        return pv, e_atom, forces, virial

    vec_c = pv.vectors if cn_idx is None else pv.vectors[cn_idx]
    g_disp = coeff_disp[:, None] * vec_d
    g_cn = coeff_cn[:, None] * vec_c
    if is_half:
        forces = (
            segment_sum(g_disp, src_d, n_atoms)
            - segment_sum(g_disp, tgt_d, n_atoms)
            + segment_sum(g_cn, src_cn, n_atoms)
            - segment_sum(g_cn, tgt_cn, n_atoms)
        )
    else:
        forces = segment_sum(g_disp, src_d, n_atoms) + segment_sum(
            g_cn, src_cn, n_atoms
        )
    virial = None
    if need_stress:
        virial = _pair_virial(
            vec_d, coeff_disp, src_d, system, half=is_half
        ) + _pair_virial(vec_c, coeff_cn, src_cn, system, half=is_half)
    return pv, e_atom, forces, virial


class DFTD3(Potential[dict[str, Any]]):
    """Grimme DFT-D3 two-body dispersion potential.

    Parameters
    ----------
    damping:
        Damping scheme: ``"bj"`` (default), ``"bjm"``, ``"zero"``, or
        ``"zerom"``.
    functional:
        Optional preset key in :data:`D3_FUNCTIONALS` (default ``"pbe"``).
        Explicit ``s6``, ``s8``, ``a1``, ``a2``, ``rs6``, ``rs8``, ``alp``
        arguments override the preset values.
    cutoff:
        Dispersion pair cutoff in Angstrom (default ``12.5``).
    cuton:
        Inner radius (Angstrom) where the C2 quintic smoothing switch begins
        when ``smoothing=True`` (default ``cutoff - 1.0``).
    cn_cutoff:
        Coordination-number cutoff in Angstrom (default ``min(cutoff, 9.0)``).
    smoothing:
        Apply a C2 quintic switch to zero at ``cutoff`` and ``cn_cutoff``
        (default ``True`` for smooth forces and stress).
    params_file:
        Path or bundled filename for ``param_dftd3.npz``.
    """

    name = "dftd3"
    data_subdir: ClassVar[str] = "dispersion"
    default_layout = "edges"
    pads_pairs = True
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
    )

    def __init__(
        self,
        *,
        damping: str = "bj",
        functional: str = "pbe",
        s6: float | None = None,
        s8: float | None = None,
        a1: float | None = None,
        a2: float | None = None,
        rs6: float | None = None,
        rs8: float | None = None,
        alp: float | None = None,
        cutoff: float = 12.5,
        cuton: float | None = None,
        cn_cutoff: float | None = None,
        cn_cuton: float | None = None,
        smoothing: bool = True,
        params_file: str | pathlib.Path = "param_dftd3.npz",
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        layout: str | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        damp = str(damping).lower()
        if damp not in ("bj", "bjm", "zero", "zerom"):
            raise ValueError(
                "damping must be one of 'bj', 'bjm', 'zero', 'zerom'; "
                f"got {damping!r}"
            )
        func_key = (damp, str(functional).lower())
        preset = dict(D3_FUNCTIONALS.get(func_key, {}))
        if not preset and any(
            v is None
            for v in (
                (s6, s8, a1, a2)
                if damp in ("bj", "bjm")
                else (s6, s8, rs6, rs8)
            )
        ):
            available = sorted(
                f for d, f in D3_FUNCTIONALS if d == damp
            )
            raise ValueError(
                f"Unknown DFT-D3 functional {functional!r} for damping "
                f"{damp!r}; available presets: {available} (or pass explicit "
                "damping parameters)."
            )

        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        resolved_cuton = (
            max(0.0, float(cutoff) - 1.0) if cuton is None else float(cuton)
        )
        if resolved_cuton < 0.0 or resolved_cuton > float(cutoff):
            raise ValueError("cuton must satisfy 0 <= cuton <= cutoff")
        resolved_cn_cut = (
            min(float(cutoff), 9.0) if cn_cutoff is None else float(cn_cutoff)
        )
        if resolved_cn_cut <= 0.0 or resolved_cn_cut > float(cutoff):
            raise ValueError(
                "cn_cutoff must satisfy 0 < cn_cutoff <= cutoff"
            )
        resolved_cn_cuton = (
            max(0.0, resolved_cn_cut - 1.0)
            if cn_cuton is None
            else float(cn_cuton)
        )
        if resolved_cn_cuton < 0.0 or resolved_cn_cuton > resolved_cn_cut:
            raise ValueError(
                "cn_cuton must satisfy 0 <= cn_cuton <= cn_cutoff"
            )

        self.damping = damp
        self.functional = str(functional).lower()
        self.s6 = float(preset["s6"] if s6 is None else s6)
        self.s8 = float(preset["s8"] if s8 is None else s8)
        if damp in ("bj", "bjm"):
            self.a1 = float(preset["a1"] if a1 is None else a1)
            self.a2 = float(preset["a2"] if a2 is None else a2)
            self.rs6 = 0.0
            self.rs8 = 0.0
            self.alp = 14.0
        else:
            self.a1 = 0.0
            self.a2 = 0.0
            self.rs6 = float(preset["rs6"] if rs6 is None else rs6)
            self.rs8 = float(preset["rs8"] if rs8 is None else rs8)
            self.alp = float(
                preset.get("alp", 14.0) if alp is None else alp
            )

        self.cuton = resolved_cuton
        self.cn_cutoff = resolved_cn_cut
        self.cn_cuton = resolved_cn_cuton
        self.smoothing = bool(smoothing)
        self._table_path = resolve_potential(params_file, self.data_subdir)
        self._d3_table = _load_d3_table(str(self._table_path))
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        super().__init__(
            float(cutoff),
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout=layout,
            element_map=element_map,
        )

    def _d3_scalar_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "s6": self._to_backend(np.asarray(self.s6, dtype=np.float64)),
            "s8": self._to_backend(np.asarray(self.s8, dtype=np.float64)),
        }
        if self.damping in ("bj", "bjm"):
            out["a1"] = self._to_backend(
                np.asarray(self.a1, dtype=np.float64)
            )
            out["a2"] = self._to_backend(
                np.asarray(self.a2, dtype=np.float64)
            )
        else:
            out["rs6"] = self._to_backend(
                np.asarray(self.rs6, dtype=np.float64)
            )
            out["rs8"] = self._to_backend(
                np.asarray(self.rs8, dtype=np.float64)
            )
            out["alp"] = self._to_backend(
                np.asarray(self.alp, dtype=np.float64)
            )
        return out

    def _element_tables_numpy(self, elements: np.ndarray) -> dict[str, Any]:
        mapped = self._map_elements(elements)
        max_z = self._d3_table["rcov"].shape[0] - 1
        out_of_range = [int(z) for z in mapped if int(z) < 1 or int(z) > max_z]
        if out_of_range:
            raise KeyError(
                f"DFTD3 table supports 1 <= Z <= {max_z}, got Z={out_of_range}"
            )
        idx = np.asarray(mapped, dtype=np.int64)
        c6_sub = self._d3_table["c6ab"][np.ix_(idx, idx)]  # (S, S, 5, 5, 3)
        s = len(idx)
        c6_grid = c6_sub[:, :, :, :, 0]
        cn1_grid = c6_sub[:, :, :, :, 1]
        cn2_grid = c6_sub[:, :, :, :, 2]
        valid_grid = c6_grid > 0.0
        valid_a = valid_grid.any(axis=(1, 3))  # (S, 5)
        rect = valid_a[:, None, :, None] & valid_a[None, :, None, :]

        separable = bool(
            np.array_equal(valid_grid, rect)
            and np.allclose(c6_grid, np.transpose(c6_grid, (1, 0, 3, 2)))
            and np.allclose(cn1_grid, np.transpose(cn2_grid, (1, 0, 3, 2)))
        )
        cn_ref_full = np.zeros((s, 5), dtype=np.float64)
        if separable:
            for si in range(s):
                for a in range(5):
                    mask_sa = valid_grid[si, :, a, :]
                    if np.any(mask_sa):
                        vals = cn1_grid[si, :, a, :][mask_sa]
                        if not np.allclose(vals, vals[0], atol=1e-12):
                            separable = False
                            break
                        cn_ref_full[si, a] = float(vals[0])
                if not separable:
                    break

        base: dict[str, Any] = {
            "rcov": np.array(self._d3_table["rcov"][idx], dtype=np.float64),
            "r2r4": np.array(self._d3_table["r2r4"][idx], dtype=np.float64),
            "r0ab": np.array(
                self._d3_table["r0ab"][np.ix_(idx, idx)], dtype=np.float64
            ),
            "separable": separable,
        }
        if separable:
            counts = valid_a.sum(axis=1)
            m = max(1, int(counts.max())) if counts.size else 1
            cn_ref = np.zeros((s, m), dtype=np.float64)
            cn_valid = np.zeros((s, m), dtype=bool)
            slot_idx = [np.flatnonzero(valid_a[si]) for si in range(s)]
            for si in range(s):
                slots = slot_idx[si]
                k = len(slots)
                cn_ref[si, :k] = cn_ref_full[si, slots]
                cn_valid[si, :k] = True
            c6_mat = np.zeros((s, s, m, m), dtype=np.float64)
            for si in range(s):
                sa = slot_idx[si]
                for sj in range(s):
                    sb = slot_idx[sj]
                    if len(sa) and len(sb):
                        c6_mat[si, sj, : len(sa), : len(sb)] = c6_grid[
                            si, sj
                        ][np.ix_(sa, sb)]
            base["cn_ref"] = cn_ref
            base["cn_valid"] = cn_valid
            base["c6_mat"] = c6_mat
            return base

        base["c6_ref"] = np.array(
            c6_grid.reshape(s, s, 25), dtype=np.float64
        )
        base["cn1_ref"] = np.array(
            cn1_grid.reshape(s, s, 25), dtype=np.float64
        )
        base["cn2_ref"] = np.array(
            cn2_grid.reshape(s, s, 25), dtype=np.float64
        )
        return base

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        raw = self._element_tables_numpy(elements)
        params: dict[str, Any] = {}
        for name, val in raw.items():
            if isinstance(val, np.ndarray):
                if val.dtype == np.bool_:
                    params[name] = (
                        val
                        if self.backend == "numpy"
                        else self._to_backend(val)
                    )
                else:
                    params[name] = self._to_backend(val)
            else:
                params[name] = val
        params.update(self._d3_scalar_params())
        self._param_cache[key] = params
        return params

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        _, e_atom, _, _ = _dftd3_terms(
            system,
            nbrs,
            params,
            damping=self.damping,
            cutoff=self.cutoff,
            cuton=self.cuton,
            cn_cutoff=self.cn_cutoff,
            cn_cuton=self.cn_cuton,
            smoothing=self.smoothing,
            need_grad=False,
        )
        return e_atom

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        need_grad = "forces" in want or "stress" in want
        need_stress = "stress" in want
        _, e_atom, forces, virial = _dftd3_terms(
            system,
            nbrs,
            params,
            damping=self.damping,
            cutoff=self.cutoff,
            cuton=self.cuton,
            cn_cutoff=self.cn_cutoff,
            cn_cuton=self.cn_cuton,
            smoothing=self.smoothing,
            need_grad=need_grad,
            need_stress=need_stress,
        )
        result: dict[str, Any] = {}
        if "energy" in want:
            result["energy"] = graph_sum(e_atom, system)
        if "energies" in want:
            result["energies"] = e_atom
        if "forces" in want:
            result["forces"] = forces
        if "stress" in want:
            volume = graph_volume(system)[:, None, None]
            result["stress"] = virial / volume
        return result
