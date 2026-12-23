"""Tersoff bond-order potentials (standard, ``tersoff/mod``, ``tersoff/zbl``).

Matches LAMMPS ``pair_style tersoff``, ``tersoff/mod`` and ``tersoff/zbl``.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.tersoff import TersoffParameters, read_tersoff
from arrayff.models.base import Capabilities, Potential
from arrayff.models.pairwise.forms import ZBL_EXP
from arrayff.neighbors._manybody import flat_pairs, triplets_from_edges
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["Tersoff"]

# LAMMPS pair_tersoff_zbl.cpp (Devanathan et al., 1998) metal-unit constants:
# global_a_0 = 0.529 A, global_epsilon_0 = 0.00552635 e^2/(eV*A).
_ZBL_A0_TERSOFF = 0.8854 * 0.529
_ZBL_KE_TERSOFF = 1.0 / (4.0 * math.pi * 0.00552635)
_ZBL_C = (0.1818, 0.5099, 0.2802, 0.02817)
_ZBL_D = (3.2, 0.9423, 0.4029, 0.2016)


def _fc_standard(
    r: Any, big_r: Any, big_d: Any, with_deriv: bool
) -> tuple[Any, Any]:
    r_lo = big_r - big_d
    r_hi = big_r + big_d
    in_trans = do("logical_and", r > r_lo, r < r_hi)
    r_t = do("where", in_trans, r, big_r)
    safe_d = do("where", big_d > 0.0, big_d, 1.0)
    arg = (0.5 * math.pi) * (r_t - big_r) / safe_d
    fc_t = 0.5 - 0.5 * do("sin", arg)
    fc = do("where", r <= r_lo, 1.0, do("where", r < r_hi, fc_t, 0.0))
    if not with_deriv:
        return fc, None
    dfc_t = -(0.25 * math.pi / safe_d) * do("cos", arg)
    dfc = do("where", in_trans, dfc_t, 0.0)
    return fc, dfc


def _fc_mod(
    r: Any, big_r: Any, big_d: Any, with_deriv: bool
) -> tuple[Any, Any]:
    r_lo = big_r - big_d
    r_hi = big_r + big_d
    in_trans = do("logical_and", r > r_lo, r < r_hi)
    r_t = do("where", in_trans, r, big_r)
    safe_d = do("where", big_d > 0.0, big_d, 1.0)
    width = 2.0 * safe_d
    arg = math.pi * (r_t - r_lo) / width
    fc_t = 0.5 + (9.0 / 16.0) * do("cos", arg) - (1.0 / 16.0) * do(
        "cos", 3.0 * arg
    )
    fc = do("where", r <= r_lo, 1.0, do("where", r < r_hi, fc_t, 0.0))
    if not with_deriv:
        return fc, None
    scale = math.pi / width
    dfc_t = scale * (
        -(9.0 / 16.0) * do("sin", arg) + (3.0 / 16.0) * do("sin", 3.0 * arg)
    )
    dfc = do("where", in_trans, dfc_t, 0.0)
    return fc, dfc


def _zbl_raw(
    r: Any, pref: Any, inv_a: Any, with_deriv: bool
) -> tuple[Any, Any]:
    inv_r = 1.0 / r
    phi: Any = 0.0
    dphi: Any = 0.0
    for ci, di in zip(_ZBL_C, _ZBL_D, strict=True):
        k = di * inv_a
        term = ci * do("exp", -k * r)
        phi = phi + term
        if with_deriv:
            dphi = dphi - k * term
    e = pref * phi * inv_r
    if not with_deriv:
        return e, None
    de = pref * (dphi * inv_r - phi * inv_r * inv_r)
    return e, de


def _tersoff_angular(
    variant: str,
    params: dict[str, Any],
    sc: Any,
    sb: Any,
    se: Any,
    cos_t: Any,
    with_derivatives: bool,
) -> tuple[Any, Any]:
    """Angular function ``g(cos theta)`` and optional ``dg / d(cos theta)``."""
    h = params["h3"][sc, sb, se]
    dh_cos = h - cos_t
    dh2 = dh_cos * dh_cos
    if variant in ("mod", "modc"):
        c1 = params["c1_3"][sc, sb, se]
        c2 = params["c2_3"][sc, sb, se]
        c3 = params["c3_3"][sc, sb, se]
        c4 = params["c4_3"][sc, sb, se]
        c5 = params["c5_3"][sc, sb, se]
        exp_c5 = do("exp", -c5 * dh2)
        denom_g = c3 + dh2
        frac = c2 * dh2 / denom_g
        g_val = c1 + frac * (1.0 + c4 * exp_c5)
        if not with_derivatives:
            return g_val, None
        dfrac_dh = 2.0 * c2 * c3 * dh_cos / (denom_g * denom_g)
        dg_dh = dfrac_dh * (1.0 + c4 * exp_c5) + frac * (
            -2.0 * c4 * c5 * dh_cos * exp_c5
        )
        return g_val, -dg_dh
    c = params["c3"][sc, sb, se]
    d = params["d3"][sc, sb, se]
    c2 = c * c
    d2 = d * d
    denom_g = d2 + dh2
    g_val = 1.0 + c2 / d2 - c2 / denom_g
    if not with_derivatives:
        return g_val, None
    return g_val, -2.0 * c2 * dh_cos / (denom_g * denom_g)


def _tersoff_zeta_forces(
    dE_dzeta: Any,
    tri_cache: tuple[Any, ...],
    n_atoms: int,
    with_stress: bool,
    system: System,
) -> tuple[Any, Any]:
    """Scatter three-body bond-order forces and optional per-atom virial."""
    (
        valid3,
        e_bond,
        center,
        bond_at,
        env_at,
        vec_b,
        vec_e,
        inv_rb,
        inv_re,
        u_b,
        u_e,
        cos_t,
        fc_e,
        dfc_e,
        gamma,
        g_val,
        dg_dcos,
        alpha,
        exp_diff,
        ddiff_m,
        dzeta,
        has_alpha3,
    ) = tri_cache

    w_edge = dE_dzeta[e_bond]
    if has_alpha3:
        term_diff = dzeta * (alpha * ddiff_m)
        dE_drb = w_edge * term_diff
        ddz_dre = dfc_e * gamma * g_val * exp_diff - term_diff
        ddz_dcos = fc_e * gamma * dg_dcos * exp_diff
    else:
        dE_drb = None
        ddz_dre = dfc_e * gamma * g_val
        ddz_dcos = fc_e * gamma * dg_dcos

    dE_dre = w_edge * ddz_dre
    dE_dcos = w_edge * ddz_dcos

    g_b = (dE_dcos * inv_rb)[:, None] * (u_e - cos_t[:, None] * u_b)
    if dE_drb is not None:
        g_b = g_b + dE_drb[:, None] * u_b
    g_e = (
        dE_dre[:, None] * u_e
        + (dE_dcos * inv_re)[:, None] * (u_b - cos_t[:, None] * u_e)
    )
    g_b = do("where", valid3[:, None], g_b, 0.0)
    g_e = do("where", valid3[:, None], g_e, 0.0)

    f3 = (
        segment_sum(g_b + g_e, center, n_atoms)
        - segment_sum(g_b, bond_at, n_atoms)
        - segment_sum(g_e, env_at, n_atoms)
    )
    v3 = None
    if with_stress:
        if system.n_graphs == 1:
            v3_tot = do("einsum", "ei,ej->ij", vec_b, g_b) + do(
                "einsum", "ei,ej->ij", vec_e, g_e
            )
            v3 = do("reshape", v3_tot, (1, 3, 3))
        else:
            v3_tri = (
                vec_b[:, :, None] * g_b[:, None, :]
                + vec_e[:, :, None] * g_e[:, None, :]
            )
            v3 = graph_sum(segment_sum(v3_tri, center, n_atoms), system)
    return f3, v3


class Tersoff(Potential[dict[str, Any]]):
    """Tersoff bond-order potential (``standard``, ``mod``, ``zbl``).

    Reads LAMMPS ``.tersoff``, ``.tersoff.mod`` and ``.tersoff.zbl`` files
    from a local path or ``arrayff.data/tersoff/``.
    """

    name = "tersoff"
    data_subdir: ClassVar[str] = "tersoff"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
    )

    def __init__(
        self,
        potential: str | pathlib.Path | TersoffParameters = "Si.tersoff",
        *,
        variant: str | None = None,
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if isinstance(potential, TersoffParameters):
            self._potential_params = potential
        else:
            self._potential_params = read_tersoff(
                resolve_potential(potential, self.data_subdir),
                variant=variant,
            )
        self.variant = self._potential_params.variant
        cutoff = self._potential_params.max_cutoff()
        if cutoff <= 0.0:
            raise ValueError("Tersoff potential has zero cutoff")
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        super().__init__(
            cutoff,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout="edges",
            element_map=element_map,
        )

    @property
    def potential_params(self) -> TersoffParameters:
        return self._potential_params

    @property
    def parameters(self) -> TersoffParameters:
        return self._potential_params

    def _with_triplets(self, base: Neighbors) -> Neighbors:
        if base.triplets is not None:
            return base
        source, target, valid = flat_pairs(base.pairs)
        triplets = triplets_from_edges(source, target, valid).to_backend(
            self.backend, device=self.device
        )
        return Neighbors(pairs=base.pairs, triplets=triplets)

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        return self._with_triplets(nbrs)

    def _symbols(self, elements: np.ndarray) -> list[str]:
        return self._map_symbols(elements)

    def _tables_for_symbols(
        self, syms: Sequence[str], *, allow_missing: bool = False
    ) -> dict[str, Any]:
        s = len(syms)
        A = np.zeros((s, s))
        B = np.zeros((s, s))
        lam1 = np.zeros((s, s))
        lam2 = np.zeros((s, s))
        R2 = np.zeros((s, s))
        D2 = np.ones((s, s))
        beta = np.zeros((s, s))
        n_exp = np.ones((s, s))
        eta = np.ones((s, s))
        c0 = np.zeros((s, s))
        zbl_pref = np.zeros((s, s))
        zbl_inva = np.ones((s, s))
        zbl_cut = np.zeros((s, s))
        zbl_scale = np.zeros((s, s))

        entries = self._potential_params.entries
        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                if allow_missing and (ei, ej, ej) not in entries:
                    continue
                e = self._potential_params.entry(ei, ej, ej)
                A[i, j] = e.A
                B[i, j] = e.B
                lam1[i, j] = e.lambda1
                lam2[i, j] = e.lambda2
                R2[i, j] = e.R
                D2[i, j] = e.D
                beta[i, j] = e.beta
                n_exp[i, j] = e.n
                eta[i, j] = e.eta
                c0[i, j] = e.c0
                if self.variant == "zbl":
                    zi, zj = e.Z_i, e.Z_j
                    zbl_pref[i, j] = _ZBL_KE_TERSOFF * zi * zj
                    if zi > 0.0 and zj > 0.0:
                        zbl_inva[i, j] = (
                            zi**ZBL_EXP + zj**ZBL_EXP
                        ) / _ZBL_A0_TERSOFF
                    zbl_cut[i, j] = e.ZBLcut
                    zbl_scale[i, j] = e.ZBLexpscale

        m3 = np.ones((s, s, s))
        gamma3 = np.ones((s, s, s))
        alpha3 = np.zeros((s, s, s))
        c3 = np.zeros((s, s, s))
        d3 = np.ones((s, s, s))
        h3 = np.zeros((s, s, s))
        R3 = np.zeros((s, s, s))
        D3 = np.ones((s, s, s))
        c1_3 = np.zeros((s, s, s))
        c2_3 = np.zeros((s, s, s))
        c3_3 = np.ones((s, s, s))
        c4_3 = np.zeros((s, s, s))
        c5_3 = np.zeros((s, s, s))

        for i, ei in enumerate(syms):
            for j, ej in enumerate(syms):
                for k, ek in enumerate(syms):
                    if allow_missing and (ei, ej, ek) not in entries:
                        continue
                    e = self._potential_params.entry(ei, ej, ek)
                    m3[i, j, k] = e.m
                    gamma3[i, j, k] = e.gamma
                    alpha3[i, j, k] = e.lambda3**e.m
                    c3[i, j, k] = e.c
                    d3[i, j, k] = e.d
                    h3[i, j, k] = e.costheta0
                    R3[i, j, k] = e.R
                    D3[i, j, k] = e.D
                    c1_3[i, j, k] = e.c1
                    c2_3[i, j, k] = e.c2
                    c3_3[i, j, k] = e.c3
                    c4_3[i, j, k] = e.c4
                    c5_3[i, j, k] = e.c5

        out: dict[str, Any] = {
            "A": self._to_backend(A),
            "B": self._to_backend(B),
            "lam1": self._to_backend(lam1),
            "lam2": self._to_backend(lam2),
            "R2": self._to_backend(R2),
            "D2": self._to_backend(D2),
            "beta": self._to_backend(beta),
            "n": self._to_backend(n_exp),
            "eta": self._to_backend(eta),
            "m3": self._to_backend(m3),
            "gamma3": self._to_backend(gamma3),
            "alpha3": self._to_backend(alpha3),
            "c3": self._to_backend(c3),
            "d3": self._to_backend(d3),
            "h3": self._to_backend(h3),
            "R3": self._to_backend(R3),
            "D3": self._to_backend(D3),
            "has_alpha3": bool(np.any(alpha3 != 0.0)),
            "same_cut3": bool(
                np.all(R3 == R2[:, None, :]) and np.all(D3 == D2[:, None, :])
            ),
        }
        if self.variant == "zbl":
            out.update(
                {
                    "zbl_pref": self._to_backend(zbl_pref),
                    "zbl_inva": self._to_backend(zbl_inva),
                    "zbl_cut": self._to_backend(zbl_cut),
                    "zbl_scale": self._to_backend(zbl_scale),
                }
            )
        elif self.variant in ("mod", "modc"):
            out.update(
                {
                    "c1_3": self._to_backend(c1_3),
                    "c2_3": self._to_backend(c2_3),
                    "c3_3": self._to_backend(c3_3),
                    "c4_3": self._to_backend(c4_3),
                    "c5_3": self._to_backend(c5_3),
                }
            )
            if self.variant == "modc":
                out["c0"] = self._to_backend(c0)
        return out

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        out = self._tables_for_symbols(self._symbols(elements))
        self._param_cache[key] = out
        return out

    def _tersoff_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
        with_stress: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Compute per-atom energies and optional force/virial terms."""
        species = system.species
        view = pair_view(system, nbrs.pairs)
        si = view.gather_i(species)
        sj = view.gather_j(species)
        n_edges = int(view.r.shape[0])
        n_atoms = int(system.positions.shape[0])

        R2 = params["R2"][si, sj]
        D2 = params["D2"][si, sj]
        cut2 = R2 + D2
        inside2 = view.valid(do("logical_and", view.r < cut2, view.r > 0.0))
        r_safe = do("where", inside2, view.r, cut2 + 1.0)
        fc_fn = (
            _fc_mod if self.variant in ("mod", "modc") else _fc_standard
        )
        has_alpha3 = bool(params.get("has_alpha3", True))
        same_cut3 = bool(params.get("same_cut3", False))

        # Eager 2B compaction: avoid evaluating exp/fc/pow on skin-margin edges.
        act2 = active_indices(inside2) if not view.padded else None
        if act2 is not None:
            if int(act2.shape[0]) == 0:
                zeros_n = do("zeros", (n_atoms,), like=view.r)
                pair_coeff = (
                    do("zeros", (n_edges,), like=view.r)
                    if with_derivatives
                    else None
                )
                return zeros_n, view, pair_coeff, None, None
            r_2 = view.r[act2]
            si_2 = si[act2]
            sj_2 = sj[act2]
            fc2_a, dfc2_a = fc_fn(r_2, R2[act2], D2[act2], with_derivatives)
            inv_r2_a = 1.0 / r_2
            u_e_a = view.vectors[act2] * inv_r2_a[:, None]
            remap2 = do("cumsum", do("astype", inside2, "int64"), 0) - 1
            fc2 = None
            dfc2 = None
        else:
            r_2 = r_safe
            si_2 = si
            sj_2 = sj
            fc2, dfc2 = fc_fn(r_safe, R2, D2, with_derivatives)
            fc2 = do("where", inside2, fc2, 0.0)
            if with_derivatives:
                dfc2 = do("where", inside2, dfc2, 0.0)
            fc2_a = fc2
            dfc2_a = dfc2
            inv_r2_a = None
            u_e_a = None
            remap2 = None

        A = params["A"][si_2, sj_2]
        B = params["B"][si_2, sj_2]
        lam1 = params["lam1"][si_2, sj_2]
        lam2 = params["lam2"][si_2, sj_2]
        fR = A * do("exp", -lam1 * r_2)
        fA = -B * do("exp", -lam2 * r_2)

        # Build zeta_{ij} over directed triplet pairs (i->j;k) and (i->k;j).
        triplets = nbrs.triplets
        has_tri = triplets is not None and len(triplets) > 0
        zeta_a = do("zeros", (int(r_2.shape[0]),), like=view.r)
        tri_cache = None

        if has_tri:
            assert triplets is not None
            e_a = triplets.edge_first
            e_b = triplets.edge_second
            if same_cut3 and act2 is not None:
                assert remap2 is not None and u_e_a is not None
                assert inv_r2_a is not None
                # Both edges must be inside2; share cos_t in both directions.
                half_ok = do("logical_and", inside2[e_a], inside2[e_b])
                if triplets.mask is not None:
                    half_ok = do("logical_and", half_ok, triplets.mask)
                h_act = active_indices(half_ok, keep_empty=True)
                assert h_act is not None
                if int(h_act.shape[0]) == 0:
                    has_tri = False
                else:
                    ea_h = e_a[h_act]
                    eb_h = e_b[h_act]
                    ra_h = remap2[ea_h]
                    rb_h = remap2[eb_h]
                    ua_h = u_e_a[ra_h]
                    ub_h = u_e_a[rb_h]
                    cos_h = do("sum", ua_h * ub_h, axis=-1)
                    cen_h = triplets.center[h_act]
                    fir_h = triplets.first[h_act]
                    sec_h = triplets.second[h_act]

                    e_bond = do("concatenate", [ra_h, rb_h], axis=0)
                    e_env = do("concatenate", [rb_h, ra_h], axis=0)
                    center = do("concatenate", [cen_h, cen_h], axis=0)
                    bond_at = do("concatenate", [fir_h, sec_h], axis=0)
                    env_at = do("concatenate", [sec_h, fir_h], axis=0)
                    cos_t = do("concatenate", [cos_h, cos_h], axis=0)
                    u_b = do("concatenate", [ua_h, ub_h], axis=0)
                    u_e = do("concatenate", [ub_h, ua_h], axis=0)
                    inv_rb = inv_r2_a[e_bond]
                    inv_re = inv_r2_a[e_env]
                    vec_b = do(
                        "concatenate",
                        [view.vectors[ea_h], view.vectors[eb_h]],
                        axis=0,
                    )
                    vec_e = do(
                        "concatenate",
                        [view.vectors[eb_h], view.vectors[ea_h]],
                        axis=0,
                    )
                    rb_s = r_2[e_bond]
                    re_s = r_2[e_env]
                    fc_e = fc2_a[e_env]
                    dfc_e = dfc2_a[e_env] if with_derivatives else None
                    sc = species[center]
                    sb = species[bond_at]
                    se = species[env_at]
                    valid3 = rb_s > 0.0
                    g_val, dg_dcos = _tersoff_angular(
                        self.variant,
                        params,
                        sc,
                        sb,
                        se,
                        cos_t,
                        with_derivatives,
                    )
                    gamma = params["gamma3"][sc, sb, se]
                    if has_alpha3:
                        m_val = params["m3"][sc, sb, se]
                        alpha = params["alpha3"][sc, sb, se]
                        diff = rb_s - re_s
                        is_cubic = m_val > 2.0
                        diff_m = do("where", is_cubic, diff * diff * diff, diff)
                        exp_diff = do("exp", alpha * diff_m)
                        dzeta = fc_e * gamma * g_val * exp_diff
                        ddiff_m = (
                            do("where", is_cubic, 3.0 * diff * diff, 1.0)
                            if with_derivatives
                            else None
                        )
                    else:
                        alpha = None
                        exp_diff = None
                        ddiff_m = None
                        dzeta = fc_e * gamma * g_val
                    zeta_a = segment_sum(dzeta, e_bond, int(r_2.shape[0]))
                    if with_derivatives:
                        tri_cache = (
                            valid3,
                            e_bond,
                            center,
                            bond_at,
                            env_at,
                            vec_b,
                            vec_e,
                            inv_rb,
                            inv_re,
                            u_b,
                            u_e,
                            cos_t,
                            fc_e,
                            dfc_e,
                            gamma,
                            g_val,
                            dg_dcos,
                            alpha,
                            exp_diff,
                            ddiff_m,
                            dzeta,
                            has_alpha3,
                        )
            else:
                e_bond_raw = do("concatenate", [e_a, e_b], axis=0)
                e_env_raw = do("concatenate", [e_b, e_a], axis=0)
                center = do(
                    "concatenate", [triplets.center, triplets.center], axis=0
                )
                bond_at = do(
                    "concatenate", [triplets.first, triplets.second], axis=0
                )
                env_at = do(
                    "concatenate", [triplets.second, triplets.first], axis=0
                )

                r_b = view.r[e_bond_raw]
                r_e = view.r[e_env_raw]

                sc = species[center]
                sb = species[bond_at]
                se = species[env_at]

                R3 = params["R3"][sc, sb, se]
                D3 = params["D3"][sc, sb, se]
                cut3 = R3 + D3
                in_b = inside2[e_bond_raw]
                in_e = do("logical_and", r_e < cut3, r_e > 0.0)
                valid3 = do("logical_and", in_b, in_e)
                if triplets.mask is not None:
                    m_cat = do(
                        "concatenate", [triplets.mask, triplets.mask], axis=0
                    )
                    valid3 = do("logical_and", valid3, m_cat)

                active3 = active_indices(valid3, keep_empty=True)
                if active3 is not None:
                    if int(active3.shape[0]) == 0:
                        has_tri = False
                    else:
                        e_bond_raw = e_bond_raw[active3]
                        e_env_raw = e_env_raw[active3]
                        center = center[active3]
                        bond_at = bond_at[active3]
                        env_at = env_at[active3]
                        r_b = r_b[active3]
                        r_e = r_e[active3]
                        sc = sc[active3]
                        sb = sb[active3]
                        se = se[active3]
                        R3 = R3[active3]
                        D3 = D3[active3]
                        cut3 = cut3[active3]
                        valid3 = valid3[active3]

                if has_tri:
                    vec_b = view.vectors[e_bond_raw]
                    vec_e = view.vectors[e_env_raw]
                    rb_s = do("where", valid3, r_b, 1.0)
                    re_s = do("where", valid3, r_e, cut3 + 1.0)
                    fc_e, dfc_e = fc_fn(re_s, R3, D3, with_derivatives)
                    fc_e = do("where", valid3, fc_e, 0.0)
                    if with_derivatives:
                        dfc_e = do("where", valid3, dfc_e, 0.0)

                    inv_rb = 1.0 / rb_s
                    inv_re = 1.0 / re_s
                    u_b = vec_b * inv_rb[:, None]
                    u_e = vec_e * inv_re[:, None]
                    cos_t = do("sum", u_b * u_e, axis=-1)

                    g_val, dg_dcos = _tersoff_angular(
                        self.variant,
                        params,
                        sc,
                        sb,
                        se,
                        cos_t,
                        with_derivatives,
                    )

                    gamma = params["gamma3"][sc, sb, se]
                    if has_alpha3:
                        m_val = params["m3"][sc, sb, se]
                        alpha = params["alpha3"][sc, sb, se]
                        diff = rb_s - re_s
                        is_cubic = m_val > 2.0
                        diff_m = do("where", is_cubic, diff * diff * diff, diff)
                        exp_diff = do("exp", alpha * diff_m)
                        dzeta = do(
                            "where",
                            valid3,
                            fc_e * gamma * g_val * exp_diff,
                            0.0,
                        )
                        ddiff_m = (
                            do("where", is_cubic, 3.0 * diff * diff, 1.0)
                            if with_derivatives
                            else None
                        )
                    else:
                        alpha = None
                        exp_diff = None
                        ddiff_m = None
                        dzeta = do("where", valid3, fc_e * gamma * g_val, 0.0)
                    e_bond = (
                        remap2[e_bond_raw]
                        if remap2 is not None
                        else e_bond_raw
                    )
                    zeta_a = segment_sum(dzeta, e_bond, int(r_2.shape[0]))
                    if with_derivatives:
                        tri_cache = (
                            valid3,
                            e_bond,
                            center,
                            bond_at,
                            env_at,
                            vec_b,
                            vec_e,
                            inv_rb,
                            inv_re,
                            u_b,
                            u_e,
                            cos_t,
                            fc_e,
                            dfc_e,
                            gamma,
                            g_val,
                            dg_dcos,
                            alpha,
                            exp_diff,
                            ddiff_m,
                            dzeta,
                            has_alpha3,
                        )

        # Bond order b_{ij}
        beta = params["beta"][si_2, sj_2]
        n_exp = params["n"][si_2, sj_2]
        p_pow = (
            params["eta"][si_2, sj_2]
            if self.variant in ("mod", "modc")
            else n_exp
        )
        x = beta * zeta_a
        dx_dzeta = beta

        pos_x = x > 0.0
        x_safe = do("where", pos_x, x, 1.0)
        xp = do("where", pos_x, x_safe**p_pow, 0.0)
        one_p = 1.0 + xp
        q_exp = -0.5 / n_exp
        b_ij = do("where", pos_x, one_p**q_exp, 1.0)

        inner_e = fR + b_ij * fA
        if self.variant == "modc":
            inner_e = inner_e + params["c0"][si_2, sj_2]
        ters_e = fc2_a * inner_e
        if self.variant == "zbl":
            zbl_e, dzbl_dr = _zbl_raw(
                r_2,
                params["zbl_pref"][si_2, sj_2],
                params["zbl_inva"][si_2, sj_2],
                with_derivatives,
            )
            af = params["zbl_scale"][si_2, sj_2]
            rc_z = params["zbl_cut"][si_2, sj_2]
            arg_f = af * (r_2 - rc_z)
            arg_c = do(
                "where",
                arg_f < -60.0,
                -60.0,
                do("where", arg_f > 60.0, 60.0, arg_f),
            )
            f_fermi = 1.0 / (1.0 + do("exp", -arg_c))
            pair_e = (1.0 - f_fermi) * zbl_e + f_fermi * ters_e
        else:
            f_fermi = None
            zbl_e = None
            dzbl_dr = None
            af = None
            pair_e = ters_e

        if act2 is not None:
            energies = 0.5 * segment_sum(pair_e, view.centre[act2], n_atoms)
        else:
            pair_e = do("where", inside2, pair_e, 0.0)
            energies = 0.5 * view.to_atoms(pair_e)
        if not with_derivatives:
            return energies, view, None, None, None

        dfR = -lam1 * fR
        dfA = -lam2 * fA
        dters_dr = dfc2_a * inner_e + fc2_a * (dfR + b_ij * dfA)
        if self.variant == "zbl":
            assert (
                f_fermi is not None
                and zbl_e is not None
                and dzbl_dr is not None
                and af is not None
            )
            df_fermi = af * f_fermi * (1.0 - f_fermi)
            dpair_dr = (
                (1.0 - f_fermi) * dzbl_dr
                + f_fermi * dters_dr
                + df_fermi * (ters_e - zbl_e)
            )
            dE_db = 0.5 * f_fermi * fc2_a * fA
        else:
            dpair_dr = dters_dr
            dE_db = 0.5 * fc2_a * fA

        if act2 is not None:
            assert inv_r2_a is not None
            pair_coeff = segment_sum(dpair_dr * inv_r2_a, act2, n_edges)
        else:
            pair_coeff = do("where", inside2, dpair_dr / r_safe, 0.0)

        if tri_cache is None:
            return energies, view, pair_coeff, None, None

        db_dx = do(
            "where",
            pos_x,
            q_exp * p_pow * (xp / x_safe) * (b_ij / one_p),
            0.0,
        )
        dE_dzeta = (
            dE_db * db_dx * dx_dzeta
            if act2 is not None
            else do("where", inside2, dE_db * db_dx * dx_dzeta, 0.0)
        )
        f3, v3 = _tersoff_zeta_forces(
            dE_dzeta, tri_cache, n_atoms, with_stress, system
        )
        return energies, view, pair_coeff, f3, v3

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _, _, _ = self._tersoff_terms(
            system, nbrs, params, with_derivatives=False
        )
        return energies

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        with_deriv = "forces" in want or "stress" in want
        energies, view, pair_coeff, f3, v3_atom = self._tersoff_terms(
            system,
            nbrs,
            params,
            with_derivatives=with_deriv,
            with_stress="stress" in want,
        )
        out: dict[str, Any] = {}
        if "energy" in want:
            out["energy"] = graph_sum(energies, system)
        if "energies" in want:
            out["energies"] = energies
        if "forces" in want:
            from arrayff.neighbors._table import NeighborEdgeList

            assert isinstance(nbrs.pairs, NeighborEdgeList)
            # Because b_{ij} != b_{ji}, each directed edge (i -> j) carries
            # energy 0.5 * V_{ij} and exerts +g on i and -g on j.
            g_pair = (0.5 * pair_coeff)[:, None] * view.vectors
            n_atoms = int(system.positions.shape[0])
            forces = segment_sum(
                g_pair, nbrs.pairs.source, n_atoms
            ) - segment_sum(g_pair, nbrs.pairs.target, n_atoms)
            if f3 is not None:
                forces = forces + f3
            out["forces"] = forces
        if "stress" in want:
            virial = view.virial(pair_coeff, system)
            if v3_atom is not None:
                virial = virial + v3_atom
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
