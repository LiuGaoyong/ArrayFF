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

from arrayff.core.dispatch import do
from arrayff.core.switching import quintic_switch
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.models.base import Capabilities, Potential
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["D3_FUNCTIONALS", "DFTD3"]

_BOHR_TO_ANGSTROM: float = float(units.Bohr)
_HARTREE_TO_EV: float = float(units.Hartree)
_D3_K1: float = 16.0
_D3_K3: float = -4.0

#: Published DFT-D3 damping presets ``(damping, functional) -> params``.
#: Keys are ``s6``, ``s8``, ``a1``, ``a2`` for BJ/BJM damping and
#: ``s6``, ``s8``, ``rs6``, ``rs8``, ``alp`` for zero/zerom damping.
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
        "s8": 0.3589,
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
) -> tuple[Any, Any, Any]:
    """Pure array-API DFT-D3 kernel returning ``(pv, e_atom, coeff)``.

    ``coeff`` is ``(dE / dr_ij) / r_ij`` summed over both directions
    (including the coordination-number chain-rule contribution) when
    ``need_grad`` is ``True``, and ``None`` otherwise.
    """
    pv = pair_view(system, nbrs.pairs)
    si = pv.gather_i(system.species)
    sj = pv.gather_j(system.species)

    r_ang = pv.r
    in_disp = pv.valid(r_ang < cutoff)
    in_cn = pv.valid(r_ang < cn_cutoff)
    r_safe = do("where", in_disp, r_ang, 1.0)
    r_bohr = r_safe / _BOHR_TO_ANGSTROM

    # Smooth switching for dispersion and coordination-number cutoffs.
    if smoothing and cuton < cutoff:
        s_disp, ds_disp = quintic_switch(r_safe, cuton, cutoff)
    else:
        s_disp = do("ones_like", r_safe)
        ds_disp = do("zeros_like", r_safe)
    s_disp = do("where", in_disp, s_disp, 0.0)
    ds_disp = do("where", in_disp, ds_disp, 0.0)

    if smoothing and cn_cuton < cn_cutoff:
        s_cn, ds_cn = quintic_switch(r_safe, cn_cuton, cn_cutoff)
    else:
        s_cn = do("ones_like", r_safe)
        ds_cn = do("zeros_like", r_safe)
    s_cn = do("where", in_cn, s_cn, 0.0)
    ds_cn = do("where", in_cn, ds_cn, 0.0)

    # Fractional coordination numbers CN_i = sum_j s_cn(r_ij) * sigma(u_ij).
    rcov = params["rcov"]
    rcov_ij = rcov[si] + rcov[sj]
    u = _D3_K1 * (rcov_ij / r_bohr - 1.0)
    u_clip = do("clip", u, -60.0, 60.0)
    sig = 1.0 / (1.0 + do("exp", -u_clip))
    cn_pair = sig * s_cn
    cn = pv.to_atoms(cn_pair)

    cn_i = pv.gather_i(cn)
    cn_j = pv.gather_j(cn)

    # Smooth Gaussian-weighted C6(CN_i, CN_j) interpolation over 5x5 grid.
    c6_ref = params["c6_ref"][si, sj]  # (..., 25)
    cn1_ref = params["cn1_ref"][si, sj]
    cn2_ref = params["cn2_ref"][si, sj]
    c6_valid = c6_ref > 0.0

    diff_i = cn_i[..., None] - cn1_ref
    diff_j = cn_j[..., None] - cn2_ref
    logits = _D3_K3 * (diff_i * diff_i + diff_j * diff_j)
    logits_masked = do("where", c6_valid, logits, -1.0e30)
    l_max = do("max", logits_masked, axis=-1, keepdims=True)
    exp_l = do("where", c6_valid, do("exp", logits_masked - l_max), 0.0)
    z_sum = do("sum", exp_l, axis=-1, keepdims=True)
    has_ref = z_sum > 0.0
    w = exp_l / do("where", has_ref, z_sum, 1.0)
    c6 = do("sum", w * c6_ref, axis=-1)

    q_ij = params["r2r4"][si] * params["r2r4"][sj]
    three_q = 3.0 * q_ij

    s6 = params["s6"]
    s8 = params["s8"]
    r2 = r_bohr * r_bohr
    r6 = r2 * r2 * r2
    r8 = r6 * r2

    if damping in ("bj", "bjm"):
        a1 = params["a1"]
        a2 = params["a2"]
        r_bj = a1 * do("sqrt", three_q) + a2
        rb2 = r_bj * r_bj
        rb6 = rb2 * rb2 * rb2
        rb8 = rb6 * rb2
        f6 = 1.0 / (r6 + rb6)
        f8 = 1.0 / (r8 + rb8)
        if need_grad:
            df6_drb = -6.0 * (r2 * r2 * r_bohr) * (f6 * f6)
            df8_drb = -8.0 * (r6 * r_bohr) * (f8 * f8)
        else:
            df6_drb = None
            df8_drb = None
    elif damping == "zero":
        rs6 = params["rs6"]
        rs8 = params["rs8"]
        alp6 = params["alp"]
        alp8 = alp6 + 2.0
        r0 = params["r0ab"][si, sj]
        rr = r0 / r_bohr
        t6 = rs6 * rr
        t8 = rs8 * rr
        d6 = 1.0 / (1.0 + 6.0 * (t6**alp6))
        d8 = 1.0 / (1.0 + 6.0 * (t8**alp8))
        f6 = d6 / r6
        f8 = d8 / r8
        if need_grad:
            df6_drb = (f6 / r_bohr) * (alp6 * (1.0 - d6) - 6.0)
            df8_drb = (f8 / r_bohr) * (alp8 * (1.0 - d8) - 8.0)
        else:
            df6_drb = None
            df8_drb = None
    else:
        # "zerom" (modified zero damping)
        rs6 = params["rs6"]
        rs8 = params["rs8"]
        alp6 = params["alp"]
        alp8 = alp6 + 2.0
        r0 = params["r0ab"][si, sj]
        r0_beta = rs8 * r0
        rr = r_bohr / r0
        t6 = rr / rs6 + r0_beta
        t8 = rr + r0_beta
        d6 = 1.0 / (1.0 + 6.0 * (t6 ** (-alp6)))
        d8 = 1.0 / (1.0 + 6.0 * (t8 ** (-alp8)))
        f6 = d6 / r6
        f8 = d8 / r8
        if need_grad:
            dt6_drb = 1.0 / (rs6 * r0)
            dt8_drb = 1.0 / r0
            dd6_drb = d6 * (1.0 - d6) * (alp6 / t6) * dt6_drb
            dd8_drb = d8 * (1.0 - d8) * (alp8 / t8) * dt8_drb
            df6_drb = dd6_drb / r6 - 6.0 * f6 / r_bohr
            df8_drb = dd8_drb / r8 - 8.0 * f8 / r_bohr
        else:
            df6_drb = None
            df8_drb = None

    radial = s6 * f6 + s8 * three_q * f8
    g_c6 = -_HARTREE_TO_EV * s_disp * radial
    phi = c6 * g_c6
    e_atom = 0.5 * pv.to_atoms(phi)

    if not need_grad:
        return pv, e_atom, None

    # Direct radial derivative: d(phi_ij)/dr_ij
    dradial_drb = s6 * df6_drb + s8 * three_q * df8_drb
    dphi_dr = -_HARTREE_TO_EV * c6 * (
        ds_disp * radial + s_disp * dradial_drb / _BOHR_TO_ANGSTROM
    )
    dphi_dr = do("where", in_disp, dphi_dr, 0.0)

    # Indirect CN chain-rule derivative: (dE/dCN_i + dE/dCN_j) * d(cn_ij)/dr_ij
    # c6ab is symmetric under (i, a) <-> (j, b), so dE/dCN_i sums g_ij*dc6/dcni.
    dc6_dcni = do(
        "sum",
        w * (c6_ref - c6[..., None]) * (2.0 * _D3_K3 * diff_i),
        axis=-1,
    )
    de_dcn = pv.to_atoms(g_c6 * dc6_dcni)
    de_dcn_sum = pv.gather_i(de_dcn) + pv.gather_j(de_dcn)

    dsig_drb = -sig * (1.0 - sig) * (_D3_K1 * rcov_ij / (r_bohr * r_bohr))
    dcn_dr = ds_cn * sig + s_cn * dsig_drb / _BOHR_TO_ANGSTROM
    dcn_dr = do("where", in_cn, dcn_dr, 0.0)

    coeff = (dphi_dr + de_dcn_sum * dcn_dr) / r_safe
    coeff = do("where", in_disp, coeff, 0.0)
    return pv, e_atom, coeff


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
            layout="edges",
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
        c6_ref = np.array(
            c6_sub[:, :, :, :, 0].reshape(s, s, 25), dtype=np.float64
        )
        cn1_ref = np.array(
            c6_sub[:, :, :, :, 1].reshape(s, s, 25), dtype=np.float64
        )
        cn2_ref = np.array(
            c6_sub[:, :, :, :, 2].reshape(s, s, 25), dtype=np.float64
        )
        return {
            "rcov": np.array(self._d3_table["rcov"][idx], dtype=np.float64),
            "r2r4": np.array(self._d3_table["r2r4"][idx], dtype=np.float64),
            "r0ab": np.array(
                self._d3_table["r0ab"][np.ix_(idx, idx)], dtype=np.float64
            ),
            "c6_ref": c6_ref,
            "cn1_ref": cn1_ref,
            "cn2_ref": cn2_ref,
        }

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        raw = self._element_tables_numpy(elements)
        params: dict[str, Any] = {
            name: self._to_backend(val) for name, val in raw.items()
        }
        params.update(self._d3_scalar_params())
        self._param_cache[key] = params
        return params

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        _, e_atom, _ = _dftd3_terms(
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
        pv, e_atom, coeff = _dftd3_terms(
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
        )
        result: dict[str, Any] = {}
        if "energy" in want:
            result["energy"] = graph_sum(e_atom, system)
        if "energies" in want:
            result["energies"] = e_atom
        if "forces" in want:
            result["forces"] = pv.forces(coeff)
        if "stress" in want:
            virial = pv.virial(coeff, system)
            volume = graph_volume(system)[:, None, None]
            result["stress"] = virial / volume
        return result
