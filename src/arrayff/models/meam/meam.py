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

from arrayff.core.dispatch import active_indices, do, segment_sum
from arrayff.core.system import System, graph_sum, graph_volume
from arrayff.data import resolve_potential
from arrayff.io.meam_library import (
    MEAMElement,
    MEAMFile,
    read_library,
    read_meam_file,
)
from arrayff.models.base import Capabilities, Potential
from arrayff.models.meam._reference import (
    _LATTICE_SPECS,
    _NN2_TERMS,
    _alloy_shell_terms,
    _background_terms,
    _embedding_terms,
    _fcut_scalar,
    _g,
    _g_terms,
    _lattice_spec,
    _LatticeSpec,
    _nearest,
    _nearest_factor,
    _phi_pair_terms,
    _phi_terms,
    _psi_single_terms,
    _reference_density,
    _rose_terms,
    _screen_2nn,
    _shell_sums,
    _shell_terms,
)
from arrayff.models.meam._screening import (
    _CMAX,
    _CMIN,
    _build_edge_symmetry,
    _cutoff_terms,
    _ebound,
    _MEAMSymmetry,
    _numpy_triplet_r12,
    _prune_triplets,
    _screening,
    _screening_gradient,
    _screening_terms,
    _switch_terms,
    _switch_terms_compact,
    _take_triplets,
)
from arrayff.neighbors._manybody import build_triplets
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["MEAM"]

# Keep re-exported private helpers referenced for callers & internal tests.
_REEXPORTS = (
    _LATTICE_SPECS,
    _NN2_TERMS,
    _LatticeSpec,
    _alloy_shell_terms,
    _fcut_scalar,
    _g,
    _nearest_factor,
    _numpy_triplet_r12,
    _phi_terms,
    _psi_single_terms,
    _rose_terms,
    _screening,
    _shell_sums,
    _shell_terms,
    _switch_terms,
    _switch_terms_compact,
    _take_triplets,
)


def _scatter_unique_edges(values: Any, index: Any, count: int) -> Any:
    """Place ``values`` at unique indices ``index`` in a zero-filled array."""
    if type(values) is np.ndarray and type(index) is np.ndarray:
        out = np.zeros((count,) + values.shape[1:], dtype=values.dtype)
        out[index] = values
        return out
    return segment_sum(values, index, count)


def _phi_pair_half_or_full(
    r_a: Any,
    centre_a: Any,
    neighbour_a: Any,
    active: Any,
    sym: Any,
    params: dict[str, Any],
    reference: Any,
    choices: tuple[int, ...],
    derivatives: bool,
) -> tuple[Any, Any]:
    """Evaluate symmetric ``phi_{ab}(r)`` on half of active edges."""
    if (
        sym is not None
        and active is not None
        and type(r_a) is np.ndarray
        and type(active) is np.ndarray
        and type(sym.is_canon) is np.ndarray
    ):
        c_mask = sym.is_canon[active]
        c_pos = np.flatnonzero(c_mask)
        if int(c_pos.shape[0]) * 2 == int(active.shape[0]):
            phi_c, dphi_c = _phi_pair_terms(
                r_a[c_pos],
                centre_a[c_pos],
                neighbour_a[c_pos],
                params,
                reference,
                choices,
                derivatives,
            )
            full_e = int(sym.rev_edge.shape[0])
            edge_pos = np.full(full_e, -1, dtype=np.int64)
            edge_pos[active] = np.arange(active.shape[0], dtype=np.int64)
            rev_pos = edge_pos[sym.rev_edge[active[c_pos]]]
            if np.all(rev_pos >= 0):
                phi = np.empty_like(r_a)
                phi[c_pos] = phi_c
                phi[rev_pos] = phi_c
                if not derivatives:
                    return phi, None
                dphi = np.empty_like(r_a)
                dphi[c_pos] = dphi_c
                dphi[rev_pos] = dphi_c
                return phi, dphi
    return _phi_pair_terms(
        r_a, centre_a, neighbour_a, params, reference, choices, derivatives
    )


def _meam_terms(system, nbrs, params, rc, delr, choices, derivatives):
    """``(energies (N,), dE / d(edge vector) (E, 3), pair view)``."""
    species = system.species
    view = pair_view(system, nbrs.pairs)
    r = view.r
    count = int(r.shape[0])
    centre = view.gather_i(species)
    neighbour = view.gather_j(species)
    fc, dfc = _cutoff_terms(r, rc, delr, derivatives)
    screen, terms = _screening_terms(
        view, nbrs, species, params, derivatives, live=r < rc
    )
    weight = screen * fc
    n_atoms = view.n_atoms
    active = active_indices(weight > 0.0)
    if active is not None:
        if int(active.shape[0]) == 0:
            reference = _reference_density(params, choices)
            zeros_n = do("zeros", (n_atoms,), like=r)
            embedding, _ = _embedding_terms(
                zeros_n,
                reference[species],
                params["asub"][species],
                params["esub"][species],
                False,
                int(params.get("emb_lin_neg", 0)),
            )
            if not derivatives:
                return embedding, None, view
            return embedding, view.vectors * 0.0, view
        r_a = r[active]
        vec_a = view.vectors[active]
        src_a = view.centre[active]
        centre_a = centre[active]
        neighbour_a = neighbour[active]
        screen_a = screen[active]
        fc_a = fc[active]
        dfc_a = dfc[active] if dfc is not None else None
        weight_a = weight[active]
    else:
        r_a = r
        vec_a = view.vectors
        src_a = view.centre
        centre_a = centre
        neighbour_a = neighbour
        screen_a = screen
        fc_a = fc
        dfc_a = dfc
        weight_a = weight

    def _to_atoms(vals: Any) -> Any:
        if active is not None:
            return segment_sum(vals, src_a, n_atoms)
        return view.to_atoms(vals)

    def _gather_i(vals: Any) -> Any:
        if active is not None:
            return vals[src_a]
        return view.gather_i(vals)

    single_elem = int(params["re"].shape[0]) == 1
    if single_elem:
        re = params["re"][0]
        beta = params["beta"][0]
        rozero = params["rozero"][0]
    else:
        re = params["re"][neighbour_a]
        beta = params["beta"][neighbour_a]
        rozero = params["rozero"][neighbour_a]
    scaled = r_a / re - 1.0
    base = [
        rozero * do("exp", -beta[..., order] * scaled) for order in range(4)
    ]
    w = [value * weight_a for value in base]
    inv_r = 1.0 / r_a
    unit = vec_a * inv_r[:, None]
    ux, uy, uz = unit[:, 0], unit[:, 1], unit[:, 2]
    uxx, uyy, uzz = ux * ux, uy * uy, uz * uz
    uxy, uxz, uyz = ux * uy, ux * uz, uy * uz
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    ialloy = int(params.get("ialloy", 0))
    use_avg_t = params.get("has_alloy_pairs", False) and ialloy != 2
    t_nb = params["t"][neighbour_a] if use_avg_t else None
    scale_t_ang = use_avg_t and ialloy == 1
    if scale_t_ang:
        assert t_nb is not None
        w1_use = w1 * t_nb[:, 1]
        w2_use = w2 * t_nb[:, 2]
        w3_use = w3 * t_nb[:, 3]
    else:
        w1_use, w2_use, w3_use = w1, w2, w3
    # Pack all 20 angular-density channels (rho0:1, linear:3, tensor2:6,
    # tensor3:10) into one segment_sum; trace2 and linear3 follow algebraically
    # from ux^2 + uy^2 + uz^2 == 1.
    packed = do(
        "stack",
        [
            w0,
            w1_use * ux,
            w1_use * uy,
            w1_use * uz,
            w2_use * uxx,
            w2_use * uyy,
            w2_use * uzz,
            w2_use * uxy,
            w2_use * uxz,
            w2_use * uyz,
            w3_use * (uxx * ux),
            w3_use * (uyy * uy),
            w3_use * (uzz * uz),
            w3_use * (uxx * uy),
            w3_use * (uxx * uz),
            w3_use * (ux * uyy),
            w3_use * (uyy * uz),
            w3_use * (ux * uzz),
            w3_use * (uy * uzz),
            w3_use * (uxy * uz),
        ],
        axis=-1,
    )
    moments = _to_atoms(packed)
    rho0 = moments[:, 0]
    linear = moments[:, 1:4]
    tensor2 = moments[:, 4:10]
    tensor3 = moments[:, 10:20]
    trace2 = tensor2[:, 0] + tensor2[:, 1] + tensor2[:, 2]
    linear3 = do(
        "stack",
        [
            tensor3[:, 0] + tensor3[:, 5] + tensor3[:, 7],
            tensor3[:, 3] + tensor3[:, 1] + tensor3[:, 8],
            tensor3[:, 4] + tensor3[:, 6] + tensor3[:, 2],
        ],
        axis=-1,
    )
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

    if use_avg_t:
        assert t_nb is not None
        occupied = rho0 > 0.0
        safe_r0 = do("where", occupied, rho0, rho0 * 0.0 + 1.0)
        if ialloy == 0:
            t_num = _to_atoms(w0[:, None] * t_nb)
            t_eff = do(
                "where",
                occupied[:, None],
                t_num / safe_r0[:, None],
                params["t"][species],
            )
            t_den_1 = None
        else:
            # ialloy == 1 (LAMMPS): angular moments carry t_j, and
            # t_eff = sum(t_j w0) / sum(t_j^2 w0).
            t_num_1 = _to_atoms(w0[:, None] * t_nb)
            t_den_1 = _to_atoms(w0[:, None] * (t_nb * t_nb))
            nonzero_d = t_den_1 > 1e-30
            safe_d = do("where", nonzero_d, t_den_1, t_den_1 * 0.0 + 1.0)
            t_eff = do("where", nonzero_d, t_num_1 / safe_d, t_num_1 * 0.0)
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
    reference = _reference_density(params, choices)
    embedding, slope = _embedding_terms(
        background,
        reference[species],
        params["asub"][species],
        params["esub"][species],
        derivatives,
        int(params.get("emb_lin_neg", 0)),
    )
    sym = nbrs.extras if isinstance(nbrs.extras, _MEAMSymmetry) else None
    phi, dphi = _phi_pair_half_or_full(
        r_a,
        centre_a,
        neighbour_a,
        active,
        sym,
        params,
        reference,
        choices,
        derivatives,
    )
    energies = embedding + _to_atoms(0.5 * phi * weight_a)
    if not derivatives:
        return energies, None, view

    f0 = _gather_i(slope * d0)
    f1 = _gather_i(slope * dl[0])
    f2 = _gather_i(slope * dl[1])
    f3 = _gather_i(slope * dl[2])

    # Extra chain-rule term through t_eff(w0) when ialloy == 0 or 1.
    if use_avg_t:
        assert occupied is not None and safe_r0 is not None and t_nb is not None
        gamma = (
            t_eff[:, 1] * rho1 + t_eff[:, 2] * rho2 + t_eff[:, 3] * rho3
        ) / (safe_r0 * safe_r0)
        _, dg = _g_terms(gamma, params["ibar"][species], choices, True)
        pref_t = do("where", occupied, slope * dg / safe_r0, rho0 * 0.0)
        pref_edge = _gather_i(pref_t)
        r_list = [_gather_i(rho1), _gather_i(rho2), _gather_i(rho3)]
        t_i = _gather_i(t_eff)
        if ialloy == 0:
            inv_r0_e = _gather_i(
                do("where", occupied, 1.0 / safe_r0, rho0 * 0.0)
            )
            dt_w0 = (t_nb - t_i) * inv_r0_e[:, None]
        else:
            assert t_den_1 is not None
            d_edge = _gather_i(t_den_1)
            nz = d_edge > 1e-30
            sd = do("where", nz, d_edge, d_edge * 0.0 + 1.0)
            dt_w0 = do(
                "where", nz, t_nb * (1.0 - t_i * t_nb) / sd, t_nb * 0.0
            )
        for k_ord in range(3):
            f0 = f0 + pref_edge * r_list[k_ord] * dt_w0[:, k_ord + 1]

    a = _gather_i(linear)
    b_sym = _gather_i(tensor2)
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
    c_sym = _gather_i(tensor3)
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
    d = _gather_i(linear3)
    trace = _gather_i(trace2)
    au = do("sum", a * unit, axis=-1)
    ubu = do("sum", bu * unit, axis=-1)
    ucuu = do("sum", cuu * unit, axis=-1)
    du = do("sum", d * unit, axis=-1)
    g_w1 = 2.0 * f1 * au
    g_w2 = f2 * (2.0 * ubu - 2.0 * trace / 3.0)
    g_w3 = f3 * (2.0 * ucuu - 1.2 * du)
    if scale_t_ang:
        assert t_nb is not None
        g_w1 = g_w1 * t_nb[:, 1]
        g_w2 = g_w2 * t_nb[:, 2]
        g_w3 = g_w3 * t_nb[:, 3]
    g_w = [f0, g_w1, g_w2, g_w3]
    g_unit = (
        (2.0 * f1 * w1_use)[:, None] * a
        + (4.0 * f2 * w2_use)[:, None] * bu
        + (f3 * w3_use)[:, None] * (6.0 * cuu - 1.2 * d)
    )
    g_weight = 0.5 * phi
    g_r = 0.5 * dphi * weight_a
    for order in range(4):
        g_weight = g_weight + g_w[order] * base[order]
        g_r = g_r - g_w[order] * beta[..., order] / re * w[order]
    assert dfc_a is not None
    g_r = g_r + g_weight * screen_a * dfc_a
    along = do("sum", g_unit * unit, axis=-1)
    gradient_a = (
        g_r[:, None] * unit + (g_unit - along[:, None] * unit) * inv_r[:, None]
    )
    if active is not None:
        gradient = _scatter_unique_edges(gradient_a, active, count)
        g_screen = _scatter_unique_edges(g_weight * fc_a, active, count)
    else:
        gradient = gradient_a
        g_screen = g_weight * fc_a
    if terms is not None:
        gradient = gradient + _screening_gradient(
            g_screen, screen, terms, count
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
        batched=True,
    )

    def __init__(
        self,
        library: str | pathlib.Path | Mapping[str, MEAMElement],
        meam: str | pathlib.Path | MEAMFile | None = None,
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
        if isinstance(library, Mapping):
            self.library = dict(library)
        else:
            self.library = read_library(
                resolve_potential(library, self.data_subdir)
            )
        self.file: MEAMFile
        if isinstance(meam, MEAMFile):
            self.file = meam
        else:
            meam_path = (
                None
                if meam is None
                else resolve_potential(meam, self.data_subdir)
            )
            self.file = read_meam_file(meam_path)
        if int(self.file.erose_form) not in (0, 1, 2):
            raise NotImplementedError(
                f"MEAM erose_form={self.file.erose_form} is not implemented "
                "(supported: 0, 1, 2)"
            )
        if int(self.file.mix_ref_t) != 0:
            raise NotImplementedError(
                f"MEAM mix_ref_t={self.file.mix_ref_t} is not implemented"
            )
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
        if (lo, hi, s3) in table:
            return float(table[(lo, hi, s3)])
        if (hi, lo, s3) in table:
            return float(table[(hi, lo, s3)])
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
        if np.any(cmax <= cmin):
            raise ValueError("MEAM Cmax must exceed Cmin")

        re_arr = np.array(
            [
                float(self._lookup_pair(self.file.re, s, s, _nearest(e)))
                for s, e in zip(slots, found, strict=True)
            ]
        )
        ec_arr = np.array(
            [
                float(self._lookup_pair(self.file.ec, s, s, e.esub))
                for s, e in zip(slots, found, strict=True)
            ]
        )
        alpha_arr = np.array(
            [
                float(self._lookup_pair(self.file.alpha_pair, s, s, e.alpha))
                for s, e in zip(slots, found, strict=True)
            ]
        )
        rozero_arr = np.array(
            [
                float(self.file.rho0.get(s, e.rozero))
                for s, e in zip(slots, found, strict=True)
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
        pair_is_l12 = np.zeros((size, size), dtype=np.int64)
        pair_l12_maj = np.zeros((size, size), dtype=np.int64)
        pair_l12_min = np.zeros((size, size), dtype=np.int64)
        pair_zbl = np.ones((size, size), dtype=np.int64)
        any_pair_nn2 = bool(np.any(nn2_self > 0))
        any_pair_l12 = False

        for a in range(size):
            for b in range(size):
                sa, sb = slots[a], slots[b]
                pair_zbl[a, b] = int(
                    self._lookup_pair(self.file.zbl, sa, sb, 1)
                )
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
                default_lat = (
                    found[a].lattice if sa <= sb else found[b].lattice
                )
                lat_ab = str(
                    self._lookup_pair(self.file.lattce, sa, sb, default_lat)
                )
                sp = _lattice_spec(lat_ab)
                is_l12 = lat_ab == "l12"
                if is_l12:
                    any_pair_l12 = True
                    if (sa, sb) in self.file.lattce:
                        maj, min_s = a, b
                    elif (sb, sa) in self.file.lattce:
                        maj, min_s = b, a
                    else:
                        maj, min_s = (a, b) if sa <= sb else (b, a)
                    pair_is_l12[a, b] = 1
                    pair_l12_maj[a, b] = maj
                    pair_l12_min[a, b] = min_s
                    ec_base = 0.75 * ec_arr[maj] + 0.25 * ec_arr[min_s]
                else:
                    maj, min_s = a, b
                    ec_base = 0.5 * (ec_arr[a] + ec_arr[b])
                delta_ab = float(
                    self._lookup_pair(self.file.delta, sa, sb, 0.0)
                )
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
                        self.file.ec, sa, sb, ec_base - delta_ab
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
                    if is_l12:
                        # In L1_2 (A3B), 2NN A-A is screened by 2 A + 2 B;
                        # 2NN B-B is screened by 4 A.
                        s_aaa = _screen_2nn(
                            1.0,
                            1,
                            float(cmin[maj, maj, maj]),
                            float(cmax[maj, maj, maj]),
                        )
                        s_aab = _screen_2nn(
                            1.0,
                            1,
                            float(cmin[maj, maj, min_s]),
                            float(cmax[maj, maj, min_s]),
                        )
                        pair_s2_a[a, b] = (s_aaa * s_aaa) * (s_aab * s_aab)
                        pair_s2_b[a, b] = _screen_2nn(
                            1.0,
                            4,
                            float(cmin[min_s, min_s, maj]),
                            float(cmax[min_s, min_s, maj]),
                        )
                    else:
                        # In B1/B2/dia, 2NN of a is a screened by b, and 2NN
                        # of b is b screened by a.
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
            "z_elem": np.array(
                [float(e.atomic_number) for e in found], dtype=float
            ),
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
        params["pair_is_l12"] = self._to_backend(pair_is_l12)
        params["pair_l12_maj"] = self._to_backend(pair_l12_maj)
        params["pair_l12_min"] = self._to_backend(pair_l12_min)
        params["pair_zbl"] = self._to_backend(pair_zbl)
        params["has_zbl"] = bool(np.any(pair_zbl != 0))
        params["zero_angular_ref"] = bool(np.all(sums == 0.0))
        params["has_nn2"] = any_pair_nn2
        params["has_alloy_pairs"] = size > 1
        params["has_l12_pairs"] = any_pair_l12
        params["erose_form"] = int(self.file.erose_form)
        params["emb_lin_neg"] = int(self.file.emb_lin_neg)
        params["bkgd_dyn"] = int(self.file.bkgd_dyn)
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

    def clear_neighbor_cache(self) -> None:
        super().clear_neighbor_cache()
        self._triplets_for = None
        self._extended = None

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        super().clear_cache(keep_compiled=keep_compiled)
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
        sym = _build_edge_symmetry(pairs)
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
            triplets,
            np.asarray(view.vectors),
            self.rc,
            bound,
            margin,
            is_canon=None if sym is None else sym.is_canon,
        )
        return dc.replace(
            nbrs,
            triplets=triplets.to_backend(self.backend, self.device),
            extras=None
            if sym is None
            else sym.to_backend(self.backend, self.device),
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
                    virial = do(
                        "matmul", do("transpose", view.vectors), gradient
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
