"""Spectral Neighbor Analysis Potential (SNAP and Quadratic SNAP).

Matches LAMMPS ``pair_style snap``, including linear SNAP, quadratic SNAP
(``quadraticflag=1``) and explicit multi-element chemistry (``chemflag=1``,
``bnormflag=1``, ``wselfallflag=1``, ``bzeroflag=1``).
"""

from __future__ import annotations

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
from arrayff.io.snap import SNAPParameters, read_snap
from arrayff.models.base import Capabilities, Potential
from arrayff.models.snap.bispectrum import (
    _uarray_forward,
    bispectrum_and_adjoint,
    bispectrum_zero,
    build_cg_tables,
    uarray_and_backward,
)
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["SNAP"]


def _resolve_snap_paths(
    coeff: str | pathlib.Path,
    param: str | pathlib.Path | None,
    subdir: str,
) -> tuple[pathlib.Path, pathlib.Path]:
    c_str = str(coeff)
    if param is None:
        if c_str.endswith(".snapcoeff"):
            p_guess = c_str[: -len(".snapcoeff")] + ".snapparam"
            c_path = resolve_potential(c_str, subdir)
            p_path = resolve_potential(p_guess, subdir)
            return c_path, p_path
        if c_str.endswith(".snap"):
            stem = c_str[: -len(".snap")]
            c_path = resolve_potential(stem + ".snapcoeff", subdir)
            p_path = resolve_potential(stem + ".snapparam", subdir)
            return c_path, p_path
        c_path = resolve_potential(c_str + ".snapcoeff", subdir)
        p_path = resolve_potential(c_str + ".snapparam", subdir)
        return c_path, p_path
    return resolve_potential(coeff, subdir), resolve_potential(param, subdir)


def _active_indices(mask: Any) -> np.ndarray | None:
    """Return active edge indices on eager NumPy; ``None`` under tracing."""
    if type(mask) is np.ndarray:
        return np.flatnonzero(mask)
    return None


class SNAP(Potential[dict[str, Any]]):
    """Linear and Quadratic SNAP potential matching LAMMPS ``pair_style snap``.

    Parameters
    ----------
    coeff:
        Path or bundled name of a ``.snapcoeff`` file (or bare stem such as
        ``"Cu_Zuo_JPCA2020"`` when ``param=None``), or a
        :class:`~arrayff.io.snap.SNAPParameters` instance.
    param:
        Optional path or bundled name of the matching ``.snapparam`` file.
    """

    name = "snap"
    data_subdir: ClassVar[str] = "snap"
    default_layout = "edges"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
    )

    def __init__(
        self,
        coeff: str | pathlib.Path | SNAPParameters = "Cu_Zuo_JPCA2020",
        param: str | pathlib.Path | None = None,
        *,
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
        if isinstance(coeff, SNAPParameters):
            self.parameters = coeff
        else:
            c_path, p_path = _resolve_snap_paths(coeff, param, self.data_subdir)
            self.parameters = read_snap(c_path, p_path)
        self._idxb, self._cg_np, self._rootpq_np = build_cg_tables(
            self.parameters.twojmax, self.parameters.diagonalstyle
        )
        n_ch = len(self.parameters.elements) if self.parameters.chemflag else 1
        self._bzero_np = (
            bispectrum_zero(
                self.parameters.twojmax,
                self.parameters.diagonalstyle,
                self.parameters.bnormflag,
                self.parameters.wself,
                self.parameters.chemflag,
                self.parameters.wselfallflag,
                n_ch,
            )
            if self.parameters.bzeroflag
            else None
        )
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        super().__init__(
            self.parameters.max_cutoff(),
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

    def _slot_of(self, z: int) -> int:
        mapped = int(self._map_elements(np.array([z]))[0])
        sym = chemical_symbols[mapped]
        for i, el in enumerate(self.parameters.elements):
            if el.symbol == sym:
                return i
        raise KeyError(
            f"Element {sym!r} (Z={z}) is not in SNAP elements "
            f"{self.parameters.symbols}"
        )

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        slots = [self._slot_of(z) for z in key]
        p = self.parameters
        elems = [p.elements[s] for s in slots]
        radelem = np.array([e.radelem for e in elems], dtype=float)
        weight = np.array([e.weight for e in elems], dtype=float)
        beta0 = np.array([e.beta0 for e in elems], dtype=float)
        beta = np.stack([e.beta for e in elems], axis=0)
        alpha = (
            np.stack([e.alpha for e in elems], axis=0)  # type: ignore[arg-type]
            if p.quadraticflag
            else None
        )
        # In chemflag=1, channel index matches the element's slot in the file.
        chan_map = np.array(
            slots if p.chemflag else [0] * len(slots), dtype=np.int64
        )
        cg_b = {k: self._to_backend(v) for k, v in self._cg_np.items()}
        rootpq_b = [
            tuple(self._to_backend(a) for a in step) for step in self._rootpq_np
        ]
        bzero_b = None
        if self._bzero_np is not None:
            if p.chemflag:
                bzero_b = self._to_backend(self._bzero_np[slots])
            else:
                bzero_b = self._to_backend(self._bzero_np)
        out: dict[str, Any] = {
            "radelem": self._to_backend(radelem),
            "weight": self._to_backend(weight),
            "beta0": self._to_backend(beta0),
            "beta": self._to_backend(beta),
            "alpha": None if alpha is None else self._to_backend(alpha),
            "chan_map": self._to_backend(chan_map),
            "n_channels": len(p.elements) if p.chemflag else 1,
            "cg": cg_b,
            "rootpq": rootpq_b,
            "bzero": bzero_b,
        }
        self._param_cache[key] = out
        return out

    def _snap_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        *,
        with_derivatives: bool,
        with_stress: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Compute bispectrum, energies and optional forces & virial."""
        from arrayff.neighbors._table import NeighborEdgeList

        p = self.parameters
        species = system.species
        view = pair_view(system, nbrs.pairs)
        n_atoms = int(system.positions.shape[0])
        assert isinstance(nbrs.pairs, NeighborEdgeList)
        src = nbrs.pairs.source
        tgt = nbrs.pairs.target
        si = species[src]
        sj = species[tgt]

        rcut_ij = p.rcutfac * (params["radelem"][si] + params["radelem"][sj])
        inside = view.valid(do("logical_and", view.r < rcut_ij, view.r > 0.0))
        active = _active_indices(inside)
        if active is not None:
            src = src[active]
            tgt = tgt[active]
            si = si[active]
            sj = sj[active]
            rcut_ij = rcut_ij[active]
            r_safe = view.r[active]
            vec = view.vectors[active]
            inside = inside[active]
        else:
            r_safe = do("where", inside, view.r, rcut_ij)
            vec = view.vectors
        inv_r = 1.0 / r_safe

        # Radial switch function
        denom_r = rcut_ij - p.rmin0
        if p.switchflag:
            arg_s = math.pi * (r_safe - p.rmin0) / denom_r
            fc = do("where", inside, 0.5 * (do("cos", arg_s) + 1.0), 0.0)
            dfc = (
                do(
                    "where",
                    inside,
                    -0.5 * (math.pi / denom_r) * do("sin", arg_s),
                    0.0,
                )
                if with_derivatives
                else None
            )
        else:
            fc = do("where", inside, r_safe * 0.0 + 1.0, 0.0)
            dfc = r_safe * 0.0 if with_derivatives else None

        wj = params["weight"][sj]
        w_edge = wj * fc

        # 4D hyperspherical coordinates (a_r, a_i, b_r, b_i)
        theta0_fac = (p.rfac0 * math.pi) / denom_r
        theta0 = (r_safe - p.rmin0) * theta0_fac
        cos_t0 = do("cos", theta0)
        sin_t0 = do("sin", theta0)
        sin_over_r = sin_t0 * inv_r

        x, y, z = vec[:, 0], vec[:, 1], vec[:, 2]
        a_r = cos_t0
        a_i = -z * sin_over_r
        b_r = y * sin_over_r
        b_i = -x * sin_over_r

        u_r_edges, u_i_edges = _uarray_forward(
            a_r, a_i, b_r, b_i, params["rootpq"]
        )

        # Accumulate U_tot per atom and chemical channel
        n_ch = int(params["n_channels"])
        twojmax = p.twojmax
        chan_atom = params["chan_map"][species]
        chan_edge = params["chan_map"][sj]

        utot_r: list[list[Any]] = []
        utot_i: list[list[Any]] = []
        for ch in range(n_ch):
            if p.chemflag:
                mask_e = do("where", chan_edge == ch, w_edge, w_edge * 0.0)
                if p.wselfallflag:
                    self_w = do("ones", (n_atoms,), like=r_safe) * p.wself
                else:
                    self_w = do(
                        "where",
                        chan_atom == ch,
                        do("ones", (n_atoms,), like=r_safe) * p.wself,
                        do("zeros", (n_atoms,), like=r_safe),
                    )
            else:
                mask_e = w_edge
                self_w = do("ones", (n_atoms,), like=r_safe) * p.wself

            ch_r: list[Any] = []
            ch_i: list[Any] = []
            for twoj in range(twojmax + 1):
                eye = do("eye", twoj + 1, like=r_safe)
                sr = segment_sum(
                    mask_e[:, None, None] * u_r_edges[twoj], src, n_atoms
                )
                si_acc = segment_sum(
                    mask_e[:, None, None] * u_i_edges[twoj], src, n_atoms
                )
                ch_r.append(sr + self_w[:, None, None] * eye[None, :, :])
                ch_i.append(si_acc)
            utot_r.append(ch_r)
            utot_i.append(ch_i)

        # Bispectrum B (N, n_features) computed once; cache Z for adjoint.
        b_mat, z_cache, _ = bispectrum_and_adjoint(
            utot_r,
            utot_i,
            self._idxb,
            params["cg"],
            p.bnormflag,
            params["bzero"],
            species,
            p.chemflag,
            g_b=None,
            keep_cache=with_derivatives,
        )

        beta0 = params["beta0"][species]
        beta = params["beta"][species]  # (N, F)
        energies = beta0 + do("sum", beta * b_mat, axis=-1)
        if p.quadraticflag and params["alpha"] is not None:
            alpha = params["alpha"][species]  # (N, F, F)
            ab = do("einsum", "nfk,nk->nf", alpha, b_mat)
            energies = energies + 0.5 * do("sum", b_mat * ab, axis=-1)
            g_b = beta + ab
        else:
            g_b = beta

        if not with_derivatives:
            return energies, b_mat, None, None, view

        # Adjoint through bispectrum -> Y[ch][twoj] = dE / dU_tot
        from arrayff.models.snap.bispectrum import bispectrum_backward

        assert z_cache is not None
        y_r, y_i = bispectrum_backward(
            utot_r, utot_i, z_cache, params["cg"], g_b
        )

        # Gather per-edge cotangents Y_{i, chan(j)} and accumulate dE / dw_edge.
        y_edge_r: list[Any] = []
        y_edge_i: list[Any] = []
        g_w = r_safe * 0.0
        for twoj in range(twojmax + 1):
            if p.chemflag:
                yr_stack = do(
                    "stack", [y_r[c][twoj] for c in range(n_ch)], axis=0
                )
                yi_stack = do(
                    "stack", [y_i[c][twoj] for c in range(n_ch)], axis=0
                )
                yr_e = yr_stack[chan_edge, src]
                yi_e = yi_stack[chan_edge, src]
            else:
                yr_e = y_r[0][twoj][src]
                yi_e = y_i[0][twoj][src]
            g_w = g_w + do(
                "sum",
                yr_e * u_r_edges[twoj] + yi_e * u_i_edges[twoj],
                axis=(1, 2),
            )
            y_edge_r.append(w_edge[:, None, None] * yr_e)
            y_edge_i.append(w_edge[:, None, None] * yi_e)

        g_ar, g_ai, g_br, g_bi = uarray_and_backward(
            a_r,
            a_i,
            b_r,
            b_i,
            u_r_edges,
            u_i_edges,
            y_edge_r,
            y_edge_i,
            params["rootpq"],
        )

        # Chain rule from (w_edge, a_r, a_i, b_r, b_i) to vec = (x, y, z):
        #   a_r = cos(t0)
        #   a_i = -z * sin(t0)/r, b_r = y * sin(t0)/r, b_i = -x * sin(t0)/r
        # Let s = sin(t0)/r, ds/dr = (cos(t0)*theta0_fac - s)/r
        ds_dr = (cos_t0 * theta0_fac - sin_over_r) * inv_r
        assert dfc is not None
        dE_dr = (
            g_w * wj * dfc
            + g_ar * (-sin_t0 * theta0_fac)
            + (-g_ai * z + g_br * y - g_bi * x) * ds_dr
        )
        gx = -g_bi * sin_over_r + dE_dr * x * inv_r
        gy = g_br * sin_over_r + dE_dr * y * inv_r
        gz = -g_ai * sin_over_r + dE_dr * z * inv_r
        g_vec = do("stack", [gx, gy, gz], axis=-1)
        g_vec = do("where", inside[:, None], g_vec, 0.0)

        forces = segment_sum(g_vec, src, n_atoms) - segment_sum(
            g_vec, tgt, n_atoms
        )
        virial_atom = None
        if with_stress:
            virial_atom = segment_sum(
                vec[:, :, None] * g_vec[:, None, :], src, n_atoms
            )
        return energies, b_mat, forces, virial_atom, view

    def bispectrum(self, atoms: Atoms) -> np.ndarray:
        """Return per-atom SNAP bispectrum descriptors ``(N, n_features)``."""
        from arrayff.core.dispatch import to_numpy

        system, nbrs, params = self._context(atoms)
        _, b_mat, _, _, _ = self._snap_terms(
            system, nbrs, params, with_derivatives=False
        )
        return np.asarray(to_numpy(b_mat), dtype=float)

    def per_atom_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        energies, _, _, _, _ = self._snap_terms(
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
        energies, _, forces, virial_atom, _ = self._snap_terms(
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
            out["forces"] = forces
        if "stress" in want:
            virial = graph_sum(virial_atom, system)
            out["stress"] = virial / graph_volume(system)[:, None, None]
        return out
