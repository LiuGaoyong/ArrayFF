"""Closed-form (ridge regression) fitting of UF2 / UF3 coefficients.

Energy, forces and stress of a UF3 model are linear in its spline
coefficients, so a data set gives a linear system::

    X_energy  c = E          (one row per structure)
    X_forces  c = F          (3 rows per atom)
    X_stress  c = sigma      (6 Voigt rows per periodic structure)

:func:`design_matrix` builds these feature blocks from the basis values
(no automatic differentiation needed) and :func:`ridge_fit` solves the
weighted, regularised least-squares problem and returns a fitted model.

Free coefficients exclude the ``trailing_trim`` last basis functions of every
axis (they stay zero, which makes the potential vanish smoothly at its
cutoffs).  In three-body tables whose two neighbours are the same element
the coefficients ``(a, b, c)`` and ``(b, a, c)`` are one parameter.
"""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.bspline import bspline_basis, clamped_knots
from arrayff.io.uf3 import UF3Parameters
from arrayff.models.uf.uf3 import UF2, UF3
from arrayff.neighbors.pairs import pair_view

__all__ = ["DesignMatrix", "design_matrix", "ridge_fit", "template"]

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def template(
    elements: Sequence[str],
    r_min: float,
    r_cut: float,
    n_intervals: int,
    *,
    r_cut_3b: float | None = None,
    n_intervals_3b: int | None = None,
) -> UF3Parameters:
    """Zero-coefficient UF3 parameters on uniform clamped knots.

    The three-body ``jk`` axis spans ``[r_min, 2 r_cut_3b]`` with twice the
    intervals (the LAMMPS convention ``R_jk = 2 R_ij = 2 R_ik``).
    """
    elements = tuple(elements)
    knots2 = clamped_knots(r_min, r_cut, n_intervals)
    twobody = {}
    for a, first in enumerate(elements):
        for second in elements[a:]:
            twobody[(first, second)] = (knots2, np.zeros(len(knots2) - 4))
    threebody = {}
    if r_cut_3b is not None:
        n3 = n_intervals_3b or n_intervals
        k_short = clamped_knots(r_min, r_cut_3b, n3)
        k_long = clamped_knots(r_min, 2.0 * r_cut_3b, 2 * n3)
        shape = (len(k_short) - 4, len(k_short) - 4, len(k_long) - 4)
        for centre in elements:
            for a, j in enumerate(elements):
                for k in elements[a:]:
                    threebody[(centre, j, k)] = (
                        (k_short, k_short, k_long),
                        np.zeros(shape),
                    )
    return UF3Parameters(elements, twobody, threebody)


@dc.dataclass
class DesignMatrix:
    """Feature blocks of a data set and the column bookkeeping."""

    energy: np.ndarray  # (B, P)
    forces: np.ndarray | None  # (3 N_total, P)
    stress: np.ndarray | None  # (6 B_periodic, P)
    n_atoms: np.ndarray  # (B,)
    columns: list[tuple]  # what every column is


class _Columns:
    """Map ``(table, row, index...)`` to a column number."""

    def __init__(self, model: UF3, fit_onebody: bool) -> None:
        p = model.potential_params
        trim = p.trailing_trim
        labels: list[tuple] = []
        self.onebody = {}
        if fit_onebody:
            for symbol in p.elements:
                self.onebody[symbol] = len(labels)
                labels.append(("onebody", symbol))
        self.pair = []
        for key in model.pair_keys:
            n_free = len(p.twobody[key][1]) - trim
            table = np.full(model.pair_coeff.shape[1], -1, dtype=np.int64)
            for n in range(max(n_free, 0)):
                table[n] = len(labels)
                labels.append(("2b", key, n))
            self.pair.append(table)
        self.pair.append(np.full(model.pair_coeff.shape[1], -1, np.int64))
        self.triple = []
        if model.triple_coeff is not None:
            for key in model.triple_keys:
                coeff = p.threebody[key][1]
                free = [n - trim for n in coeff.shape]
                table = np.full(
                    model.triple_coeff.shape[1:], -1, dtype=np.int64
                )
                symmetric = key[1] == key[2]
                for a in range(max(free[0], 0)):
                    for b in range(max(free[1], 0)):
                        if symmetric and b < a:
                            continue
                        for c in range(max(free[2], 0)):
                            table[a, b, c] = len(labels)
                            if symmetric:
                                table[b, a, c] = len(labels)
                            labels.append(("3b", key, a, b, c))
                self.triple.append(table)
        if model.triple_coeff is not None:
            self.triple.append(
                np.full(model.triple_coeff.shape[1:], -1, dtype=np.int64)
            )
        self.labels = labels

    @property
    def size(self) -> int:
        return len(self.labels)


def _scatter(target: np.ndarray, rows: Any, cols: Any, values: Any) -> None:
    rows, cols, values = np.broadcast_arrays(rows, cols, values)
    keep = cols >= 0
    np.add.at(target, (rows[keep], cols[keep]), values[keep])


def _structure(
    model: UF3,
    columns: _Columns,
    atoms: Atoms,
    want_forces: bool,
    want_stress: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    system, nbrs, params = model._context(atoms)
    n = system.n_atoms
    size = columns.size
    energy = np.zeros((1, size))
    forces = np.zeros((3 * n, size)) if want_forces else None
    virial = np.zeros((9, size)) if want_stress else None

    species = np.asarray(system.species)
    for symbol in model._map_symbols(np.asarray(atoms.numbers)):
        if symbol in columns.onebody:
            energy[0, columns.onebody[symbol]] += 1.0

    # -- two-body: E = sum over directed pairs of V(r) ------------------------
    view = pair_view(system, nbrs.pairs)
    vectors = np.asarray(view.vectors).reshape(-1, 3)
    r = np.asarray(view.r).reshape(-1)
    if view.padded:
        valid = np.asarray(view.mask).reshape(-1)
        centre = np.repeat(np.arange(n), np.asarray(view.r).shape[1])
        neighbour = np.asarray(view.neighbour).reshape(-1)
    else:
        valid = np.ones(len(r), dtype=bool)
        centre = np.asarray(view.centre)
        neighbour = np.asarray(view.neighbour)
    keep = valid & (r > 0.0)
    r, vectors = r[keep], vectors[keep]
    centre, neighbour = centre[keep], neighbour[keep]
    rows = np.asarray(params["pair_row"])[species[centre], species[neighbour]]
    first, basis, slope = bspline_basis(
        r, model.pair_table, rows, with_derivative=True
    )
    pair_tables = np.stack(columns.pair)
    cols = pair_tables[rows[:, None], first[:, None] + np.arange(4)]
    _scatter(energy, 0, cols, basis)
    if want_forces or want_stress:
        grad = slope[:, :, None] * (vectors / r[:, None])[:, None, :]
        if want_forces:
            assert forces is not None
            for axis in range(3):
                _scatter(
                    forces, 3 * centre[:, None] + axis, cols, grad[..., axis]
                )
                _scatter(
                    forces,
                    3 * neighbour[:, None] + axis,
                    cols,
                    -grad[..., axis],
                )
        if want_stress:
            assert virial is not None
            for p_, (a, b) in enumerate(_VOIGT):
                _scatter(
                    virial,
                    p_,
                    cols,
                    vectors[:, None, a] * grad[..., b],
                )

    # -- three-body ------------------------------------------------------------
    if model._threebody_active(nbrs):
        t = nbrs.triplets
        mask = np.ones(len(t), bool) if t.mask is None else np.asarray(t.mask)
        all_vectors = np.asarray(view.vectors).reshape(-1, 3)
        e1 = np.asarray(t.edge_first)[mask]
        e2 = np.asarray(t.edge_second)[mask]
        tc = np.asarray(t.center)[mask]
        tj = np.asarray(t.first)[mask]
        tk = np.asarray(t.second)[mask]
        d_ij, d_ik = all_vectors[e1], all_vectors[e2]
        d_jk = d_ik - d_ij
        r_ij = np.linalg.norm(d_ij, axis=1)
        r_ik = np.linalg.norm(d_ik, axis=1)
        r_jk = np.linalg.norm(d_jk, axis=1)
        si, sj, sk = species[tc], species[tj], species[tk]
        trow = np.asarray(params["triple_row"])[si, sj, sk]
        swap = np.asarray(params["triple_swap"])[si, sj, sk]
        x1 = np.where(swap, r_ik, r_ij)
        x2 = np.where(swap, r_ij, r_ik)
        tables = model.triple_tables
        assert tables is not None
        f1, b1, s1 = bspline_basis(x1, tables[0], trow, with_derivative=True)
        f2, b2, s2 = bspline_basis(x2, tables[1], trow, with_derivative=True)
        f3, b3, s3 = bspline_basis(r_jk, tables[2], trow, with_derivative=True)
        four = np.arange(4)
        triple_tables = np.stack(columns.triple)
        cols = triple_tables[
            trow[:, None, None, None],
            (f1[:, None] + four)[:, :, None, None],
            (f2[:, None] + four)[:, None, :, None],
            (f3[:, None] + four)[:, None, None, :],
        ].reshape(len(trow), 64)
        value = np.einsum("ta,tb,tc->tabc", b1, b2, b3).reshape(-1, 64)
        _scatter(energy, 0, cols, value)
        if want_forces or want_stress:
            g1 = np.einsum("ta,tb,tc->tabc", s1, b2, b3).reshape(-1, 64)
            g2 = np.einsum("ta,tb,tc->tabc", b1, s2, b3).reshape(-1, 64)
            g3 = np.einsum("ta,tb,tc->tabc", b1, b2, s3).reshape(-1, 64)
            g_ij = np.where(swap[:, None], g2, g1)
            g_ik = np.where(swap[:, None], g1, g2)
            u_ij = (d_ij / r_ij[:, None])[:, None, :]
            u_ik = (d_ik / r_ik[:, None])[:, None, :]
            u_jk = (d_jk / r_jk[:, None])[:, None, :]
            grad_ij = g_ij[..., None] * u_ij - g3[..., None] * u_jk
            grad_ik = g_ik[..., None] * u_ik + g3[..., None] * u_jk
            if want_forces:
                assert forces is not None
                for axis in range(3):
                    _scatter(
                        forces,
                        3 * tc[:, None] + axis,
                        cols,
                        grad_ij[..., axis] + grad_ik[..., axis],
                    )
                    _scatter(
                        forces,
                        3 * tj[:, None] + axis,
                        cols,
                        -grad_ij[..., axis],
                    )
                    _scatter(
                        forces,
                        3 * tk[:, None] + axis,
                        cols,
                        -grad_ik[..., axis],
                    )
            if want_stress:
                assert virial is not None
                for p_, (a, b) in enumerate(_VOIGT):
                    _scatter(
                        virial,
                        p_,
                        cols,
                        d_ij[:, None, a] * grad_ij[..., b]
                        + d_ik[:, None, a] * grad_ik[..., b],
                    )
    stress = None
    if want_stress:
        assert virial is not None
        stress = virial[:6] / atoms.get_volume()
    return energy, forces, stress


def design_matrix(
    model: UF3,
    structures: Sequence[Atoms],
    *,
    forces: bool = True,
    stress: bool = False,
    fit_onebody: bool = False,
) -> DesignMatrix:
    """Feature blocks of ``structures`` for the knots of ``model``."""
    if hasattr(model, "as_potential"):
        model = model.as_potential(backend="numpy")  # type: ignore[operator]
    elif model.backend != "numpy":
        cls = UF2 if model.bodies < 3 else UF3
        model = cls(
            model.potential_params,
            backend="numpy",
            builder=model.builder,
            skin=model.skin,
            element_map=model._element_map,
        )
    columns = _Columns(model, fit_onebody)
    energies, force_blocks, stress_blocks = [], [], []
    for atoms in structures:
        periodic = atoms.cell.rank == 3 and bool(np.all(atoms.pbc))
        e, f, s = _structure(model, columns, atoms, forces, stress and periodic)
        energies.append(e)
        if f is not None:
            force_blocks.append(f)
        if s is not None:
            stress_blocks.append(s)
    return DesignMatrix(
        energy=np.concatenate(energies),
        forces=np.concatenate(force_blocks) if force_blocks else None,
        stress=np.concatenate(stress_blocks) if stress_blocks else None,
        n_atoms=np.array([len(a) for a in structures]),
        columns=columns.labels,
    )


def _apply(model: UF3, labels: list[tuple], solution: np.ndarray) -> UF3:
    parameters = model.potential_params.copy()
    for label, value in zip(labels, solution, strict=True):
        kind = label[0]
        if kind == "onebody":
            parameters.onebody[label[1]] = float(value)
        elif kind == "2b":
            parameters.twobody[label[1]][1][label[2]] = value
        else:
            _, key, a, b, c = label
            coeff = parameters.threebody[key][1]
            coeff[a, b, c] = value
            if key[1] == key[2]:
                coeff[b, a, c] = value
    if hasattr(model, "as_potential"):
        return type(model)(
            parameters,
            dtype=model.dtype,
            device=model.device,
            builder=model.builder,
            skin=model.skin,
            layout=model.layout,
            max_neighbors=model.max_neighbors,
            max_triplets=model.max_triplets,
            element_map=getattr(model, "_element_map", None),
        )
    return type(model)(
        parameters,
        backend=model.backend,
        dtype=model.dtype,
        device=model.device,
        builder=model.builder,
        skin=model.skin,
        layout=model.layout,
        max_neighbors=model.max_neighbors,
        max_triplets=model.max_triplets,
        jit=model.jit,
        method=model.method,
        element_map=getattr(model, "_element_map", None),
    )


def ridge_fit(
    model: UF3,
    structures: Sequence[Atoms],
    energies: Sequence[float],
    forces: Sequence[np.ndarray] | None = None,
    stresses: Sequence[np.ndarray] | None = None,
    *,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    stress_weight: float = 1.0,
    alpha: float = 1e-8,
    per_atom_energy: bool = True,
    fit_onebody: bool = False,
) -> UF3:
    """Fit the coefficients of ``model`` (its knots are kept) to data.

    Parameters
    ----------
    energies, forces, stresses:
        Reference energies (eV), forces (``(N, 3)`` per structure) and
        stresses (``(3, 3)`` per periodic structure, eV/A^3).
    *_weight:
        Weights of the three residual blocks.
    alpha:
        Ridge regularisation (relative to the mean squared feature).
    per_atom_energy:
        Fit energies per atom, so large cells do not dominate.
    fit_onebody:
        Also fit one constant energy per element.
    """
    use_forces = forces is not None and force_weight > 0.0
    use_stress = stresses is not None and stress_weight > 0.0
    matrix = design_matrix(
        model,
        structures,
        forces=use_forces,
        stress=use_stress,
        fit_onebody=fit_onebody,
    )
    blocks, targets = [], []
    scale = matrix.n_atoms[:, None] if per_atom_energy else 1.0
    blocks.append(energy_weight * matrix.energy / scale)
    targets.append(
        energy_weight * np.asarray(energies, dtype=float) / np.ravel(scale)
    )
    if use_forces:
        assert forces is not None and matrix.forces is not None
        blocks.append(force_weight * matrix.forces)
        targets.append(
            force_weight
            * np.concatenate([np.asarray(f, float).reshape(-1) for f in forces])
        )
    if use_stress and matrix.stress is not None:
        assert stresses is not None
        rows = [
            np.asarray(s, float)[tuple(np.array(_VOIGT).T)]
            for s, atoms in zip(stresses, structures, strict=True)
            if atoms.cell.rank == 3 and bool(np.all(atoms.pbc))
        ]
        blocks.append(stress_weight * matrix.stress)
        targets.append(stress_weight * np.concatenate(rows))
    design = np.concatenate(blocks)
    target = np.concatenate(targets)
    penalty = alpha * max(float(np.mean(design**2)), 1e-300)
    gram = design.T @ design + penalty * len(design) * np.eye(design.shape[1])
    solution = np.linalg.solve(gram, design.T @ target)
    return _apply(model, matrix.columns, solution)
