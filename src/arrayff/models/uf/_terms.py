"""Array kernels of the UF3 two- and three-body terms.

Two-body: ``E_2 = sum_{i != j} V_ab(r_ij)`` over the directed pair list (each
unordered pair counts twice, the LAMMPS ``pair_style uf3`` convention),
``V_ab(r) = sum_n c_n B_n(r)``.

Three-body: ``E_3 = sum_i sum_{j < k} V_abc(r_ij, r_ik, r_jk)`` over the
triplet list, ``V = sum_lmn c_lmn B_l(r_ij) B_m(r_ik) B_n(r_jk)``.  The
coefficient table of an element triple is stored once with its two
neighbours in canonical order; triplets whose neighbours come in the other
order swap ``r_ij`` and ``r_ik`` (flag ``triple_swap``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

from arrayff.core.bspline import bspline_basis
from arrayff.core.dispatch import do, segment_sum
from arrayff.core.system import System, graph_sum
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import PairView, pair_view

__all__ = ["ThreeBody", "TwoBody", "three_body", "two_body"]


def _four(first: Any) -> Any:
    """``(..., 4)`` indices of the four non-zero basis functions."""
    return do("stack", [first, first + 1, first + 2, first + 3], axis=-1)


class TwoBody(NamedTuple):
    view: PairView
    value: Any  # directed pair energies V(r), masked; E_2 = sum(value)
    coefficient: Any  # 2 dV/dr / r, masked (None unless requested)


class ThreeBody(NamedTuple):
    value: Any  # (T,) triplet energies, masked
    grad_ij: Any  # (T, 3) dE/d d_ij (None unless requested)
    grad_ik: Any  # (T, 3) dE/d d_ik
    d_ij: Any
    d_ik: Any


def two_body(
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    *,
    with_derivative: bool,
) -> TwoBody:
    view = pair_view(system, nbrs.pairs)
    si = view.gather_i(system.species)
    sj = view.gather_j(system.species)
    rows = params["pair_row"][si, sj]
    inside = view.valid(view.r > 0.0)
    r = do("where", inside, view.r, 1.0)
    first, basis, slope = bspline_basis(
        r, params["pair_knots"], rows, with_derivative=with_derivative
    )
    coeff = params["pair_coeff"][rows[..., None], _four(first)]
    value = do("where", inside, do("sum", coeff * basis, axis=-1), 0.0)
    coefficient = None
    if with_derivative:
        derivative = do("sum", coeff * slope, axis=-1)
        # Both directions of a pair carry V(r): the pair force uses 2 V'.
        coefficient = do("where", inside, 2.0 * derivative / r, 0.0)
    return TwoBody(view, value, coefficient)


def three_body(
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    view: PairView,
    *,
    with_derivative: bool,
) -> ThreeBody:
    triplets = nbrs.triplets
    vectors = do("reshape", view.vectors, (-1, 3))
    d_ij = vectors[triplets.edge_first]
    d_ik = vectors[triplets.edge_second]
    d_jk = d_ik - d_ij
    mask = triplets.mask

    def norm(d: Any) -> Any:
        squared = do("sum", d * d, axis=-1)
        if mask is not None:
            squared = do("where", mask, squared, 1.0)
        return do("sqrt", squared)

    r_ij, r_ik, r_jk = norm(d_ij), norm(d_ik), norm(d_jk)
    species = system.species
    si = species[triplets.center]
    sj = species[triplets.first]
    sk = species[triplets.second]
    rows = params["triple_row"][si, sj, sk]
    swap = params["triple_swap"][si, sj, sk]
    x1 = do("where", swap, r_ik, r_ij)
    x2 = do("where", swap, r_ij, r_ik)
    f1, b1, s1 = bspline_basis(
        x1, params["knots_ij"], rows, with_derivative=with_derivative
    )
    f2, b2, s2 = bspline_basis(
        x2, params["knots_ik"], rows, with_derivative=with_derivative
    )
    f3, b3, s3 = bspline_basis(
        r_jk, params["knots_jk"], rows, with_derivative=with_derivative
    )
    i1, i2, i3 = _four(f1), _four(f2), _four(f3)
    coeff = params["triple_coeff"][
        rows[:, None, None, None],
        i1[:, :, None, None],
        i2[:, None, :, None],
        i3[:, None, None, :],
    ]
    value = do("einsum", "tabc,ta,tb,tc->t", coeff, b1, b2, b3)
    if mask is not None:
        value = do("where", mask, value, 0.0)
    if not with_derivative:
        return ThreeBody(value, None, None, d_ij, d_ik)
    g1 = do("einsum", "tabc,ta,tb,tc->t", coeff, s1, b2, b3)
    g2 = do("einsum", "tabc,ta,tb,tc->t", coeff, b1, s2, b3)
    g3 = do("einsum", "tabc,ta,tb,tc->t", coeff, b1, b2, s3)
    g_ij = do("where", swap, g2, g1)
    g_ik = do("where", swap, g1, g2)
    unit_jk = g3[:, None] * d_jk / r_jk[:, None]
    grad_ij = g_ij[:, None] * d_ij / r_ij[:, None] - unit_jk
    grad_ik = g_ik[:, None] * d_ik / r_ik[:, None] + unit_jk
    if mask is not None:
        grad_ij = do("where", mask[:, None], grad_ij, 0.0)
        grad_ik = do("where", mask[:, None], grad_ik, 0.0)
    return ThreeBody(value, grad_ij, grad_ik, d_ij, d_ik)


def three_body_forces(terms: ThreeBody, nbrs: Neighbors, n_atoms: int) -> Any:
    triplets = nbrs.triplets
    total = terms.grad_ij + terms.grad_ik
    return (
        segment_sum(total, triplets.center, n_atoms)
        - segment_sum(terms.grad_ij, triplets.first, n_atoms)
        - segment_sum(terms.grad_ik, triplets.second, n_atoms)
    )


def three_body_virial(terms: ThreeBody, nbrs: Neighbors, system: System) -> Any:
    """``(B, 3, 3)`` virial ``sum d (x) dE/dd`` of the triplets."""
    outer = terms.d_ij[:, :, None] * terms.grad_ij[:, None, :] + (
        terms.d_ik[:, :, None] * terms.grad_ik[:, None, :]
    )
    if system.n_graphs == 1:
        return do("reshape", do("sum", outer, axis=0), (1, 3, 3))
    per_atom = segment_sum(outer, nbrs.triplets.center, system.n_atoms)
    return graph_sum(per_atom, system)
