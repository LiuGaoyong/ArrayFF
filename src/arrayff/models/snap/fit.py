"""Closed-form ridge regression fitter for linear SNAP potentials."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms

from arrayff.io.snap import SNAPElement, SNAPParameters
from arrayff.models.snap.snap import SNAP

__all__ = ["ridge_fit", "template"]


def template(
    elements: Sequence[str],
    *,
    rcutfac: float = 4.6,
    twojmax: int = 6,
    radelem: float | dict[str, float] = 0.5,
    weight: float | dict[str, float] = 1.0,
    rfac0: float = 0.99363,
    bzeroflag: int = 1,
    chemflag: int = 0,
    bnormflag: int = 0,
    wselfallflag: int = 0,
) -> SNAPParameters:
    """Create a zero-initialised linear :class:`SNAPParameters` template."""
    syms = tuple(str(el) for el in elements)
    dummy = SNAPParameters(
        rcutfac=float(rcutfac),
        twojmax=int(twojmax),
        elements=tuple(
            SNAPElement(s, 0.5, 1.0, 0.0, np.zeros(1)) for s in syms
        ),
        chemflag=int(chemflag),
    )
    n_feat = dummy.n_features
    elems = []
    for sym in syms:
        r = radelem[sym] if isinstance(radelem, dict) else float(radelem)
        w = weight[sym] if isinstance(weight, dict) else float(weight)
        elems.append(
            SNAPElement(
                symbol=sym,
                radelem=float(r),
                weight=float(w),
                beta0=0.0,
                beta=np.zeros(n_feat, dtype=float),
            )
        )
    return SNAPParameters(
        rcutfac=float(rcutfac),
        twojmax=int(twojmax),
        elements=tuple(elems),
        rfac0=float(rfac0),
        bzeroflag=int(bzeroflag),
        quadraticflag=0,
        chemflag=int(chemflag),
        bnormflag=int(bnormflag),
        wselfallflag=int(wselfallflag),
    )


def ridge_fit(
    start: SNAP,
    structures: Sequence[Atoms],
    energies: Sequence[float],
    *,
    alpha: float = 1e-8,
    energy_weight: float = 1.0,
) -> SNAP:
    """Fit linear SNAP coefficients ``(beta0, beta)`` in closed form.

    Minimises ``sum_s (w_e (E_s - E_ref_s))^2 + alpha ||beta||^2`` (``beta0``
    is unregularised) and returns a new :class:`SNAP` model.
    """
    p = start.potential_params
    if p.quadraticflag:
        raise ValueError("ridge_fit supports linear SNAP (quadraticflag=0)")
    n_el = len(p.elements)
    n_feat = p.n_features
    stride = 1 + n_feat
    n_cols = n_el * stride

    probe = SNAP(p, backend="numpy", element_map=start._element_map)
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for atoms, e_ref in zip(structures, energies, strict=True):
        b_mat = probe.bispectrum(atoms)
        row = np.zeros(n_cols, dtype=float)
        for atom_idx, z in enumerate(atoms.numbers):
            slot = probe._slot_of(int(z))
            if slot is None:
                continue
            off = slot * stride
            row[off] += 1.0
            row[off + 1 : off + stride] += b_mat[atom_idx]
        rows.append(energy_weight * row)
        rhs.append(energy_weight * float(e_ref))

    design = np.vstack(rows)
    target = np.asarray(rhs, dtype=float)
    reg = np.full(n_cols, float(alpha), dtype=float)
    for slot in range(n_el):
        if np.any(design[:, slot * stride] != 0.0):
            reg[slot * stride] = 0.0
    gram = design.T @ design + np.diag(reg)
    coeff = np.linalg.solve(gram, design.T @ target)

    fitted_elems = []
    for slot, el in enumerate(p.elements):
        off = slot * stride
        fitted_elems.append(
            SNAPElement(
                symbol=el.symbol,
                radelem=el.radelem,
                weight=el.weight,
                beta0=float(coeff[off]),
                beta=coeff[off + 1 : off + stride].copy(),
            )
        )
    new_params = SNAPParameters(
        rcutfac=p.rcutfac,
        twojmax=p.twojmax,
        elements=tuple(fitted_elems),
        rfac0=p.rfac0,
        rmin0=p.rmin0,
        switchflag=p.switchflag,
        bzeroflag=p.bzeroflag,
        quadraticflag=0,
        chemflag=p.chemflag,
        bnormflag=p.bnormflag,
        wselfallflag=p.wselfallflag,
        wself=p.wself,
        diagonalstyle=p.diagonalstyle,
    )
    return SNAP(
        new_params, backend=start.backend, element_map=start._element_map
    )
