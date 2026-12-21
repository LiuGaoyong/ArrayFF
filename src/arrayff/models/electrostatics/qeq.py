"""Charge equilibration (QEq).

Implements the Rappe-Goddard charge equilibration model,
``E_i = chi_i q + 1/2 J_i q^2`` plus the pair interaction
``ke q_i q_j K(r_ij)`` with one of the kernels selected by ``kernel``:

* ``"shielded"`` (default): ``K(r) = 1 / sqrt(r^2 + lambda^2)``.
* ``"gaussian"``: ``K(r) = erf(r / lambda) / r``, the interaction of two
  Gaussian charge clouds.
* ``"point"``: ``K(r) = 1 / r``.
* any :class:`~arrayff.models.electrostatics.kernels.CoulombKernel`.

Fully periodic cells are summed with Ewald (real space ``erfc``, reciprocal
space, self and neutralising-background terms).  For the Gaussian kernel the
remainder ``-erfc(r / lambda) / r`` is short ranged, so the sum converges to
``ewald_accuracy``.  For the shielded kernel the remainder
``1 / sqrt(r^2 + lambda^2) - 1 / r`` only decays like ``r^-3``; it is summed
in real space up to ``shielded_cutoff`` with a smooth switch over its outer
half, which is an approximation whose error decreases with that cutoff (use
the Gaussian kernel when periodic accuracy matters).  Mixed boundary
conditions are not supported.

``charge_response="frozen"`` (Hellmann-Feynman) and ``"relaxed"``
(differentiate through the charge solve) give the same forces and stress.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from arrayff.models.electrostatics.charges.qeq import QEqCharges
from arrayff.models.electrostatics.kernels import KE, CoulombKernel, make_kernel
from arrayff.models.electrostatics.model import Electrostatics

__all__ = ["KE", "QEq"]


class QEq(Electrostatics):
    """Charge equilibration for electronegativity/hardness parameters.

    Parameters
    ----------
    chi, J:
        Electronegativity (eV) and idempotential (eV/e^2), either a scalar or
        a mapping ``{atomic_number: value}``.
    shielding:
        Length ``lambda`` of the pair kernel in Angstrom.
    q_total:
        Total charge constraint.
    kernel:
        ``"shielded"`` (default), ``"gaussian"``, ``"point"`` or a
        :class:`CoulombKernel` instance.
    ewald_accuracy:
        Target relative accuracy of the Ewald sum (periodic cells only).
    ewald_cutoff:
        Real-space cutoff of the Ewald ``erfc`` term in Angstrom.
    shielded_cutoff:
        Real-space cutoff of the shielding remainder for
        ``kernel="shielded"`` in periodic cells.
    charge_response:
        ``"frozen"`` (default) or ``"relaxed"``.
    """

    name = "qeq"

    def __init__(
        self,
        chi: float | dict[int, float],
        J: float | dict[int, float],
        shielding: float = 1.0,
        q_total: float = 0.0,
        *,
        kernel: str | CoulombKernel = "shielded",
        solver: Any = "auto",
        ewald_accuracy: float = 1e-6,
        ewald_cutoff: float = 10.0,
        pme_threshold: int = 512,
        pme_grid_spacing: float | None = None,
        shielded_cutoff: float = 20.0,
        charge_response: str = "frozen",
        ke: float | None = None,
        solver_method: str = "dense",
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        jit: bool | None = None,
        method: str = "auto",
        skin: float = 0.0,
        builder: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if shielding <= 0.0:
            raise ValueError("shielding must be positive")
        options: dict[str, Any] = {} if ke is None else {"ke": ke}
        super().__init__(
            QEqCharges(chi, J, q_total=q_total, response=charge_response),
            make_kernel(kernel, width=shielding, taper_cutoff=shielded_cutoff),
            solver=solver,
            ewald_accuracy=ewald_accuracy,
            ewald_cutoff=ewald_cutoff,
            pme_threshold=pme_threshold,
            pme_grid_spacing=pme_grid_spacing,
            solver_method=solver_method,
            backend=backend,
            dtype=dtype,
            device=device,
            jit=jit,
            method=method,
            skin=skin,
            builder=builder,
            element_map=element_map,
            **options,
        )
        self.chi = chi
        self.J = J
        self.shielding = float(shielding)
        self.q_total = float(q_total)
        self.charge_response = charge_response
