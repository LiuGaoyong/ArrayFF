"""Electronegativity equalisation method (EEM).

Same structure as :class:`~arrayff.models.electrostatics.qeq.QEq` with the
Mortier on-site energy ``E_i = chi_i q + eta_i q^2``, the convention of EEM
parameter sets and of the ReaxFF force field file.  With
``kernel=ReaxFFShieldedKernel(gamma)`` it is the charge model of ReaxFF.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from arrayff.models.electrostatics.charges.eem import EEMCharges
from arrayff.models.electrostatics.kernels import CoulombKernel, make_kernel
from arrayff.models.electrostatics.model import Electrostatics

__all__ = ["EEM"]


class EEM(Electrostatics):
    """Electronegativity equalisation.

    Parameters
    ----------
    chi, eta:
        Electronegativity and hardness (eV, eV/e^2), scalars or mappings
        ``{atomic_number: value}``.
    shielding:
        Length of the ``"shielded"`` / ``"gaussian"`` kernel in Angstrom.
    q_total:
        Total charge constraint.
    kernel:
        ``"shielded"`` (default), ``"gaussian"``, ``"point"`` or a
        :class:`CoulombKernel` instance (e.g. ``ReaxFFShieldedKernel``).
    solver:
        ``"auto"``, ``"direct"``, ``"ewald"`` or a solver instance.
    ke:
        Coulomb constant (eV Angstrom / e^2).
    """

    name = "eem"

    def __init__(
        self,
        chi: float | dict[int, float],
        eta: float | dict[int, float],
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
            EEMCharges(chi, eta, q_total=q_total, response=charge_response),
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
        self.eta = eta
        self.shielding = float(shielding)
        self.q_total = float(q_total)
        self.charge_response = charge_response
