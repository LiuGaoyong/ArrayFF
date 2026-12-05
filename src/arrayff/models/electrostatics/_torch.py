"""Trainable torch modules for the charge models.

``QEqTorch`` / ``EEMTorch`` register the electronegativity and the hardness
of every element as ``nn.Parameter`` (hardness in log space, so it stays
positive).  They are only needed to *train* those parameters: a frozen
``QEq(backend="torch")`` already runs inside torch graphs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.electrostatics.charges.base import per_element
from arrayff.models.electrostatics.eem import EEM
from arrayff.models.electrostatics.pqeq import PQEq
from arrayff.models.electrostatics.qeq import QEq

__all__ = ["EEMTorch", "PQEqTorch", "QEqTorch"]


class _ChargeTorch(TorchPotential):
    """Shared parameter handling of the trainable charge models."""

    #: ``hardness = factor * exp(raw_hardness)`` (EEM uses 2 eta).
    hardness_factor: float = 1.0

    def _init_parameters(
        self,
        species: list[int] | tuple[int, ...],
        chi: float | dict[int, float],
        hardness: float | dict[int, float],
        dtype: torch.dtype,
    ) -> None:
        self.elements = sorted(int(z) for z in species)
        elements = np.asarray(self.elements)
        self.chi_param = nn.Parameter(
            torch.as_tensor(per_element(chi, elements, "chi"), dtype=dtype)
        )
        values = per_element(hardness, elements, "hardness")
        if np.any(values <= 0.0):
            raise ValueError("hardness parameters must be positive")
        self.raw_hardness = nn.Parameter(
            torch.log(torch.as_tensor(values, dtype=dtype))
        )

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        found = [int(z) for z in elements]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"{type(self).__name__} was built for elements "
                f"{self.elements}, got {found}"
            )
        index = [self.elements.index(z) for z in found]
        params = {
            name: self._to_backend(value)
            for name, value in self.kernel.element_parameters(elements).items()
        }
        params["chi"] = self.chi_param[index]
        params["hardness"] = self.hardness_factor * torch.exp(
            self.raw_hardness[index]
        )
        return params


class QEqTorch(_ChargeTorch, QEq):
    """QEq with trainable ``chi`` and ``J`` per element.

    Parameters
    ----------
    species:
        Atomic numbers the module is trained for.
    chi, J:
        Initial values (scalars or ``{atomic_number: value}``).
    **kwargs:
        Remaining :class:`~arrayff.models.electrostatics.QEq` options.
    """

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        chi: float | dict[int, float],
        J: float | dict[int, float],
        shielding: float = 1.0,
        q_total: float = 0.0,
        *,
        kernel: Any = "shielded",
        ewald_accuracy: float = 1e-6,
        ewald_cutoff: float = 10.0,
        shielded_cutoff: float = 20.0,
        charge_response: str = "frozen",
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        QEq.__init__(
            self,
            chi,
            J,
            shielding,
            q_total,
            kernel=kernel,
            ewald_accuracy=ewald_accuracy,
            ewald_cutoff=ewald_cutoff,
            shielded_cutoff=shielded_cutoff,
            charge_response=charge_response,
            backend="torch",
            dtype=dtype,
        )
        self._init_parameters(species, chi, J, dtype)
        self._init_placement(dtype, device)


class EEMTorch(_ChargeTorch, EEM):
    """EEM with trainable ``chi`` and ``eta`` per element."""

    hardness_factor = 2.0

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        chi: float | dict[int, float],
        eta: float | dict[int, float],
        shielding: float = 1.0,
        q_total: float = 0.0,
        *,
        kernel: Any = "shielded",
        solver: Any = "auto",
        ewald_accuracy: float = 1e-6,
        ewald_cutoff: float = 10.0,
        shielded_cutoff: float = 20.0,
        charge_response: str = "frozen",
        ke: float | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        EEM.__init__(
            self,
            chi,
            eta,
            shielding,
            q_total,
            kernel=kernel,
            solver=solver,
            ewald_accuracy=ewald_accuracy,
            ewald_cutoff=ewald_cutoff,
            shielded_cutoff=shielded_cutoff,
            charge_response=charge_response,
            ke=ke,
            backend="torch",
            dtype=dtype,
        )
        self._init_parameters(species, chi, eta, dtype)
        self._init_placement(dtype, device)


class _PQEqParameterEnergy(torch.autograd.Function):
    """Numpy PQEq energy with exact parameter gradients.

    The energy is minimised over the charges (with the total-charge
    constraint) and the shell displacements, so by the envelope theorem its
    parameter derivatives are the explicit partials at the minimum::

        dE/dchi_e = sum_{a in e} q_a
        dE/dJ_e   = sum_{a in e} q_a^2 / 2
        dE/dK_e   = sum_{a in e} |u_a|^2 / 2

    ``J`` and ``K_s`` are stored as logarithms, which adds a factor of the
    parameter itself.  One relaxation per forward pass, none in backward.
    """

    @staticmethod
    def forward(ctx, chi, raw_j, raw_spring, model, atoms):
        model._install(chi, raw_j, raw_spring)
        result = PQEq.evaluate(
            model,
            atoms,
            properties=("energy", "charges", "shell_displacements"),
        )
        slot = {z: k for k, z in enumerate(model.elements)}
        owner = np.array([slot[int(z)] for z in atoms.numbers])
        size = len(model.elements)
        charges = np.asarray(result["charges"], dtype=float)
        squared = np.sum(
            np.asarray(result["shell_displacements"], dtype=float) ** 2,
            axis=1,
        )
        sums = [
            np.bincount(owner, weights=values, minlength=size)
            for values in (charges, 0.5 * charges**2, 0.5 * squared)
        ]
        d_chi, d_j, d_spring = (chi.new_tensor(values) for values in sums)
        ctx.save_for_backward(
            d_chi, d_j * torch.exp(raw_j), d_spring * torch.exp(raw_spring)
        )
        return chi.new_tensor(float(result["energy"]))

    @staticmethod
    def backward(ctx, grad):
        d_chi, d_raw_j, d_raw_spring = ctx.saved_tensors
        return grad * d_chi, grad * d_raw_j, grad * d_raw_spring, None, None


class PQEqTorch(PQEq, TorchPotential):
    """PQEq with trainable ``chi``, ``J`` and ``K_s``.

    The charge and shell solve stays in numpy.  The energy's gradients with
    respect to the three parameter vectors are exact (envelope theorem, see
    :class:`_PQEqParameterEnergy`).  ``radius`` and the core charge stay
    fixed.
    """

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        chi: float | dict[int, float],
        J: float | dict[int, float],
        spring: float | dict[int, float],
        radius: float | dict[int, float],
        charge: float | dict[int, float],
        *,
        lam: float = 0.5,
        q_total: float = 0.0,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        PQEq.__init__(
            self,
            chi,
            J,
            radius,
            spring,
            charge,
            lam=lam,
            q_total=q_total,
            backend="numpy",
            dtype=dtype,
        )
        self.elements = sorted(int(z) for z in species)
        elements = np.asarray(self.elements)
        self.chi_param = nn.Parameter(
            torch.as_tensor(per_element(chi, elements, "chi"), dtype=dtype)
        )
        hardness = per_element(J, elements, "J")
        stiffness = per_element(spring, elements, "K_s")
        if np.any(hardness <= 0.0) or np.any(stiffness <= 0.0):
            raise ValueError("J and K_s must be positive")
        self.raw_J = nn.Parameter(
            torch.log(torch.as_tensor(hardness, dtype=dtype))
        )
        self.raw_spring = nn.Parameter(
            torch.log(torch.as_tensor(stiffness, dtype=dtype))
        )
        self._init_placement(dtype, device)
        self._install(self.chi_param, self.raw_J, self.raw_spring)

    def _install(self, chi, raw_j, raw_spring) -> None:
        """Copy the current parameters into the numpy PQEq tables."""
        chi_np = chi.detach().cpu().numpy()
        jay = torch.exp(raw_j.detach()).cpu().numpy()
        stiffness = torch.exp(raw_spring.detach()).cpu().numpy()
        self._chi = {z: float(chi_np[i]) for i, z in enumerate(self.elements)}
        self._J = {z: float(jay[i]) for i, z in enumerate(self.elements)}
        self._spring = {
            z: float(stiffness[i]) for i, z in enumerate(self.elements)
        }

    def energy(self, atoms, *, method: str | None = None) -> Any:
        trainable = (
            self.chi_param.requires_grad
            or self.raw_J.requires_grad
            or self.raw_spring.requires_grad
        )
        if trainable and torch.is_grad_enabled():
            return _PQEqParameterEnergy.apply(
                self.chi_param, self.raw_J, self.raw_spring, self, atoms
            )
        self._install(self.chi_param, self.raw_J, self.raw_spring)
        return PQEq.energy(self, atoms, method=method)

    def evaluate(self, atoms, *, properties=("energy",), method=None):
        self._install(self.chi_param, self.raw_J, self.raw_spring)
        return PQEq.evaluate(self, atoms, properties=properties, method=method)
