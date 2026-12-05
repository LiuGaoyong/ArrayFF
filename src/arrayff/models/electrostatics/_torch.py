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
from arrayff.models.base import Capabilities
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


class PQEqTorch(PQEq, TorchPotential):
    """PQEq with trainable ``chi``, ``J`` and ``K_s``.

    The charge and shell relaxation runs in numpy on the current parameter
    values; :meth:`total_energy` then rebuilds the energy in torch at the
    relaxed charges and shells.  By the envelope theorem the energy
    gradients with respect to the parameters are exact.  Forces and stress
    come from autodiff at fixed charges and shells.

    With ``implicit=True`` (default) the relaxed state ``x* = (q, u)`` is
    handed over as ``x* + S (theta - theta.detach())``: the value is
    unchanged, and ``S = dx*/dtheta`` comes from the implicit function
    theorem on the stationarity conditions, i.e. the bordered (KKT) system
    ``[[H, c], [c^T, 0]] [S; dmu] = [-B; 0]`` with ``H = d2E/dx2``,
    ``B = d2E/dx dtheta`` and ``c`` the total-charge constraint.  Force and
    stress gradients with respect to the parameters then include the
    charge and shell response.  ``H`` is a dense ``4N x 4N`` matrix built
    by autodiff, so this costs ``O(N^3)`` per structure; it is skipped when
    gradients are disabled.  ``implicit=False`` hands ``x*`` over as a
    constant (explicit terms only).  ``radius`` and the core charge stay
    fixed.
    """

    # Autodiff forces keep the (explicit) graph to the parameters, which
    # force matching needs; the numpy envelope forces would be constants.
    capabilities = Capabilities(
        analytic_forces=False,
        analytic_stress=False,
        produces_charges=True,
        batched=False,
    )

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
        field: tuple[float, float, float] | None = None,
        solver_method: str = "cg",
        tol: float = 1e-10,
        max_iter: int = 100,
        ewald_accuracy: float = 1e-8,
        ewald_cutoff: float = 8.0,
        site_skin: float = 0.5,
        implicit: bool = True,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        self.implicit = bool(implicit)
        PQEq.__init__(
            self,
            chi,
            J,
            radius,
            spring,
            charge,
            lam=lam,
            q_total=q_total,
            field=field,
            solver_method=solver_method,
            tol=tol,
            max_iter=max_iter,
            ewald_accuracy=ewald_accuracy,
            ewald_cutoff=ewald_cutoff,
            site_skin=site_skin,
            backend="torch",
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
        self._invalidate()
        chi_np = chi.detach().cpu().numpy()
        jay = torch.exp(raw_j.detach()).cpu().numpy()
        stiffness = torch.exp(raw_spring.detach()).cpu().numpy()
        self._chi = {z: float(chi_np[i]) for i, z in enumerate(self.elements)}
        self._J = {z: float(jay[i]) for i, z in enumerate(self.elements)}
        self._spring = {
            z: float(stiffness[i]) for i, z in enumerate(self.elements)
        }

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        found = [int(z) for z in elements]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"PQEqTorch was built for elements {self.elements}, got "
                f"{found}"
            )
        index = [self.elements.index(z) for z in found]
        params = PQEq.element_parameters(self, elements)
        params["chi"] = self.chi_param[index]
        params["hardness"] = torch.exp(self.raw_J[index])
        params["spring"] = torch.exp(self.raw_spring[index])
        return params

    def _context(self, atoms):
        # relax() reads the numpy tables; sync them with the parameters.
        self._install(self.chi_param, self.raw_J, self.raw_spring)
        system, nbrs, params = PQEq._context(self, atoms)
        if self.implicit and torch.is_grad_enabled():
            params = self._implicit_state(system, nbrs, params)
        return system, nbrs, params

    def _implicit_state(self, system, nbrs, params) -> dict[str, Any]:
        """Attach ``dx*/dtheta`` to the relaxed charges and shells.

        Returns ``params`` with ``charges`` / ``displacement`` replaced by
        ``x* + S (theta - theta.detach())``, equal in value to ``x*``, so
        any derivative with respect to the parameters picks up the
        response ``S`` of the joint minimum.
        """
        thetas = [
            p
            for p in (self.chi_param, self.raw_J, self.raw_spring)
            if p.requires_grad
        ]
        if not thetas:
            return params
        charges = params["charges"]
        displacement = params["displacement"]
        n = int(charges.shape[0])
        size = 4 * n
        state = torch.cat([charges, displacement.reshape(-1)])
        state = state.detach().clone().requires_grad_(True)
        # Fresh parameter tables: the double backward below frees the
        # saved tensors of its graph, which must not be the graph of
        # ``params`` that the caller differentiates afterwards.
        trial = dict(params)
        trial.update(self.element_parameters(system.elements))
        trial["charges"] = state[:n]
        trial["displacement"] = state[n:].reshape(n, 3)
        with torch.enable_grad():
            energy = self.total_energy(system, nbrs, trial).sum()
            (gradient,) = torch.autograd.grad(
                energy, state, create_graph=True
            )
            rows = torch.autograd.grad(
                gradient,
                [state, *thetas],
                grad_outputs=torch.eye(
                    size, dtype=state.dtype, device=state.device
                ),
                is_grads_batched=True,
                allow_unused=True,
                materialize_grads=True,
            )
        hessian = rows[0]
        mixed = torch.cat([r.reshape(size, -1) for r in rows[1:]], dim=1)
        # Bordered system: H S + c dmu = -B, c^T S = 0 (q_total fixed).
        constraint = torch.zeros(size, dtype=state.dtype, device=state.device)
        constraint[:n] = 1.0
        bordered = torch.zeros(
            (size + 1, size + 1), dtype=state.dtype, device=state.device
        )
        bordered[:size, :size] = 0.5 * (hessian + hessian.T)
        bordered[:size, size] = constraint
        bordered[size, :size] = constraint
        rhs = torch.cat([-mixed, mixed.new_zeros((1, mixed.shape[1]))])
        sensitivity = torch.linalg.solve(bordered, rhs)[:size].detach()
        theta = torch.cat([p.reshape(-1) for p in thetas])
        delta = sensitivity @ (theta - theta.detach())
        out = dict(params)
        out["charges"] = charges + delta[:n]
        out["displacement"] = displacement + delta[n:].reshape(n, 3)
        return out
