"""Trainable torch modules for the charge models.

``QEqTorch`` / ``EEMTorch`` register the electronegativity and the hardness
of every element as ``nn.Parameter`` (hardness in log space, so it stays
positive).  They are only needed to *train* those parameters: a frozen
``QEq(backend="torch")`` already runs inside torch graphs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.base import Capabilities
from arrayff.models.electrostatics.charges.base import per_element
from arrayff.models.electrostatics.eem import EEM
from arrayff.models.electrostatics.fixed import Coulomb
from arrayff.models.electrostatics.pqeq import PQEq
from arrayff.models.electrostatics.qeq import QEq

__all__ = ["CoulombTorch", "EEMTorch", "PQEqTorch", "QEqTorch"]


class _ChargeTorch(TorchPotential):
    """Shared parameter handling of the trainable charge models."""

    #: ``hardness = factor * exp(raw_hardness)`` (EEM uses 2 eta).
    hardness_factor: float = 1.0
    kernel: Any

    def _init_parameters(
        self,
        species: list[int] | tuple[int, ...],
        chi: float | dict[int, float],
        hardness: float | dict[int, float],
        dtype: torch.dtype,
    ) -> None:
        self.elements = sorted({int(z) for z in species})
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
        mapped = self._map_elements(elements)  # type: ignore[attr-defined]
        found = [int(z) for z in mapped]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"{type(self).__name__} was built for elements "
                f"{self.elements}, got {found}"
            )
        index = [self.elements.index(z) for z in found]
        to_backend: Any = self._to_backend
        params = {
            name: to_backend(value)
            for name, value in self.kernel.element_parameters(mapped).items()
        }
        params["chi"] = self.chi_param[index]
        params["hardness"] = self.hardness_factor * torch.exp(
            self.raw_hardness[index]
        )
        return params

    def _current_chi_hardness(
        self,
    ) -> tuple[dict[int, float], dict[int, float]]:
        chi_vals = self.chi_param.detach().cpu().tolist()
        hard_vals = torch.exp(self.raw_hardness).detach().cpu().tolist()
        return (
            {
                z: float(v)
                for z, v in zip(self.elements, chi_vals, strict=True)
            },
            {
                z: float(v)
                for z, v in zip(self.elements, hard_vals, strict=True)
            },
        )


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
        solver: Any = "auto",
        ewald_accuracy: float = 1e-6,
        ewald_cutoff: float = 10.0,
        pme_threshold: int = 256,
        pme_grid_spacing: float | None = None,
        shielded_cutoff: float = 20.0,
        charge_response: str = "frozen",
        ke: float | None = None,
        solver_method: str = "auto",
        skin: float = 0.0,
        builder: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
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
            solver=solver,
            ewald_accuracy=ewald_accuracy,
            ewald_cutoff=ewald_cutoff,
            pme_threshold=pme_threshold,
            pme_grid_spacing=pme_grid_spacing,
            shielded_cutoff=shielded_cutoff,
            charge_response=charge_response,
            ke=ke,
            solver_method=solver_method,
            skin=skin,
            builder=builder,
            element_map=element_map,
            backend="torch",
            dtype=dtype,
        )
        self._init_parameters(species, chi, J, dtype)
        self._init_placement(dtype, device)

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> QEq:
        """Plain :class:`QEq` holding the current trained parameters."""
        chi_map, j_map = self._current_chi_hardness()
        return QEq(
            chi=chi_map,
            J=j_map,
            shielding=self.shielding,
            q_total=self.q_total,
            kernel=self.kernel,
            solver=self.solver,
            ewald_accuracy=self._ewald.accuracy,
            ewald_cutoff=self._ewald.real_cutoff,
            pme_threshold=self.pme_threshold,
            pme_grid_spacing=self._pme.grid_spacing,
            charge_response=self.charge_response,
            ke=self.ke,
            solver_method=self.solver_method,
            backend=backend,
            dtype=dtype,
            device=device,
            skin=self.skin,
            builder=self.builder,
            element_map=self._element_map,
            **kwargs,
        )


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
        pme_threshold: int = 256,
        pme_grid_spacing: float | None = None,
        shielded_cutoff: float = 20.0,
        charge_response: str = "frozen",
        ke: float | None = None,
        solver_method: str = "auto",
        skin: float = 0.0,
        builder: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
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
            pme_threshold=pme_threshold,
            pme_grid_spacing=pme_grid_spacing,
            shielded_cutoff=shielded_cutoff,
            charge_response=charge_response,
            ke=ke,
            solver_method=solver_method,
            skin=skin,
            builder=builder,
            element_map=element_map,
            backend="torch",
            dtype=dtype,
        )
        self._init_parameters(species, chi, eta, dtype)
        self._init_placement(dtype, device)

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> EEM:
        """Plain :class:`EEM` holding the current trained parameters."""
        chi_map, eta_map = self._current_chi_hardness()
        return EEM(
            chi=chi_map,
            eta=eta_map,
            shielding=self.shielding,
            q_total=self.q_total,
            kernel=self.kernel,
            solver=self.solver,
            ewald_accuracy=self._ewald.accuracy,
            ewald_cutoff=self._ewald.real_cutoff,
            pme_threshold=self.pme_threshold,
            pme_grid_spacing=self._pme.grid_spacing,
            charge_response=self.charge_response,
            ke=self.ke,
            solver_method=self.solver_method,
            backend=backend,
            dtype=dtype,
            device=device,
            skin=self.skin,
            builder=self.builder,
            element_map=self._element_map,
            **kwargs,
        )


class PQEqTorch(PQEq, TorchPotential):
    """PQEq with trainable ``chi``, ``J``, ``K_s`` and ``radius``.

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
    charge and shell response; the solve is skipped when gradients are
    disabled.  ``implicit_solver`` picks how it is solved: ``"dense"``
    builds ``H`` (``4N x 4N``) by one batched double backward and calls
    ``torch.linalg.solve`` (``O(N^3)``); ``"minres"`` never forms ``H``
    and runs preconditioned MINRES on Hessian-vector products batched
    over the parameters (``H`` need not be positive definite).
    ``"auto"`` (default) uses the dense solve while ``4N`` is at most
    ``implicit_dense_max_size`` (default 128, i.e. 32 atoms: the measured
    crossover on CPU float64 lies between 32 and 36 atoms) and MINRES
    above.  ``implicit=False`` hands ``x*``
    over as a constant (explicit terms only).  ``radius`` is trained in
    log space; the core charge stays fixed.  The numpy caches are kept
    across evaluations while the parameter values do not change.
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
        chi: float | dict[int, float] | None = None,
        J: float | dict[int, float] | None = None,
        spring: float | dict[int, float] | None = None,
        radius: float | dict[int, float] | None = None,
        charge: float | dict[int, float] | None = None,
        *,
        preset: str = "default",
        lam: float | None = None,
        q_total: float = 0.0,
        field: tuple[float, float, float] | None = None,
        solver_method: str = "auto",
        tol: float = 1e-10,
        max_iter: int = 100,
        ewald_accuracy: float = 1e-10,
        ewald_cutoff: float = 8.0,
        site_skin: float = 0.5,
        implicit: bool = True,
        implicit_solver: str = "auto",
        implicit_dense_max_size: int = 128,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        if implicit_solver not in ("auto", "dense", "minres"):
            raise ValueError(
                "implicit_solver must be 'auto', 'dense' or 'minres', got "
                f"{implicit_solver!r}"
            )
        if implicit_dense_max_size < 0:
            raise ValueError("implicit_dense_max_size must be non-negative")
        self.implicit = bool(implicit)
        self.implicit_solver = implicit_solver
        self.implicit_dense_max_size = int(implicit_dense_max_size)
        PQEq.__init__(
            self,
            chi,
            J,
            radius,
            spring,
            charge,
            preset=preset,
            lam=lam,
            q_total=q_total,
            field=field,
            solver_method=solver_method,
            tol=tol,
            max_iter=max_iter,
            ewald_accuracy=ewald_accuracy,
            ewald_cutoff=ewald_cutoff,
            site_skin=site_skin,
            element_map=element_map,
            backend="torch",
            dtype=dtype,
        )
        raw_species = np.asarray(sorted({int(z) for z in species}), dtype=int)
        mapped_species = self._map_elements(raw_species)
        self.elements = sorted({int(z) for z in mapped_species})
        elements = np.asarray(self.elements, dtype=int)

        def _preset_col(col: int) -> np.ndarray:
            missing = [
                int(z)
                for z in self.elements
                if int(z) not in self._preset_table
            ]
            if missing:
                raise KeyError(
                    f"PQEq (preset={self.preset!r}) has no published "
                    f"parameters for Z={missing}; pass them explicitly or "
                    "use preset='universal'."
                )
            return np.array(
                [self._preset_table[int(z)][col] for z in self.elements],
                dtype=float,
            )

        chi_vals = (
            _preset_col(0) if chi is None else per_element(chi, elements, "chi")
        )
        hardness = (
            _preset_col(1) if J is None else per_element(J, elements, "J")
        )
        stiffness = (
            _preset_col(3)
            if spring is None
            else per_element(spring, elements, "K_s")
        )
        radii = (
            _preset_col(2)
            if radius is None
            else per_element(radius, elements, "radius")
        )
        self.chi_param = nn.Parameter(
            torch.as_tensor(np.array(chi_vals, dtype=float), dtype=dtype)
        )
        if np.any(hardness <= 0.0) or np.any(stiffness <= 0.0):
            raise ValueError("J and K_s must be positive")
        self.raw_J = nn.Parameter(
            torch.log(
                torch.as_tensor(np.array(hardness, dtype=float), dtype=dtype)
            )
        )
        self.raw_spring = nn.Parameter(
            torch.log(
                torch.as_tensor(np.array(stiffness, dtype=float), dtype=dtype)
            )
        )
        if np.any(radii <= 0.0):
            raise ValueError("radius must be positive")
        self.raw_radius = nn.Parameter(
            torch.log(
                torch.as_tensor(np.array(radii, dtype=float), dtype=dtype)
            )
        )
        self._installed: bytes | None = None
        self._init_placement(dtype, device)
        self._install()

    def _trainable(self) -> tuple[nn.Parameter, ...]:
        return (self.chi_param, self.raw_J, self.raw_spring, self.raw_radius)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints written before ``radius`` became trainable lack
        # ``raw_radius``; they used the constructor radius as a constant.
        key = prefix + "raw_radius"
        if key not in state_dict:
            state_dict[key] = self.raw_radius.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _install(self) -> None:
        """Copy the current parameters into the numpy PQEq tables.

        The numpy caches (element tables, Coulomb setup, ghost memo) are
        dropped only when a parameter value changed since the last call,
        so repeated evaluations with fixed parameters keep them.
        """
        with torch.no_grad():
            chi, raw_j, raw_spring, raw_radius = self._trainable()
            # torch.exp, as in element_parameters, so both sides agree
            # bitwise.
            values = [
                t.detach().cpu().numpy()
                for t in (
                    chi,
                    torch.exp(raw_j),
                    torch.exp(raw_spring),
                    torch.exp(raw_radius),
                )
            ]
        snapshot = b"".join(v.tobytes() for v in values)
        if snapshot == self._installed:
            return
        self._invalidate()
        chi_np, jay, stiffness, radius = values
        self._chi = {z: float(chi_np[i]) for i, z in enumerate(self.elements)}
        self._J = {z: float(jay[i]) for i, z in enumerate(self.elements)}
        self._spring = {
            z: float(stiffness[i]) for i, z in enumerate(self.elements)
        }
        self._radius = {
            z: float(radius[i]) for i, z in enumerate(self.elements)
        }
        self._installed = snapshot

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        super().clear_cache(keep_compiled=keep_compiled)
        self._installed = None

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> PQEq:
        """Plain :class:`PQEq` holding the current trained parameters."""
        self._install()
        field = (
            None
            if self.field is None
            else (
                float(self.field[0]),
                float(self.field[1]),
                float(self.field[2]),
            )
        )
        return PQEq(
            chi=dict(self._chi) if isinstance(self._chi, dict) else self._chi,
            J=dict(self._J) if isinstance(self._J, dict) else self._J,
            radius=(
                dict(self._radius)
                if isinstance(self._radius, dict)
                else self._radius
            ),
            spring=(
                dict(self._spring)
                if isinstance(self._spring, dict)
                else self._spring
            ),
            preset=self.preset,
            charge=(
                dict(self._core_charge)
                if isinstance(self._core_charge, dict)
                else self._core_charge
            ),
            lam=self.lam,
            q_total=self.q_total,
            field=field,
            solver_method=self.solver_method,
            tol=self.tol,
            max_iter=self.max_iter,
            ewald_accuracy=self._ewald.accuracy,
            ewald_cutoff=self._ewald.real_cutoff,
            site_skin=self.site_skin,
            backend=backend,
            dtype=dtype,
            device=device,
            element_map=self._element_map,
            **kwargs,
        )

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        found = [int(z) for z in self._map_elements(elements)]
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
        # alpha = lam / (2 R^2) with R = exp(raw_radius).
        radius = torch.exp(self.raw_radius[index])
        params["alpha"] = self.lam / (2.0 * radius**2)
        return params

    def _context(self, atoms):
        # relax() reads the numpy tables; sync them with the parameters.
        self._install()
        system, nbrs, params = PQEq._context(self, atoms)
        if (
            self.implicit
            and self.training
            and torch.is_grad_enabled()
            and getattr(self, "_allow_implicit", True)
        ):
            params = self._implicit_state(system, nbrs, params)
        return system, nbrs, params

    def _implicit_state(self, system, nbrs, params) -> dict[str, Any]:
        """Attach ``dx*/dtheta`` to the relaxed charges and shells.

        Returns ``params`` with ``charges`` / ``displacement`` replaced by
        ``x* + S (theta - theta.detach())``, equal in value to ``x*``, so
        any derivative with respect to the parameters picks up the
        response ``S`` of the joint minimum.
        """
        thetas = [p for p in self._trainable() if p.requires_grad]
        if not thetas:
            return params
        charges = params["charges"]
        displacement = params["displacement"]
        n = int(charges.shape[0])
        if n == 0:
            return params
        state = torch.cat([charges, displacement.reshape(-1)])
        state = state.detach().clone().requires_grad_(True)
        # Fresh parameter tables: the double backward below frees the
        # saved tensors of its graph, which must not be the graph of
        # ``params`` that the caller differentiates afterwards.
        trial = dict(params)
        trial.update(self.element_parameters(system.elements))
        trial["charges"] = state[:n]
        trial["displacement"] = state[n:].reshape(n, 3)
        method = self.implicit_solver
        if method == "auto":
            dense = 4 * n <= self.implicit_dense_max_size
            method = "dense" if dense else "minres"
        with torch.enable_grad():
            energy = self.total_energy(system, nbrs, trial).sum()
            if method == "dense":
                sensitivity = _dense_sensitivity(energy, state, thetas, n)
            else:
                sensitivity = self._minres_sensitivity(
                    energy, state, thetas, system, params
                )
        theta = torch.cat([p.reshape(-1) for p in thetas])
        delta = sensitivity.T @ (theta - theta.detach())
        out = dict(params)
        out["charges"] = charges + delta[:n]
        out["displacement"] = displacement + delta[n:].reshape(n, 3)
        return out

    def _minres_sensitivity(
        self, energy, state, thetas, system, params
    ) -> torch.Tensor:
        """``S^T (P, 4N)`` by MINRES on Hessian-vector products."""
        gradients = torch.autograd.grad(
            energy, [state, *thetas], create_graph=True
        )
        gradient = gradients[0]
        explicit = torch.cat([g.reshape(-1) for g in gradients[1:]])
        count = int(explicit.shape[0])
        # B^T (P, 4N): one batched backward over the P parameters.
        (mixed,) = torch.autograd.grad(
            explicit,
            state,
            grad_outputs=torch.eye(
                count, dtype=state.dtype, device=state.device
            ),
            is_grads_batched=True,
            retain_graph=True,
            allow_unused=True,
            materialize_grads=True,
        )

        def hvp(vectors: torch.Tensor) -> torch.Tensor:
            (product,) = torch.autograd.grad(
                gradient,
                state,
                grad_outputs=vectors,
                is_grads_batched=True,
                retain_graph=True,
            )
            return product

        precondition = self._preconditioner(system, params)
        return _projected_minres(hvp, -mixed.detach(), precondition)

    def _preconditioner(self, system, params: dict[str, Any]) -> Any:
        """Constraint preconditioner for :func:`_projected_minres`.

        Block diagonal: the ``N x N`` charge block ``A = J + ke M_cc`` (the
        matrix :meth:`relax` solves with) is solved exactly under
        ``sum dq = 0``; each shell gets ``1 / k`` with ``k`` the spring
        plus own-pair curvature that :meth:`relax` preconditions with.
        Returns ``r -> z`` with ``c^T z = 0``; ``z`` is symmetric positive
        definite in ``r`` on that subspace (Jacobi on the charges if
        ``A`` is not positive definite).
        """
        atoms, charges, displacement = self._numpy_state(system, params)
        n = len(atoms)
        matrix = self._relax_frame(atoms)["matrix"].copy()
        _, shell = self._shell_step(atoms, displacement, charges)
        dtype, device = self._placement.dtype, self._placement.device
        stiffness = torch.as_tensor(
            np.repeat(np.abs(shell[:, 0, 0]), 3), dtype=dtype, device=device
        )
        # A + t 1 1^T gives the same constrained solve (sum dz = 0) and
        # lifts the rank-one Ewald background that makes A indefinite.
        shift = float(np.abs(np.diag(matrix)).mean())
        for _ in range(4):
            block = torch.as_tensor(
                matrix + shift, dtype=dtype, device=device
            )
            factor, info = torch.linalg.cholesky_ex(block)
            if int(info) == 0:
                break
            shift *= 10.0
        ones = torch.ones((n, 1), dtype=dtype, device=device)
        if int(info) == 0:

            def solve(rows: torch.Tensor) -> torch.Tensor:
                return torch.cholesky_solve(rows.T, factor).T

        else:
            inverse = 1.0 / torch.abs(torch.diagonal(block))

            def solve(rows: torch.Tensor) -> torch.Tensor:
                return rows * inverse

        response = solve(ones.T)[0]
        total = response.sum()

        def precondition(residual: torch.Tensor) -> torch.Tensor:
            z = solve(residual[:, :n])
            z = z - (z.sum(dim=1) / total)[:, None] * response
            return torch.cat([z, residual[:, n:] / stiffness], dim=1)

        return precondition


def _dense_sensitivity(
    energy: torch.Tensor,
    state: torch.Tensor,
    thetas: Sequence[torch.Tensor],
    n: int,
) -> torch.Tensor:
    """``S^T (P, 4N)`` from the explicit bordered (KKT) matrix.

    ``H`` and ``B`` come from one batched double backward over the ``4N``
    state entries; ``torch.linalg.solve`` does not need ``H`` to be
    positive definite.  ``O(N^3)``, faster than MINRES for small cells.
    """
    size = int(state.shape[0])
    (gradient,) = torch.autograd.grad(energy, state, create_graph=True)
    rows = torch.autograd.grad(
        gradient,
        [state, *thetas],
        grad_outputs=torch.eye(size, dtype=state.dtype, device=state.device),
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
    return torch.linalg.solve(bordered, rhs)[:size].detach().T


def _projected_minres(
    hvp: Any,
    rhs: torch.Tensor,
    precondition: Any,
    *,
    rtol: float = 1e-9,
) -> torch.Tensor:
    """Solve ``H S + c mu = rhs``, ``c^T S = 0`` for every row of ``rhs``.

    ``hvp`` maps a batch ``(P, 4N)`` of vectors to ``H v``; ``c`` is the
    total-charge constraint.  Preconditioned MINRES (Paige and Saunders,
    1975; the recurrence of ``scipy.sparse.linalg.minres``) with a
    constraint preconditioner ``precondition`` whose output satisfies
    ``c^T z = 0``: every Krylov vector is feasible and the ``c`` part of
    the residual is the multiplier.  MINRES, not CG, because the joint
    Hessian of a PQEq minimum need not be positive definite on that
    subspace (small periodic cells).  No ``4N x 4N`` matrix is formed.
    """

    def keep(active: torch.Tensor, new: torch.Tensor, old: torch.Tensor):
        mask = active if new.dim() == 1 else active[:, None]
        return torch.where(mask, new, old)

    batch = int(rhs.shape[0])
    zeros = rhs.new_zeros(batch)
    solution = torch.zeros_like(rhs)
    r1 = rhs.clone()
    r2 = rhs.clone()
    y = precondition(r1)
    beta1 = torch.sqrt(torch.clamp((r1 * y).sum(dim=1), min=0.0))
    beta, old_beta = beta1.clone(), zeros.clone()
    dbar, epsilon = zeros.clone(), zeros.clone()
    phibar = beta1.clone()
    cs, sn = -torch.ones_like(beta1), zeros.clone()
    w = torch.zeros_like(rhs)
    w2 = torch.zeros_like(rhs)
    tiny = torch.finfo(rhs.dtype).tiny
    for iteration in range(4 * int(rhs.shape[1])):
        active = (phibar > rtol * beta1) & (beta > tiny)
        if not bool(active.any()):
            break
        safe_beta = torch.where(active, beta, 1.0)
        v = y / safe_beta[:, None]
        y_new = hvp(v)
        if iteration > 0:
            ratio = beta / torch.where(active, old_beta, 1.0)
            y_new = y_new - ratio[:, None] * r1
        alpha = (v * y_new).sum(dim=1)
        y_new = y_new - (alpha / safe_beta)[:, None] * r2
        r1_new, r2_new = r2, y_new
        y_pre = precondition(r2_new)
        beta_new = torch.sqrt(torch.clamp((r2_new * y_pre).sum(dim=1), 0.0))
        delta = cs * dbar + sn * alpha
        gbar = sn * dbar - cs * alpha
        epsilon_new = sn * beta_new
        dbar_new = -cs * beta_new
        gamma = torch.clamp(torch.sqrt(gbar**2 + beta_new**2), min=tiny)
        cs_new, sn_new = gbar / gamma, beta_new / gamma
        phi = cs_new * phibar
        w_new = (v - epsilon[:, None] * w2 - delta[:, None] * w) / gamma[
            :, None
        ]
        solution = keep(active, solution + phi[:, None] * w_new, solution)
        w2 = keep(active, w, w2)
        w = keep(active, w_new, w)
        r1 = keep(active, r1_new, r1)
        r2 = keep(active, r2_new, r2)
        y = keep(active, y_pre, y)
        old_beta = keep(active, beta, old_beta)
        beta = keep(active, beta_new, beta)
        epsilon = keep(active, epsilon_new, epsilon)
        dbar = keep(active, dbar_new, dbar)
        cs = keep(active, cs_new, cs)
        sn = keep(active, sn_new, sn)
        phibar = keep(active, sn_new * phibar, phibar)
    return solution.detach()


class CoulombTorch(Coulomb, TorchPotential):
    """Fixed-charge Coulomb potential with trainable per-element charges."""

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        charges: dict[int, float] | float = 0.0,
        *,
        solver: Any = "auto",
        cutoff: float = 10.0,
        alpha: float = 0.2,
        ewald_accuracy: float = 1e-6,
        pme_threshold: int = 512,
        pme_grid_spacing: float | None = None,
        skin: float = 0.0,
        builder: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        self.elements = sorted({int(z) for z in species})
        if isinstance(charges, dict):
            init_map = {z: float(charges[z]) for z in self.elements}
        else:
            init_map = {z: float(charges) for z in self.elements}
        nn.Module.__init__(self)
        Coulomb.__init__(
            self,
            charges=init_map,
            solver=solver,
            cutoff=cutoff,
            alpha=alpha,
            ewald_accuracy=ewald_accuracy,
            pme_threshold=pme_threshold,
            pme_grid_spacing=pme_grid_spacing,
            skin=skin,
            builder=builder,
            element_map=element_map,
            backend="torch",
            dtype=dtype,
        )
        init_arr = np.array([init_map[z] for z in self.elements], dtype=float)
        self.charges_param = nn.Parameter(
            torch.as_tensor(init_arr, dtype=dtype)
        )
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        found = [int(z) for z in self._map_elements(elements)]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"CoulombTorch was built for elements {self.elements}, "
                f"got {found}"
            )
        index = [self.elements.index(z) for z in found]
        return {"species_charges": self.charges_param[index]}

    def as_potential(self, **kwargs: Any) -> Coulomb:
        q_map = {
            z: float(v)
            for z, v in zip(
                self.elements,
                self.charges_param.detach().cpu().tolist(),
                strict=True,
            )
        }
        options: dict[str, Any] = {
            "ewald_accuracy": self._ewald.accuracy,
            "pme_threshold": self.pme_threshold,
            "pme_grid_spacing": self._pme.grid_spacing,
            "skin": self.skin,
            "builder": self.builder,
            "element_map": self._element_map,
        }
        options.update(kwargs)
        return Coulomb(
            charges=q_map,
            solver=self.solver,
            cutoff=self.cutoff,
            alpha=self.alpha,
            ke=self.ke,
            **options,
        )
