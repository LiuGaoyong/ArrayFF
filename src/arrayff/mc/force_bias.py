"""Force-bias and time-stamped Monte Carlo moves.

``ForceBiasMove`` draws component-wise displacements from the exponential
proposal of Pangali / Dereli / Timonova / Neyts & Bogaerts (Theor. Chem. Acc.
132, 1320, 2013), eqs. 12–13::

    gamma = lambda * beta * F * Delta,   lambda = 1/2

``TimeStampedMove`` implements the time-stamped force-bias Monte Carlo (tfMC)
formalism of Mees et al. (Phys. Rev. B 85, 134301, 2012), eqs. 11 and 23–26:

* displacements are drawn from the normalized conditional density of eq. 11
  (whose ``gamma -> 0`` limit is the triangular density ``1 - |xi|`` with
  ``<|xi|> = 1/3``);
* each atom's maximum displacement scales as
  ``Delta_i = Delta * (m_min / m_i) ** mass_exponent`` (default ``0.5``,
  eq. 23; set ``0.25`` for the harmonic-curvature scaling of Bal & Neyts);
* the mean simulated timestep (eq. 26) is
  ``<dt> = Delta / 3 * sqrt(pi * m_min / (2 kT))``.

Uniform acceptance (the default) satisfies detailed balance only for a small
``Delta``.  ``acceptance="metropolis"`` restores it for any step with the
proposal ratio.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian

from arrayff.mc.moves import Move

__all__ = [
    "ForceBiasMove",
    "TimeStampedMove",
    "log_mees_proposal",
    "log_proposal",
    "sample_mees_xi",
    "sample_xi",
]


def sample_xi(gamma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw ``xi`` in ``[-1, 1]`` from ``q(xi) ∝ exp(gamma * xi)``.

    ``gamma == 0`` is uniform.  The inverse CDF is stable for large ``|gamma|``,
    where the draw collapses onto ``sign(gamma)``.
    """
    gamma = np.asarray(gamma, dtype=float)
    if not np.all(np.isfinite(gamma)):
        raise ValueError("gamma must be finite")
    uniform = rng.random(gamma.shape)
    xi = np.empty(gamma.shape, dtype=float)
    small = np.abs(gamma) < 1e-8
    xi[small] = 2.0 * uniform[small] - 1.0
    if not np.any(~small):
        return xi
    sign = np.sign(gamma[~small])
    magnitude = np.abs(gamma[~small])
    draw = uniform[~small]
    huge = magnitude > 20.0
    sampled = np.empty(magnitude.shape, dtype=float)
    if np.any(huge):
        logged = np.log(np.maximum(draw[huge], 1e-300))
        sampled[huge] = 1.0 + logged / magnitude[huge]
    normal = ~huge
    if np.any(normal):
        # xi = -1 + log((1-u) + u exp(2|g|)) / |g|, then flip with sign(g).
        two_g = 2.0 * magnitude[normal]
        mixed = (1.0 - draw[normal]) + draw[normal] * np.exp(two_g)
        sampled[normal] = -1.0 + np.log(mixed) / magnitude[normal]
    xi[~small] = sign * np.clip(sampled, -1.0, 1.0)
    return xi


def log_proposal(xi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Log density of :func:`sample_xi` (same shape as ``xi``)."""
    xi = np.asarray(xi, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if not np.all(np.isfinite(gamma)):
        raise ValueError("gamma must be finite")
    out = np.empty(gamma.shape, dtype=float)
    small = np.abs(gamma) < 1e-8
    out[small] = np.log(0.5) + gamma[small] * xi[small]
    if np.any(~small):
        magnitude = np.abs(gamma[~small])
        # log(2 sinh|g|) = |g| + log1p(-exp(-2|g|))
        log_norm = magnitude + np.log1p(-np.exp(-2.0 * magnitude))
        out[~small] = np.log(magnitude) - log_norm + gamma[~small] * xi[~small]
    return out


def _mees_density(xi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Normalized density of Mees et al. (2012), eq. 11, for ``xi`` in [-1, 1].

    Written in overflow-free form::

        P(xi; g) = exp(2 * min(g * xi, 0))
                   * (1 - exp(-2 |g| (1 - |xi|))) / (1 - exp(-2 |g|))
    """
    xi = np.asarray(xi, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    out = np.empty(gamma.shape, dtype=float)
    small = np.abs(gamma) < 1e-8
    if np.any(small):
        out[small] = np.maximum(1.0 - np.abs(xi[small]), 0.0)
    if np.any(~small):
        g = gamma[~small]
        x = xi[~small]
        ag = np.abs(g)
        u = np.maximum(1.0 - np.abs(x), 0.0)
        ratio = np.expm1(-2.0 * ag * u) / np.expm1(-2.0 * ag)
        out[~small] = np.exp(2.0 * np.minimum(g * x, 0.0)) * ratio
    return out


def sample_mees_xi(gamma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw ``xi`` in ``[-1, 1]`` from Mees et al. (2012), eq. 11.

    Uses vectorized rejection sampling on ``[-1, 1] x [0, 1]`` (mean
    acceptance rate is exactly ``1/2`` for every ``gamma`` since ``P <= 1``
    and ``integral_{-1}^1 P(xi) dxi = 1``).
    """
    gamma = np.asarray(gamma, dtype=float)
    if not np.all(np.isfinite(gamma)):
        raise ValueError("gamma must be finite")
    out = np.empty(gamma.shape, dtype=float)
    pending = np.ones(gamma.shape, dtype=bool)
    while np.any(pending):
        idx = np.where(pending)
        g = gamma[idx]
        trial = rng.uniform(-1.0, 1.0, size=g.shape)
        height = rng.random(size=g.shape)
        accepted = height < _mees_density(trial, g)
        if np.any(accepted):
            acc_idx = tuple(axis[accepted] for axis in idx)
            out[acc_idx] = trial[accepted]
            pending[acc_idx] = False
    return out


def log_mees_proposal(xi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Log density of :func:`sample_mees_xi` (Mees et al., 2012, eq. 11)."""
    xi = np.asarray(xi, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if not np.all(np.isfinite(gamma)):
        raise ValueError("gamma must be finite")
    out = np.empty(gamma.shape, dtype=float)
    small = np.abs(gamma) < 1e-8
    if np.any(small):
        u = np.maximum(1.0 - np.abs(xi[small]), 1e-300)
        out[small] = np.log(u)
    if np.any(~small):
        g = gamma[~small]
        x = xi[~small]
        ag = np.abs(g)
        u = np.maximum(1.0 - np.abs(x), 1e-300)
        ratio = np.maximum(
            np.expm1(-2.0 * ag * u) / np.expm1(-2.0 * ag), 1e-300
        )
        out[~small] = 2.0 * np.minimum(g * x, 0.0) + np.log(ratio)
    return out


def _mean_timestep(delta: float, mass_min: float, beta: float) -> float:
    """Eq. 15, in ASE time units (Å √(u/eV))."""
    return (delta / 3.0) * np.sqrt(np.pi * mass_min * beta / 2.0)


def _fixed_dof_mask(
    atoms: Atoms, *, strict_constraints: bool = False
) -> np.ndarray | None:
    """Return ``(N, 3)`` boolean mask of pinned Cartesian DOFs, or ``None``.

    Supports :class:`ase.constraints.FixAtoms` and
    :class:`ase.constraints.FixCartesian`. Raises :class:`ValueError` on
    non-Cartesian constraints when ``strict_constraints=True`` so Metropolis
    detailed balance is never silently violated.
    """
    mask: np.ndarray | None = None
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            if mask is None:
                mask = np.zeros((len(atoms), 3), dtype=bool)
            mask[constraint.get_indices(), :] = True
        elif isinstance(constraint, FixCartesian):
            if mask is None:
                mask = np.zeros((len(atoms), 3), dtype=bool)
            c_idx = np.asarray(constraint.index, dtype=int).reshape(-1)
            # In ASE FixCartesian, True in ``constraint.mask`` means fixed.
            c_mask = np.asarray(constraint.mask, dtype=bool).reshape(-1, 3)
            if c_mask.shape[0] == 1 and len(c_idx) > 1:
                mask[c_idx, :] |= c_mask[0]
            else:
                mask[c_idx, :] |= c_mask
        elif strict_constraints:
            raise ValueError(
                f"ForceBiasMove(acceptance='metropolis') does not support "
                f"constraint {type(constraint).__name__}; only FixAtoms and "
                "FixCartesian preserve Cartesian detailed balance."
            )
    return mask


def _fixed_mask(atoms: Atoms) -> np.ndarray | None:
    """Boolean mask of atoms pinned along all 3 axes."""
    dof = _fixed_dof_mask(atoms, strict_constraints=False)
    if dof is None:
        return None
    return np.all(dof, axis=1)


class ForceBiasMove(Move):
    """Move every atom together, biased by the Cartesian forces.

    Parameters
    ----------
    delta:
        Maximum displacement along one Cartesian axis (Å).  Uniform acceptance
        is only correct when this is small compared with the curvature scale.
    lambda_:
        Bias strength.  The literature value is ``1/2``.
    acceptance:
        ``"uniform"`` always accepts (Dereli / Timonova / Mees).
        ``"metropolis"`` multiplies by the forward/reverse proposal ratio.
    """

    def __init__(
        self,
        delta: float,
        lambda_: float = 0.5,
        *,
        acceptance: str = "uniform",
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if delta <= 0.0:
            raise ValueError("delta must be positive")
        if lambda_ < 0.0:
            raise ValueError("lambda_ must be non-negative")
        if acceptance not in ("uniform", "metropolis"):
            raise ValueError(
                "acceptance must be 'uniform' or 'metropolis', "
                f"got {acceptance!r}"
            )
        self.delta = float(delta)
        self.lambda_ = float(lambda_)
        self.acceptance = acceptance

    #: The sampler evaluates energy and forces of the trial together and
    #: keeps the forces for the next proposal.
    needs_forces = True

    @property
    def uniform_acceptance(self) -> bool:
        return self.acceptance == "uniform"

    def _gamma(
        self, forces: np.ndarray, beta: float, delta: np.ndarray
    ) -> np.ndarray:
        return self.lambda_ * beta * forces * delta

    def _deltas(self, atoms: Atoms) -> np.ndarray:
        return np.full((len(atoms), 1), self.delta)

    def _sample_xi(
        self, gamma: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        return sample_xi(gamma, rng)

    def _log_proposal(self, xi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        return log_proposal(xi, gamma)

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        if ensemble is None:
            raise ValueError("ForceBiasMove needs the sampler (for forces)")
        if len(atoms) == 0:
            return None
        fixed_dof = _fixed_dof_mask(
            atoms, strict_constraints=(self.acceptance == "metropolis")
        )
        if fixed_dof is not None and bool(np.all(fixed_dof)):
            return None
        fixed_atoms = (
            np.all(fixed_dof, axis=1) if fixed_dof is not None else None
        )
        forces = ensemble._forces()
        beta = float(ensemble.beta)
        delta, lightest = self._deltas_and_lightest(atoms, fixed_atoms)
        gamma = self._gamma(forces, beta, delta)
        xi = self._sample_xi(gamma, rng)
        displacement = xi * delta
        if fixed_dof is not None:
            xi[fixed_dof] = 0.0
            displacement[fixed_dof] = 0.0
        previous = atoms.positions.copy()
        prev_time = float(getattr(ensemble, "time", 0.0))
        trial_pos = previous + displacement
        only_cartesian = all(
            isinstance(c, (FixAtoms, FixCartesian)) for c in atoms.constraints
        )
        atoms.set_positions(trial_pos, apply_constraint=False)
        if atoms.pbc.any():
            atoms.wrap()
            if fixed_dof is not None:
                # Only retain periodic wrapping for atoms whose wrap shift
                # leaves all of their fixed Cartesian axes invariant; on
                # triclinic cells a lattice shift can couple into fixed axes
                # of partial FixCartesian atoms and would teleport them.
                shift = atoms.positions - trial_pos
                bad_wrap = np.any(
                    fixed_dof & (np.abs(shift) > 1e-12), axis=1
                )
                if np.any(bad_wrap):
                    atoms.positions[bad_wrap] = trial_pos[bad_wrap]
                atoms.positions[fixed_dof] = previous[fixed_dof]
        if not only_cartesian:
            target = atoms.positions.copy()
            atoms.set_positions(previous, apply_constraint=False)
            atoms.set_positions(target)
            if fixed_dof is not None:
                atoms.positions[fixed_dof] = previous[fixed_dof]
        self._advance_time(ensemble, atoms, beta, lightest)
        return {
            "positions": previous,
            "xi": xi,
            "gamma": gamma,
            "delta": delta,
            "fixed": fixed_dof,
            "ensemble": ensemble,
            "prev_time": prev_time,
        }

    def _deltas_and_lightest(
        self, atoms: Atoms, fixed: np.ndarray | None
    ) -> tuple[Any, float | None]:
        del fixed
        return self._deltas(atoms), None

    def _advance_time(
        self,
        ensemble: Any,
        atoms: Atoms,
        beta: float,
        lightest: float | None = None,
    ) -> None:
        return None

    def revert(self, atoms: Atoms, trial: Any) -> None:
        atoms.set_positions(trial["positions"], apply_constraint=False)
        ens = trial.get("ensemble")
        if ens is not None and "prev_time" in trial:
            ens.time = float(trial["prev_time"])

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        if self.acceptance == "uniform":
            return 0.0
        forces = ensemble._trial_forces()
        gamma_new = self._gamma(forces, float(ensemble.beta), trial["delta"])
        forward = self._log_proposal(trial["xi"], trial["gamma"])
        reverse = self._log_proposal(-trial["xi"], gamma_new)
        diff = reverse - forward
        fixed = trial.get("fixed")
        if fixed is not None:
            diff = diff[~fixed]
        return float(diff.sum())


class TimeStampedMove(ForceBiasMove):
    """Mees et al. (2012) time-stamped force-bias move (eqs. 11, 23–26).

    Draws displacements from eq. 11 so ``<|xi|> ~ 1/3`` matches the mean
    timestep of eq. 26 (``<dt> = Delta / 3 * sqrt(pi * m_min / (2 kT))``).
    Per-atom maximum displacements scale as
    ``Delta_i = Delta * (m_min / m_i) ** mass_exponent`` (default ``0.5``
    per eq. 23; pass ``0.25`` for harmonic-curvature scaling).
    """

    def __init__(
        self,
        delta: float,
        lambda_: float = 0.5,
        *,
        acceptance: str = "uniform",
        mass_exponent: float = 0.5,
        weight: float = 1.0,
    ) -> None:
        super().__init__(
            delta, lambda_=lambda_, acceptance=acceptance, weight=weight
        )
        if mass_exponent < 0.0:
            raise ValueError("mass_exponent must be non-negative")
        self.mass_exponent = float(mass_exponent)

    def _sample_xi(
        self, gamma: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        return sample_mees_xi(gamma, rng)

    def _log_proposal(self, xi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        return log_mees_proposal(xi, gamma)

    @staticmethod
    def _lightest_mass(
        atoms: Atoms,
        masses: np.ndarray | None = None,
        fixed: np.ndarray | None = None,
    ) -> float:
        if masses is None:
            masses = np.asarray(atoms.get_masses(), dtype=float)
        if fixed is None:
            fixed = _fixed_mask(atoms)
        if fixed is not None and not bool(np.all(fixed)):
            return float(masses[~fixed].min())
        return float(masses.min())

    def _deltas_and_lightest(
        self, atoms: Atoms, fixed: np.ndarray | None
    ) -> tuple[np.ndarray, float]:
        masses = np.asarray(atoms.get_masses(), dtype=float)
        if np.any(masses <= 0.0):
            raise ValueError("atomic masses must be positive")
        lightest = self._lightest_mass(atoms, masses=masses, fixed=fixed)
        scaled = self.delta * (lightest / masses) ** self.mass_exponent
        return scaled[:, None], lightest

    def _deltas(self, atoms: Atoms) -> np.ndarray:
        return self._deltas_and_lightest(atoms, _fixed_mask(atoms))[0]

    def _advance_time(
        self,
        ensemble: Any,
        atoms: Atoms,
        beta: float,
        lightest: float | None = None,
    ) -> None:
        if lightest is None:
            lightest = self._lightest_mass(atoms)
        step = _mean_timestep(self.delta, lightest, beta)
        ensemble.time = float(getattr(ensemble, "time", 0.0)) + float(step)
