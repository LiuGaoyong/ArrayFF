"""Force-bias and time-stamped Monte Carlo moves.

The component-wise proposal follows Neyts and Bogaerts (Theor. Chem. Acc.
132, 1320, 2013), eqs. 12–13::

    gamma = lambda * beta * F * Delta,   lambda = 1/2

and the time-stamped variant follows Mees et al. (Phys. Rev. B 85, 134301,
2012) via the same review, eqs. 14–15: the lightest atom moves by at most
``Delta`` and heavier atoms by ``Delta * (m_min / m) ** 0.25``.  The mean
simulated timestep is

    <dt> = Delta / 3 * sqrt(pi * m_min / (2 kT)).

Uniform acceptance (the default) satisfies detailed balance only for a small
``Delta``.  ``acceptance="metropolis"`` restores it for any step with the
Pangali bias ratio.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from arrayff.mc.moves import Move

__all__ = ["ForceBiasMove", "TimeStampedMove"]


def sample_xi(gamma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw ``xi`` in ``[-1, 1]`` from ``q(xi) ∝ exp(gamma * xi)``.

    ``gamma == 0`` is uniform.  The inverse CDF is stable for large ``|gamma|``,
    where the draw collapses onto ``sign(gamma)``.
    """
    gamma = np.asarray(gamma, dtype=float)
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
    out = np.empty(gamma.shape, dtype=float)
    small = np.abs(gamma) < 1e-8
    out[small] = np.log(0.5) + gamma[small] * xi[small]
    if np.any(~small):
        magnitude = np.abs(gamma[~small])
        # log(2 sinh|g|) = |g| + log1p(-exp(-2|g|))
        log_norm = magnitude + np.log1p(-np.exp(-2.0 * magnitude))
        out[~small] = np.log(magnitude) - log_norm + gamma[~small] * xi[~small]
    return out


def _mean_timestep(delta: float, mass_min: float, beta: float) -> float:
    """Eq. 15, in ASE time units (Å √(u/eV))."""
    return (delta / 3.0) * np.sqrt(np.pi * mass_min * beta / 2.0)


def _fixed_mask(atoms: Atoms) -> np.ndarray | None:
    """Boolean mask of atoms pinned by ASE ``FixAtoms`` constraints."""
    mask: np.ndarray | None = None
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            if mask is None:
                mask = np.zeros(len(atoms), dtype=bool)
            mask[constraint.get_indices()] = True
    return mask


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

    def propose(
        self, atoms: Atoms, rng: np.random.Generator, ensemble: Any = None
    ) -> Any:
        if ensemble is None:
            raise ValueError("ForceBiasMove needs the sampler (for forces)")
        if len(atoms) == 0:
            return None
        fixed = _fixed_mask(atoms)
        if fixed is not None and bool(np.all(fixed)):
            return None
        forces = ensemble._forces()
        beta = float(ensemble.beta)
        delta = self._deltas(atoms)
        gamma = self._gamma(forces, beta, delta)
        xi = sample_xi(gamma, rng)
        displacement = xi * delta
        if fixed is not None:
            xi[fixed] = 0.0
            displacement[fixed] = 0.0
        previous = atoms.positions.copy()
        atoms.set_positions(previous + displacement)
        if atoms.pbc.any():
            atoms.wrap()
            if fixed is not None:
                atoms.positions[fixed] = previous[fixed]
        self._advance_time(ensemble, atoms, beta)
        return {
            "positions": previous,
            "xi": xi,
            "gamma": gamma,
            "delta": delta,
            "fixed": fixed,
        }

    def _advance_time(self, ensemble: Any, atoms: Atoms, beta: float) -> None:
        return None

    def revert(self, atoms: Atoms, trial: Any) -> None:
        atoms.set_positions(trial["positions"])

    def log_bias(self, trial: Any, ensemble: Any) -> float:
        if self.acceptance == "uniform":
            return 0.0
        forces = ensemble._trial_forces()
        gamma_new = self._gamma(forces, float(ensemble.beta), trial["delta"])
        forward = log_proposal(trial["xi"], trial["gamma"])
        reverse = log_proposal(-trial["xi"], gamma_new)
        diff = reverse - forward
        fixed = trial.get("fixed")
        if fixed is not None:
            diff = diff[~fixed]
        return float(diff.sum())


class TimeStampedMove(ForceBiasMove):
    """Mass-scaled force-bias move that accumulates a simulated time.

    ``Delta_i = Delta * (m_min / m_i) ** 0.25``.  Every proposal adds the mean
    timestep of eq. 15 to ``ensemble.time`` (rejected Metropolis trials keep
    it, matching a clock that advances with the attempt).
    """

    @staticmethod
    def _lightest_mass(atoms: Atoms) -> float:
        masses = np.asarray(atoms.get_masses(), dtype=float)
        fixed = _fixed_mask(atoms)
        if fixed is not None and not bool(np.all(fixed)):
            return float(masses[~fixed].min())
        return float(masses.min())

    def _deltas(self, atoms: Atoms) -> np.ndarray:
        masses = np.asarray(atoms.get_masses(), dtype=float)
        lightest = self._lightest_mass(atoms)
        scaled = self.delta * (lightest / masses) ** 0.25
        return scaled[:, None]

    def _advance_time(self, ensemble: Any, atoms: Atoms, beta: float) -> None:
        step = _mean_timestep(self.delta, self._lightest_mass(atoms), beta)
        ensemble.time = float(getattr(ensemble, "time", 0.0)) + float(step)
