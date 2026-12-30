"""Metropolis samplers as :class:`ase.optimize.optimize.Dynamics` objects.

``NVT``, ``NPT``, ``NVE`` and ``GrandCanonical`` share one loop: one
:meth:`step` is one move, ``run`` / ``irun`` / ``attach`` / ``trajectory`` /
``logfile`` work as they do for ``ase.md``.  ``run`` still returns an
:class:`~arrayff.mc.observables.MCRunResult`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.optimize.optimize import Dynamics
from ase.units import kB

from arrayff.mc.local import LocalEnergy
from arrayff.mc.moves import (
    DisplacementMove,
    InsertDeleteMove,
    TransmutationMove,
    VolumeMove,
    _parse_z,
)
from arrayff.mc.observables import MCRunResult

__all__ = [
    "GrandCanonical",
    "MonteCarlo",
    "NPT",
    "NVE",
    "NVT",
    "SemiGrandCanonical",
]


def _cell_volume(atoms: Atoms) -> float:
    """Cell volume, or ``0.0`` when no (full) cell is defined."""
    return float(atoms.get_volume()) if atoms.cell.rank == 3 else 0.0


def _resolve_potential(potential: Any) -> Any:
    """Return a :class:`PotentialBase` from a spec / calculator / potential."""
    from ase.calculators.calculator import Calculator

    from arrayff.models.base import PotentialBase
    from arrayff.models.registry import build_potential

    if isinstance(potential, str):
        potential = build_potential(potential)
    if isinstance(potential, PotentialBase):
        return potential
    inner = getattr(potential, "potential", None)
    if isinstance(inner, PotentialBase):
        return inner
    if isinstance(potential, Calculator):
        from arrayff.models.external.base import ExternalASEPotential

        return ExternalASEPotential(potential)
    raise TypeError(
        "potential must be a spec string, a PotentialBase or an ASE "
        f"Calculator, got {type(potential).__name__}"
    )


class MonteCarlo(Dynamics):
    """Shared Metropolis loop; subclasses set the acceptance rule.

    Parameters
    ----------
    atoms:
        Initial configuration (copied, so the caller's object is untouched).
    potential:
        A spec string, a :class:`~arrayff.models.base.PotentialBase` or an
        ``ArrayFFCalculator``.
    moves:
        Move objects, picked with probability proportional to ``weight``.
    rng:
        Seed or ``numpy.random.Generator``.
    logfile, trajectory, loginterval:
        As for :class:`ase.optimize.optimize.Dynamics`.
    """

    def __init__(
        self,
        atoms: Atoms,
        potential: Any,
        *,
        moves,
        rng=None,
        logfile: Any = None,
        trajectory: Any = None,
        loginterval: int = 1,
    ) -> None:
        if not isinstance(atoms, Atoms):
            raise TypeError(f"Expected ase.Atoms, got {type(atoms).__name__}")
        if not moves:
            raise ValueError("at least one move is required")
        super().__init__(
            atoms.copy(),
            logfile=logfile,
            trajectory=trajectory,
            loginterval=loginterval,
        )
        self._potential = _resolve_potential(potential)
        self.rng = np.random.default_rng(rng)
        self.moves = list(moves)
        weights = np.array([move.weight for move in self.moves], dtype=float)
        self._probabilities = weights / weights.sum()
        self.accepted: dict[str, int] = {move.name: 0 for move in self.moves}
        self.attempted: dict[str, int] = {move.name: 0 for move in self.moves}
        self._local = LocalEnergy(self._potential)
        self._used_local = False
        self._current_forces: np.ndarray | None = None
        if any(getattr(move, "needs_forces", False) for move in self.moves):
            init_res = self._potential.evaluate(
                self.atoms, properties=("energy", "forces")
            )
            self.energy = float(init_res["energy"])
            self._current_forces = np.asarray(init_res["forces"], dtype=float)
        else:
            self.energy = float(self._potential.energy(self.atoms))
        self._pending_forces: np.ndarray | None = None
        self.time = 0.0
        self._last_move = "-"
        self._n_equil = 0
        self._record_interval = 1
        self._record_atoms = False
        self._records: dict[str, list] = self._fresh_records()
        self._sync_calc()

    def _fresh_records(self) -> dict[str, list]:
        return {
            "energies": [],
            "volumes": [],
            "n_atoms": [],
            "atoms": [],
            "demon": [],
            "time": [],
        }

    def _pick_move(self) -> Any:
        index = int(self.rng.choice(len(self.moves), p=self._probabilities))
        return self.moves[index]

    def _accept(self, move: Any, trial: Any, de: float) -> bool:
        if getattr(move, "uniform_acceptance", False):
            return True
        log_acceptance = self._log_acceptance(move, trial, de)
        return log_acceptance >= 0.0 or self.rng.random() < np.exp(
            log_acceptance
        )

    def _log_acceptance(self, move: Any, trial: Any, de: float) -> float:
        raise NotImplementedError

    def _forces(self) -> np.ndarray:
        """Forces of the current (accepted) configuration.

        Cached: after an accepted force-bias move the trial forces become
        the current ones, so a chain of such moves needs one potential
        evaluation per step.
        """
        if self._current_forces is None:
            result = self._potential.evaluate(
                self.atoms, properties=("forces",)
            )
            self._current_forces = np.asarray(result["forces"], dtype=float)
        return self._current_forces

    def _trial_forces(self) -> np.ndarray:
        """Forces of the applied trial (set by :meth:`_energy_change`)."""
        if self._pending_forces is None:
            raise RuntimeError("trial forces are only known during a step")
        return self._pending_forces

    def _energy_change(self, move: Any, trial: Any) -> float:
        """Energy difference of a trial that is already applied."""
        self._pending_forces = None
        if getattr(move, "needs_forces", False):
            # One evaluation gives the energy and the forces the next
            # proposal (or the reverse-move weight) needs.
            self._used_local = False
            result = self._potential.evaluate(
                self.atoms, properties=("energy", "forces")
            )
            self._pending_forces = np.asarray(result["forces"], dtype=float)
            return float(result["energy"]) - self.energy
        if self._local.applies(move):
            delta = self._local.try_delta(self.atoms, move, trial)
            if delta is not None:
                self._used_local = True
                return delta
        self._used_local = False
        return float(self._potential.energy(self.atoms)) - self.energy

    def step(self) -> None:
        """Perform one move and update the acceptance counters."""
        move = self._pick_move()
        self._last_move = move.name
        if self._local.applies(move):
            self._local.ensure(self.atoms)
        trial = move.propose(self.atoms, self.rng, self)
        self.attempted[move.name] += 1
        if trial is not None:
            delta = self._energy_change(move, trial)
            if self._accept(move, trial, delta):
                self.energy += delta
                self.accepted[move.name] += 1
                # Forces of the new state: known for force-bias moves,
                # unknown (recomputed on demand) otherwise.
                self._current_forces = self._pending_forces
                if self._used_local:
                    self._local.commit()
                else:
                    self._local.invalidate()
            else:
                move.revert(self.atoms, trial)
                self._local.discard()
            self._pending_forces = None

    def _record(self) -> None:
        done = self.nsteps
        if done <= self._n_equil:
            return
        if (done - self._n_equil) % self._record_interval != 0:
            return
        self._records["energies"].append(self.energy)
        self._records["volumes"].append(_cell_volume(self.atoms))
        self._records["n_atoms"].append(len(self.atoms))
        self._records["time"].append(float(getattr(self, "time", 0.0)))
        if isinstance(self, NVE):
            self._records["demon"].append(self.demon_energy)
        if self._record_atoms:
            self._records["atoms"].append(self.atoms.copy())

    def _sync_calc(self) -> None:
        """Expose the current state through ``atoms.calc`` (for observers).

        Forces are attached only when they are known for this exact state;
        otherwise ``get_forces()`` raises instead of returning zeros.
        """
        results: dict[str, Any] = {"energy": self.energy}
        forces = self._current_forces
        if forces is not None and len(forces) == len(self.atoms):
            results["forces"] = forces.copy()
        self.atoms.calc = SinglePointCalculator(self.atoms, **results)

    def todict(self) -> dict[str, Any]:
        return {
            "type": "monte-carlo",
            "mc-type": type(self).__name__,
        }

    def log(self, gradient: Any = None) -> None:
        if self.logfile is None:
            return
        self.logfile.write(
            f"{self.nsteps:8d}  {self.energy:18.8f}  {self._last_move}\n"
        )

    def irun(self, steps: int = 0):
        """Yield after every move; ``steps`` counts the moves still to do."""
        self.max_steps = self.nsteps + int(steps)
        if self.nsteps == 0:
            self.log()
            self.call_observers()
        yield False
        while self.nsteps < self.max_steps:
            self.step()
            self.nsteps += 1
            self._record()
            if self.observers:
                self._sync_calc()
            self.log()
            self.call_observers()
            yield self.nsteps >= self.max_steps
        if not self.observers:
            self._sync_calc()

    def run(
        self,
        steps: int,
        *,
        n_equil: int = 0,
        record_interval: int = 1,
        record_atoms: bool = False,
    ) -> MCRunResult:
        """Run ``steps + n_equil`` moves and return the recorded samples.

        ``n_equil`` warm-up moves are performed but not recorded.
        """
        if steps < 0 or n_equil < 0:
            raise ValueError("steps and n_equil must be non-negative")
        if record_interval < 1:
            raise ValueError("record_interval must be at least 1")
        self._n_equil = self.nsteps + n_equil
        self._record_interval = record_interval
        self._record_atoms = record_atoms
        self._records = self._fresh_records()
        for _ in self.irun(steps + n_equil):
            pass
        extra: dict[str, Any] = {"time": np.asarray(self._records["time"])}
        if isinstance(self, NVE):
            extra["demon_energy"] = np.asarray(self._records["demon"])
        return MCRunResult(
            energies=np.asarray(self._records["energies"]),
            volumes=np.asarray(self._records["volumes"]),
            n_atoms=np.asarray(self._records["n_atoms"], dtype=int),
            accepted=dict(self.accepted),
            attempted=dict(self.attempted),
            current_atoms=self.atoms.copy(),
            current_energy=self.energy,
            atoms_history=list(self._records["atoms"]),
            extra=extra,
        )


class NVT(MonteCarlo):
    """Canonical (NVT) Metropolis sampling."""

    def __init__(
        self,
        atoms: Atoms,
        potential: Any,
        temperature: float,
        *,
        max_step: float = 0.1,
        moves=None,
        rng=None,
        logfile: Any = None,
        trajectory: Any = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.beta = 1.0 / (kB * self.temperature)
        if moves is None:
            moves = [DisplacementMove(max_step)]
        super().__init__(
            atoms,
            potential,
            moves=moves,
            rng=rng,
            logfile=logfile,
            trajectory=trajectory,
        )

    def _log_acceptance(self, move: Any, trial: Any, de: float) -> float:
        return -self.beta * de + move.log_bias(trial, self)


class NPT(MonteCarlo):
    """Isothermal-isobaric (NPT) Metropolis sampling.

    ``pressure`` is expressed in eV/Å³ (see :mod:`ase.units`).
    """

    def __init__(
        self,
        atoms: Atoms,
        potential: Any,
        temperature: float,
        pressure: float,
        *,
        max_step: float = 0.1,
        max_dv: float = 1.0,
        moves=None,
        rng=None,
        logfile: Any = None,
        trajectory: Any = None,
    ) -> None:
        if atoms.cell.rank != 3:
            raise ValueError("NPT requires a 3D cell")
        if not atoms.pbc.all():
            raise ValueError(
                "NPT requires 3D periodic boundary conditions (pbc=True)"
            )
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.beta = 1.0 / (kB * self.temperature)
        self.pressure = float(pressure)
        if moves is None:
            moves = [DisplacementMove(max_step), VolumeMove(max_dv)]
        super().__init__(
            atoms,
            potential,
            moves=moves,
            rng=rng,
            logfile=logfile,
            trajectory=trajectory,
        )

    def _log_acceptance(self, move: Any, trial: Any, de: float) -> float:
        return -self.beta * de + move.log_bias(trial, self)


class _DefaultDeBroglieType:
    """Sentinel distinguishing omitted ``de_broglie`` from explicit ``1.0``."""

    def __repr__(self) -> str:
        return "1.0"


_DEFAULT_DE_BROGLIE = _DefaultDeBroglieType()


class GrandCanonical(MonteCarlo):
    """Grand-canonical (μVT) Metropolis sampling.

    ``chemical_potential`` is the ideal-gas chemical potential ``μ`` in eV and
    ``de_broglie`` the thermal wavelength ``Λ`` in Å.
    """

    def __init__(
        self,
        atoms: Atoms,
        potential: Any,
        temperature: float,
        chemical_potential: float | Mapping[int, float],
        *,
        elements,
        de_broglie: (
            float | Mapping[int, float] | None | _DefaultDeBroglieType
        ) = _DEFAULT_DE_BROGLIE,
        max_step: float = 0.1,
        min_n: int = 0,
        max_n: int | None = None,
        z_bounds: tuple[float, float] | None = None,
        moves=None,
        rng=None,
        logfile: Any = None,
        trajectory: Any = None,
    ) -> None:
        if atoms.cell.rank != 3:
            raise ValueError("grand-canonical sampling requires a 3D cell")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self._de_broglie: float | dict[int, float] | None = 1.0
        self._de_broglie_explicit = False
        if not isinstance(de_broglie, _DefaultDeBroglieType):
            self.de_broglie = de_broglie
        self.temperature = float(temperature)
        self.beta = 1.0 / (kB * self.temperature)
        if isinstance(chemical_potential, Mapping):
            self.chemical_potential: float | dict[int, float] = {
                int(k): float(v) for k, v in chemical_potential.items()
            }
        else:
            self.chemical_potential = float(chemical_potential)
        if moves is None:
            moves = [
                DisplacementMove(max_step),
                InsertDeleteMove(
                    elements, min_n=min_n, max_n=max_n, z_bounds=z_bounds
                ),
            ]
        super().__init__(
            atoms,
            potential,
            moves=moves,
            rng=rng,
            logfile=logfile,
            trajectory=trajectory,
        )

    @property
    def de_broglie(self) -> float | dict[int, float] | None:
        return self._de_broglie

    @de_broglie.setter
    def de_broglie(
        self, value: float | Mapping[int, float] | None
    ) -> None:
        if isinstance(value, Mapping):
            parsed_lam: dict[int, float] = {}
            for k, v in value.items():
                fv = float(v)
                if fv <= 0.0:
                    raise ValueError("de_broglie must be positive")
                parsed_lam[int(k)] = fv
            self._de_broglie = parsed_lam
            self._de_broglie_explicit = True
        elif value is None:
            self._de_broglie = None
            self._de_broglie_explicit = False
        else:
            fv = float(value)
            if fv <= 0.0:
                raise ValueError("de_broglie must be positive")
            self._de_broglie = fv
            self._de_broglie_explicit = True

    def _log_acceptance(self, move: Any, trial: Any, de: float) -> float:
        return -self.beta * de + move.log_bias(trial, self)


class NVE(MonteCarlo):
    """Microcanonical sampling with the Creutz demon algorithm.

    ``E_system + E_demon`` is conserved; ``⟨E_demon⟩ = kT``.
    """

    def __init__(
        self,
        atoms: Atoms,
        potential: Any,
        *,
        demon_energy: float = 0.0,
        max_step: float = 0.1,
        moves=None,
        rng=None,
        logfile: Any = None,
        trajectory: Any = None,
    ) -> None:
        if demon_energy < 0.0:
            raise ValueError("demon_energy must be non-negative")
        self.demon_energy = float(demon_energy)
        if moves is None:
            moves = [DisplacementMove(max_step)]
        super().__init__(
            atoms,
            potential,
            moves=moves,
            rng=rng,
            logfile=logfile,
            trajectory=trajectory,
        )

    def _accept(self, move: Any, trial: Any, de: float) -> bool:
        bias = float(move.log_bias(trial, self))
        if bias != 0.0:
            raise ValueError(
                f"NVE ensemble does not support biased move "
                f"{type(move).__name__} (log_bias={bias:.6g})"
            )
        if de <= self.demon_energy:
            self.demon_energy -= de
            return True
        return False


class SemiGrandCanonical(MonteCarlo):
    """Fixed-N semi-grand-canonical (N, Δμ, V, T) Metropolis sampling.

    Ideal for alloy surface segregation and redox stoichiometry equilibration
    at constant total atom count ``N`` using :class:`TransmutationMove`
    (with optional :class:`DisplacementMove` and :class:`LocalEnergy` updates).
    """

    def __init__(
        self,
        atoms: Atoms,
        potential: Any,
        temperature: float,
        chemical_potentials: Mapping[int | str, float],
        *,
        elements: Any = None,
        max_step: float = 0.1,
        transmute_weight: float = 1.0,
        disp_weight: float = 1.0,
        allowed_indices: Any = None,
        moves: Any = None,
        rng: Any = None,
        logfile: Any = None,
        trajectory: Any = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        mu_map = {_parse_z(k): float(v) for k, v in chemical_potentials.items()}
        if len(mu_map) < 2:
            raise ValueError(
                "SemiGrandCanonical requires at least two species in "
                "chemical_potentials"
            )
        self.temperature = float(temperature)
        self.beta = 1.0 / (kB * self.temperature)
        self.chemical_potentials: dict[int, float] = mu_map
        elems = (
            tuple(mu_map.keys())
            if elements is None
            else tuple(dict.fromkeys(_parse_z(e) for e in elements))
        )
        if moves is None:
            moves = []
            if disp_weight > 0.0 and max_step > 0.0:
                moves.append(
                    DisplacementMove(max_step, weight=float(disp_weight))
                )
            moves.append(
                TransmutationMove(
                    elems,
                    chemical_potentials=mu_map,
                    allowed_indices=allowed_indices,
                    weight=float(transmute_weight),
                )
            )
        super().__init__(
            atoms,
            potential,
            moves=moves,
            rng=rng,
            logfile=logfile,
            trajectory=trajectory,
        )

    def _log_acceptance(self, move: Any, trial: Any, de: float) -> float:
        return -self.beta * de + move.log_bias(trial, self)
