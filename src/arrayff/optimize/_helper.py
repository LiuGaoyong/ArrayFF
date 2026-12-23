import dataclasses as dc
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO

import ase.optimize
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_properties
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.mep.dimer import DimerTranslate, MinModeAtoms, MinModeTranslate
from ase.mep.neb import NEB, DyNEB
from ase.optimize.optimize import Dynamics, Optimizer
from ase.units import invcm
from ase.vibrations import Vibrations, VibrationsData

try:
    from ase.mep.neb import BaseNEB
except ImportError:
    # ASE 3.30 removed BaseNEB; NEB is the base class and DyNEB subclasses it.
    BaseNEB = NEB

_ERR_MSG = "Optimization failed because of infinite position."
_UNSUPPORTED_OPTIMIZERS = {"ODE12r"}
OPTIMIZE_METHODS: dict[str, type[Optimizer]] = {}
for k in ase.optimize.__all__:
    if k in _UNSUPPORTED_OPTIMIZERS:
        continue
    v = getattr(ase.optimize, k)
    if isinstance(v, type) and issubclass(v, Optimizer):
        OPTIMIZE_METHODS[k] = v


def _filter_spc_results(results: dict[str, object]) -> dict[str, object]:
    """Keep only standard ASE properties accepted by SinglePointCalculator."""
    return {k: v for k, v in results.items() if k in all_properties}


#: A calculator, an arrayff potential spec (``"emt"``, ``"lj+qeq"``) or a
#: zero-argument factory returning a calculator.
CalculatorLike = Calculator | str | Callable[[], Calculator]


def make_calculator(calc: CalculatorLike | None) -> Calculator | None:
    """Return a calculator instance for ``calc``.

    Strings are built with :class:`arrayff.interfaces.ase.ArrayFFCalculator`;
    factories (e.g. ``functools.partial(ArrayFFCalculator, "lj", ...)``) are
    called. Calculator instances and ``None`` pass through.
    """
    if calc is None or isinstance(calc, Calculator):
        return calc
    if isinstance(calc, str):
        from arrayff.interfaces.ase import ArrayFFCalculator

        return ArrayFFCalculator(calc)
    if callable(calc):
        result = calc()
        if not isinstance(result, Calculator):
            raise TypeError(
                "calculator factory must return an ase Calculator, got "
                f"{type(result).__name__}"
            )
        return result
    raise TypeError(
        "calc must be a Calculator, a potential spec or a factory, got "
        f"{type(calc).__name__}"
    )


@dc.dataclass(frozen=True)
class OptimizationResult:
    lst: list[Atoms]
    converged: bool

    @property
    def latest(self) -> Atoms:
        return self.lst[-1]


def call_vib(
    atoms: Atoms,
    calc: CalculatorLike | None,
    *,
    ignore_fqmin: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vibration atoms (frequencies in cm^-1 & harmonic modes).

    Parameters
    ----------
    atoms : Atoms
        The atoms to analyze.
    calc : CalculatorLike | None
        The calculator, potential spec or calculator factory to use.
    ignore_fqmin : float, optional
        The minimum frequency to ignore. Defaults to 10.0.
        Effect: the element frequency will be set to 1e-5 if the
          absolute value of element frequency is smaller than this value.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The frequencies in cm^-1 and the harmonic modes.
    """
    if calc is not None:
        atoms.calc = make_calculator(calc)
    if atoms.calc is None:
        raise ValueError("Please set calculator.")
    atoms.calc.reset()

    with TemporaryDirectory() as tmpdir:
        vib = Vibrations(atoms, name=tmpdir)
        vib.run()
        vibdata: VibrationsData = vib.get_vibrations()
    eng, modes = vibdata.get_energies_and_modes(all_atoms=True)
    freq = np.asarray(eng / invcm, dtype=complex)
    freq = np.real(freq) - np.imag(freq)  # complex to real
    freq[np.abs(freq) < abs(ignore_fqmin)] = 1e-5
    return freq, modes


def call_optimization(
    atoms: Atoms | NEB,
    calc: CalculatorLike | None,
    *,
    method: str = "LBFGS",
    max_steps: int = 100,
    fmax: float = 0.01,
    record_interval: int = 1,
    logfile: IO[str] | Path | str | None = "-",
    trajectory: str | Path | None = None,
    append_trajectory: bool = False,
    record_trajectory: bool = True,
) -> OptimizationResult:
    """Optimize the ``ase.Atoms`` (or a NEB band).

    Parameters
    ----------
    atoms : Atoms | NEB
        The atoms to optimize. A NEB object must already carry one
        calculator per image.
    calc : CalculatorLike | None
        The calculator, potential spec or calculator factory to use for
        ``Atoms``; ignored for a NEB band.
    method : str, optional
        The method to use. Defaults to "LBFGS".
    max_steps : int, optional
        The maximum number of steps. Defaults to 100.
    fmax : float, optional
        The maximum force. Defaults to 0.01.
    record_interval : int, optional
        Record every ``record_interval``-th step when ``record_trajectory`` is
        True; the last step is always recorded. Defaults to 1.
    logfile : IO | Path | str | None, optional
        ASE optimizer logfile target (``None`` disables logging). Defaults to
        ``"-"`` (stdout) to preserve historical ASE behavior.
    trajectory : str | Path | None, optional
        Optional ASE trajectory file path passed to the optimizer.
    append_trajectory : bool, optional
        Whether to append to ``trajectory``. Defaults to False.
    record_trajectory : bool, optional
        When False, skip intermediate per-step copies and record only the
        final optimized structure. Defaults to True.

    Returns:
    -------
    OptimizationResult
        The optimized atoms trajectory and whether the optimization converged.
    """
    if method not in OPTIMIZE_METHODS:
        raise ValueError(f"Method {method!r} not found in `ase.optimize`.")
    if record_interval < 1:
        raise ValueError("record_interval must be a positive integer")
    opt_cls: type[Optimizer] = OPTIMIZE_METHODS[method]
    result_lst: list[Atoms] = []
    converged = False

    is_band = isinstance(atoms, (NEB, DyNEB, BaseNEB))
    if not is_band:
        if calc is not None:
            atoms.calc = make_calculator(calc)
        if atoms.calc is None:
            raise ValueError("Please set calculator.")
        atoms.calc.reset()
    opt_kwargs: dict[str, object] = {
        "logfile": logfile,
        "trajectory": None if trajectory is None else str(trajectory),
    }
    if trajectory is not None:
        opt_kwargs["append_trajectory"] = append_trajectory
    with opt_cls(atoms, **opt_kwargs) as optimizer:  # type: ignore[arg-type]
        recorded_at = [-1]

        def record() -> None:
            if optimizer.nsteps == recorded_at[0]:
                return
            _trajectory_record(container=result_lst, object=optimizer)
            recorded_at[0] = optimizer.nsteps

        def record_every() -> None:
            if optimizer.nsteps % record_interval == 0:
                record()

        if record_trajectory:
            optimizer.attach(record_every, interval=1)
        for converged in optimizer.irun(fmax=fmax, steps=max_steps):
            if record_trajectory and optimizer.nsteps == 0:
                # Ensure Step 0 is recorded even when append_trajectory=True
                # on a non-empty file skips ASE's initial call_observers().
                record()
            if is_band:
                positions = np.concatenate(
                    [img.positions for img in atoms.images]  # type: ignore[union-attr]
                )
            else:
                positions = atoms.positions
            if not np.all(np.isfinite(positions)):
                raise RuntimeError(_ERR_MSG)
            if converged:
                break
        if not record_trajectory:
            _trajectory_record(container=result_lst, object=optimizer)
        else:
            record()
    return OptimizationResult(
        converged=bool(converged),
        lst=result_lst,
    )


def _trajectory_record(container: list[Atoms], object: Dynamics) -> None:
    """Record the trajectory of the dynamics object.

    Parameters
    ----------
    container : list[Atoms]
        The container to store the trajectory.
    object : Dynamics
        The dynamics object to record.

    Returns: None
    -------------
    """
    if isinstance(object, (DimerTranslate, MinModeTranslate)):
        d_atoms = object.atoms
        assert isinstance(d_atoms, MinModeAtoms)
        atoms0: Atoms = d_atoms.get_atoms()
        energy = float(d_atoms.get_potential_energy())
        forces = np.array(
            d_atoms.get_forces(real=True), dtype=float, copy=True
        )
        target = atoms0.copy()
        target.calc = SPC(target, energy=energy, forces=forces)
        target.info["dimer_curvature"] = d_atoms.get_curvature()
        container.append(target)
    elif isinstance(object, Dynamics):
        if isinstance(object.atoms, (NEB, DyNEB, BaseNEB)):
            for atoms in object.atoms.images:
                target = atoms.copy()
                assert isinstance(atoms.calc, Calculator)
                target.calc = SPC(
                    target, **_filter_spc_results(atoms.calc.results)
                )
                container.append(target)
        else:
            target = object.atoms.copy()
            assert isinstance(object.atoms.calc, Calculator)
            target.calc = SPC(
                target, **_filter_spc_results(object.atoms.calc.results)
            )
            container.append(target)
    else:
        raise ValueError(f"Unknown type {type(object)}.")
