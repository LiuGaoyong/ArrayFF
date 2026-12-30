import dataclasses as dc
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any, Literal

import ase.optimize
import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_properties
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.constraints import FixAtoms
from ase.mep.dimer import DimerTranslate, MinModeAtoms, MinModeTranslate
from ase.mep.neb import NEB, DyNEB
from ase.optimize.optimize import Dynamics, Optimizer
from ase.units import invcm, kB
from ase.vibrations import Vibrations, VibrationsData

from arrayff.core.exceptions import ScopeError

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


def _free_atom_indices(
    atoms: Atoms,
    indices: Sequence[int] | None,
    *,
    respect_constraints: bool,
) -> list[int]:
    if indices is not None:
        return [int(i) for i in indices]
    if not respect_constraints:
        return list(range(len(atoms)))
    fixed: set[int] = set()
    for constr in atoms.constraints:
        if isinstance(constr, FixAtoms):
            fixed.update(int(i) for i in constr.get_indices())
    return [i for i in range(len(atoms)) if i not in fixed]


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
    nsteps: int = dc.field(default=0, kw_only=True)

    @property
    def latest(self) -> Atoms:
        return self.lst[-1]


def _apply_freq_clamp(
    freq: np.ndarray,
    *,
    ignore_fqmin: float,
    clamp_mode: Literal["legacy", "signed", "none"],
) -> np.ndarray:
    out = np.array(freq, dtype=float, copy=True)
    thr = abs(float(ignore_fqmin))
    if clamp_mode == "none":
        return out
    if clamp_mode == "legacy":
        out[np.abs(out) < thr] = 1e-5
        return out
    if clamp_mode == "signed":
        # Preserve imaginary modes (< 0) without flipping them positive;
        # clamp only soft non-negative modes below threshold.
        small_pos = (out >= 0.0) & (out < thr)
        out[small_pos] = thr if thr > 0.0 else 1e-5
        return out
    raise ValueError(
        f"clamp_mode must be 'legacy', 'signed', or 'none'; got {clamp_mode!r}"
    )


def call_vib(
    atoms: Atoms,
    calc: CalculatorLike | None,
    *,
    ignore_fqmin: float = 10.0,
    indices: Sequence[int] | None = None,
    delta: float = 0.01,
    respect_constraints: bool = False,
    clamp_mode: Literal["legacy", "signed", "none"] = "legacy",
) -> tuple[np.ndarray, np.ndarray]:
    """Vibrational frequencies in cm^-1 and harmonic normal modes.

    Parameters
    ----------
    atoms : Atoms
        The atoms to analyze.
    calc : CalculatorLike | None
        The calculator, potential spec or calculator factory to use.
    ignore_fqmin : float, optional
        Minimum frequency threshold in cm^-1. Defaults to 10.0.
    indices : Sequence[int] | None, optional
        Atom indices to displace (defaults to all atoms, or non-fixed atoms
        when ``respect_constraints=True``).
    delta : float, optional
        Finite-difference step in Angstrom. Defaults to 0.01.
    respect_constraints : bool, optional
        When True and ``indices`` is None, exclude atoms pinned by
        :class:`ase.constraints.FixAtoms`. Defaults to False for backward
        compatibility.
    clamp_mode : {"legacy", "signed", "none"}, optional
        * ``"legacy"`` (default): sets ``|f| < ignore_fqmin`` to ``1e-5``.
        * ``"signed"``: keeps imaginary modes (``f < 0``) untouched and clamps
          soft real modes ``0 <= f < ignore_fqmin`` to ``ignore_fqmin``.
        * ``"none"``: returns raw signed frequencies without clamping.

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

    active = _free_atom_indices(
        atoms, indices, respect_constraints=respect_constraints
    )
    if not active:
        return np.empty(0, dtype=float), np.empty(
            (0, len(atoms), 3), dtype=float
        )

    with TemporaryDirectory() as tmpdir:
        vib = Vibrations(atoms, indices=active, name=tmpdir, delta=float(delta))
        vib.run()
        vibdata: VibrationsData = vib.get_vibrations()
    eng, modes = vibdata.get_energies_and_modes(all_atoms=True)
    freq_c = np.asarray(eng / invcm, dtype=complex)
    freq = np.real(freq_c) - np.imag(freq_c)
    freq = _apply_freq_clamp(
        freq, ignore_fqmin=ignore_fqmin, clamp_mode=clamp_mode
    )
    return freq, modes


def _hessian_autodiff(
    atoms: Atoms, potential: Any, active: list[int]
) -> np.ndarray:
    """Exact Cartesian Hessian for ``active`` atoms via Torch/JAX autodiff."""
    from arrayff.models.base import Potential

    if not isinstance(potential, Potential):
        raise ScopeError(
            "method='autodiff' requires an ArrayFF Potential subclass"
        )
    if (
        not bool(
            getattr(potential.capabilities, "exact_second_derivatives", True)
        )
        or getattr(potential, "charge_response", None) == "frozen"
        or getattr(
            getattr(potential, "charge_model", None), "response", None
        )
        == "frozen"
    ):
        raise ScopeError(
            f"{type(potential).__name__} detaches internal equilibrated "
            "degrees of freedom (charges/shells), so autodiff second "
            "derivatives omit implicit response terms; use method='fd' "
            "or charge_response='relaxed'."
        )
    idx = np.asarray(active, dtype=int)
    n_dof = 3 * len(idx)
    if potential.backend == "torch":
        import torch

        system, nbrs, params = potential._context(atoms)
        base_pos = system.positions.detach().clone()
        active_pos = base_pos[idx].detach().clone().requires_grad_(True)

        def _energy_fn(sub_pos: torch.Tensor) -> torch.Tensor:
            full_pos = base_pos.clone()
            full_pos[idx] = sub_pos.reshape(-1, 3)
            sys_cur = system.replace(positions=full_pos)
            return potential.total_energy(sys_cur, nbrs, params).sum()

        hess = torch.autograd.functional.hessian(
            _energy_fn, active_pos.reshape(-1)
        )
        return np.asarray(hess.detach().cpu().numpy(), dtype=float).reshape(
            n_dof, n_dof
        )

    if potential.backend == "jax":
        import jax
        import jax.numpy as jnp

        system, nbrs, params = potential._context(atoms)
        base_pos = system.positions
        idx_j = jnp.asarray(idx)

        def _energy_jax(sub_flat: Any) -> Any:
            full_pos = base_pos.at[idx_j].set(sub_flat.reshape(-1, 3))
            sys_cur = system.replace(positions=full_pos)
            return jnp.sum(potential.total_energy(sys_cur, nbrs, params))

        hess = jax.hessian(_energy_jax)(base_pos[idx_j].reshape(-1))
        return np.asarray(hess, dtype=float).reshape(n_dof, n_dof)

    raise ScopeError(
        f"method='autodiff' is supported for torch/jax backends, got "
        f"{potential.backend!r}"
    )


def compute_vibrations(
    atoms: Atoms,
    calc: CalculatorLike | None,
    *,
    indices: Sequence[int] | None = None,
    delta: float = 0.01,
    respect_constraints: bool = True,
    batched: bool = True,
    batch_size: int | None = None,
    method: Literal["fd", "autodiff"] = "fd",
) -> tuple[np.ndarray, np.ndarray]:
    """In-memory, zero-disk harmonic vibrational analysis.

    Returns raw signed frequencies in ``cm^-1`` (negative values denote
    imaginary modes) and mass-weighted normal modes of shape
    ``(3 * n_active, len(atoms), 3)``.

    When ``method="fd"`` and ``batched=True`` on an ``ArrayFFCalculator``
    whose potential supports ``evaluate_batch()``, all ``6 * n_active``
    displaced frames are evaluated in batched kernel calls with zero disk I/O.
    """
    if method not in ("fd", "autodiff"):
        raise ValueError(f"method must be 'fd' or 'autodiff', got {method!r}")
    if delta <= 0.0:
        raise ValueError(f"delta must be positive, got {delta}")

    work = atoms.copy()
    if calc is not None:
        resolved_calc = make_calculator(calc)
    else:
        resolved_calc = atoms.calc
    if resolved_calc is None:
        raise ValueError("Please set calculator.")

    active = _free_atom_indices(
        work, indices, respect_constraints=respect_constraints
    )
    n_atoms = len(work)
    n_active = len(active)
    if n_active == 0:
        return np.empty(0, dtype=float), np.empty((0, n_atoms, 3), dtype=float)

    n_dof = 3 * n_active
    potential = getattr(resolved_calc, "potential", None)
    if method == "autodiff":
        hessian = _hessian_autodiff(work, potential, active)
    else:
        # Build 2 * n_dof central-difference displacements in memory.
        displaced: list[Atoms] = []
        base_pos = np.asarray(work.positions, dtype=float)
        for a_idx in active:
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    frame = work.copy()
                    frame.calc = None
                    frame.constraints = []
                    pos = base_pos.copy()
                    pos[a_idx, axis] += sign * float(delta)
                    frame.positions = pos
                    displaced.append(frame)

        eval_batch = getattr(potential, "evaluate_batch", None)
        use_batch = (
            bool(batched)
            and potential is not None
            and callable(eval_batch)
            and bool(getattr(potential.capabilities, "batched", False))
        )
        forces_list: list[np.ndarray] = []
        if use_batch:
            assert eval_batch is not None
            chunk = (
                len(displaced)
                if batch_size is None
                else max(1, int(batch_size))
            )
            for start in range(0, len(displaced), chunk):
                sub = displaced[start : start + chunk]
                res: Any = eval_batch(sub, properties=("forces",))
                f_cat = np.asarray(res["forces"], dtype=float).reshape(
                    len(sub), n_atoms, 3
                )
                for k_i in range(len(sub)):
                    forces_list.append(f_cat[k_i])
        else:
            for frame in displaced:
                frame.calc = resolved_calc
                forces_list.append(np.asarray(frame.get_forces(), dtype=float))

        hessian = np.empty((n_dof, n_dof), dtype=float)
        active_arr = np.asarray(active, dtype=int)
        inv_2d = 1.0 / (2.0 * float(delta))
        for col in range(n_dof):
            f_minus = forces_list[2 * col][active_arr].reshape(-1)
            f_plus = forces_list[2 * col + 1][active_arr].reshape(-1)
            # H_{ij} = d^2 E / (dx_i dx_j) = -dF_i / dx_j
            hessian[:, col] = (f_minus - f_plus) * inv_2d

    hessian = 0.5 * (hessian + hessian.T)
    masses = np.asarray(work.get_masses(), dtype=float)[active]
    if np.any(masses <= 0.0):
        raise ValueError("Atomic masses must be positive for vibrations.")
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    dyn = (hessian * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
    dyn = 0.5 * (dyn + dyn.T)
    eigvals, eigvecs = np.linalg.eigh(dyn)

    # Convert eigenvalues in eV / (Ang^2 * amu) to cm^-1 via ASE units:
    # hbar * omega = hbar * sqrt(eigval) in eV -> divide by invcm.
    hbar_eV = units._hbar * units.J * 1.0  # eV * s
    # More directly matching ASE VibrationsData:
    # omega (ASE internal time^-1) = sqrt(|eigval|); E = _hbar * sqrt(...)
    s_factor = math.sqrt(units._e / (units._amu * 1e-20))
    ev_per_s = units._hbar / units._e  # hbar in eV * s
    conv = ev_per_s * s_factor / invcm
    del hbar_eV
    freqs = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * conv

    modes = np.zeros((n_dof, n_atoms, 3), dtype=float)
    for mode_i in range(n_dof):
        cart = eigvecs[:, mode_i] * inv_sqrt_m
        norm = float(np.linalg.norm(cart))
        if norm > 0.0:
            cart = cart / norm
        modes[mode_i, active, :] = cart.reshape(n_active, 3)

    return freqs, modes


def _vibrational_free_energy_ev(
    freqs_cm1: np.ndarray,
    temperature: float,
    *,
    low_freq_treatment: Literal["clamp", "grimme", "drop"] = "clamp",
    fqmin: float = 10.0,
    grimme_alpha: float = 4.0,
    grimme_bav: float = 1e-44,
) -> float:
    """Harmonic vibrational Helmholtz free energy (ZPE - T*S_vib + U_vib)."""
    arr = np.asarray(freqs_cm1, dtype=float).reshape(-1)
    real_f = arr[arr > 0.0]
    if real_f.size == 0:
        return 0.0
    t_k = float(temperature)
    kbt = kB * t_k
    thr = abs(float(fqmin))

    if low_freq_treatment == "drop":
        real_f = real_f[real_f >= thr]
        if real_f.size == 0:
            return 0.0
    elif low_freq_treatment == "clamp":
        real_f = np.maximum(real_f, thr)
    elif low_freq_treatment != "grimme":
        raise ValueError(
            "low_freq_treatment must be 'clamp', 'grimme', or 'drop'; "
            f"got {low_freq_treatment!r}"
        )

    hv = real_f * invcm
    x = hv / kbt
    # F_vib = sum(0.5 * hv + kT * ln(1 - exp(-x)))
    f_harm = 0.5 * hv + kbt * np.log(-np.expm1(-np.maximum(x, 1e-12)))
    if low_freq_treatment != "grimme":
        return float(np.sum(f_harm))

    # Grimme (2012) quasi-RRHO damping on entropy for soft modes below thr.
    x_pos = np.maximum(x, 1e-12)
    u_vib = 0.5 * hv + hv * np.exp(-x_pos) / (-np.expm1(-x_pos))
    s_vib = (u_vib - f_harm) / t_k  # eV / K
    # Free-rotor entropy: S_R = kB * (0.5 + 0.5 * ln(8 pi^3 mu' kT / h^2))
    omega_hz = real_f * (units._c * 100.0)
    mu = units._hplanck / (8.0 * math.pi**2 * np.maximum(omega_hz, 1e-6))
    mu_eff = mu * grimme_bav / (mu + grimme_bav)
    s_rot = kB * (
        0.5
        + 0.5
        * np.log(
            np.maximum(
                8.0
                * (math.pi**3)
                * mu_eff
                * (units._k * t_k)
                / (units._hplanck**2),
                1.0,
            )
        )
    )
    w = 1.0 / (1.0 + (thr / np.maximum(real_f, 1e-6)) ** float(grimme_alpha))
    s_eff = w * s_vib + (1.0 - w) * s_rot
    return float(np.sum(u_vib - t_k * s_eff))


def harmonic_tst_rate(
    reactant_freqs: Sequence[float] | np.ndarray,
    ts_freqs: Sequence[float] | np.ndarray,
    barrier: float,
    temperature: float,
    *,
    low_freq_treatment: Literal["clamp", "grimme", "drop"] = "clamp",
    fqmin: float = 10.0,
    degeneracy: float = 1.0,
) -> tuple[float, float, float]:
    """Compute harmonic TST rate, effective prefactor, and free-energy barrier.

    Uses ``k(T) = g * (k_B T / h) * exp(-dF_act / (k_B T))`` where
    ``dF_act = barrier + F_vib(TS_real) - F_vib(R_real)`` with quantum
    vibrational free energies (Truhlar clamping, Grimme quasi-RRHO, or drop).

    Returns:
        ``(rate_s_inv, prefactor_s_inv, delta_f_ev)`` where ``prefactor_s_inv``
        is the effective entropic prefactor ``g * (k_B T / h) * exp(dS / k_B)``
        (approximated via ``rate * exp(barrier / k_B T)`` so
        ``rate == prefactor * exp(-barrier / k_B T)`` holds exactly).
    """
    t_k = float(temperature)
    if t_k <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    g = float(degeneracy)
    if g <= 0.0:
        raise ValueError(f"degeneracy must be positive, got {degeneracy}")

    f_r = _vibrational_free_energy_ev(
        np.asarray(reactant_freqs, dtype=float),
        t_k,
        low_freq_treatment=low_freq_treatment,
        fqmin=fqmin,
    )
    f_ts = _vibrational_free_energy_ev(
        np.asarray(ts_freqs, dtype=float),
        t_k,
        low_freq_treatment=low_freq_treatment,
        fqmin=fqmin,
    )
    delta_f = float(barrier) + (f_ts - f_r)
    kbt = kB * t_k
    kbt_over_h = (units._k * t_k) / units._hplanck  # s^-1

    def _safe_exp(arg: float) -> float:
        if arg > 709.0:
            return math.inf
        if arg < -745.0:
            return 0.0
        return math.exp(arg)

    prefactor = g * kbt_over_h * _safe_exp(-(f_ts - f_r) / kbt)
    rate = g * kbt_over_h * _safe_exp(-delta_f / kbt)
    return float(rate), float(prefactor), float(delta_f)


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
    opt_kwargs: Mapping[str, Any] | None = None,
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
    opt_kwargs : Mapping[str, Any] | None, optional
        Extra keyword arguments forwarded to the ASE optimizer constructor.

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
    kw: dict[str, object] = dict(opt_kwargs or {})
    kw.setdefault("logfile", logfile)
    kw.setdefault(
        "trajectory", None if trajectory is None else str(trajectory)
    )
    if trajectory is not None:
        kw.setdefault("append_trajectory", append_trajectory)
    with opt_cls(atoms, **kw) as optimizer:  # type: ignore[arg-type]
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
        nsteps=int(optimizer.nsteps),
    )


def _trajectory_record(container: list[Atoms], object: Dynamics) -> None:
    """Record the trajectory of the dynamics object."""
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
            neb_obj: Any = object.atoms
            images = neb_obj.images
            n_img = len(images)
            neb_energies = getattr(neb_obj, "energies", None)
            neb_real_forces = getattr(neb_obj, "real_forces", None)
            has_cached_band = (
                neb_energies is not None
                and neb_real_forces is not None
                and len(neb_energies) == n_img
                and len(neb_real_forces) == n_img
            )
            for idx, atoms in enumerate(images):
                target = atoms.copy()
                if has_cached_band and 0 < idx < n_img - 1:
                    target.calc = SPC(
                        target,
                        energy=float(neb_energies[idx]),
                        forces=np.array(
                            neb_real_forces[idx], dtype=float, copy=True
                        ),
                    )
                else:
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
