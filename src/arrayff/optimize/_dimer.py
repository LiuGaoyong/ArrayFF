import dataclasses as dc
import math
import threading
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.constraints import FixAtoms
from ase.mep import DimerControl, MinModeAtoms
from ase.mep.dimer import MinModeTranslate

from ._helper import (
    _ERR_MSG,
    CalculatorLike,
    OptimizationResult,
    _filter_spc_results,
    _trajectory_record,
    make_calculator,
)

# ASE's DimerControl mutates a single class-level ``parameters`` dictionary.
# Serialize access across threads to prevent race conditions.
_DIMER_PARAMS_LOCK = threading.Lock()


@dc.dataclass(frozen=True)
class DimerResult(OptimizationResult):
    pass


def _resolve_mask(
    atoms: Atoms,
    mask: list[bool] | np.ndarray | None,
    parse_mask_from_atoms: bool,
) -> list[bool]:
    if mask is None and parse_mask_from_atoms:
        fixed_indices: set[int] = set()
        for constr in atoms.constraints:
            if isinstance(constr, FixAtoms):
                fixed_indices.update(int(i) for i in constr.get_indices())
        return [i not in fixed_indices for i in range(len(atoms))]
    if mask is None:
        return [True] * len(atoms)
    return [bool(x) for x in np.asarray(mask, dtype=bool).reshape(-1)]


def call_dimer_displace(
    atoms: Atoms,
    calc: CalculatorLike | None,
    *,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Call dimer method to search transition state."""
    res = call_dimer(
        atoms=atoms,
        calc=calc,
        mask=mask,
        parse_mask_from_atoms=parse_mask_from_atoms,
        max_steps=2,
        **kwargs,
    )
    return res.lst[1].positions - res.lst[0].positions


def call_dimer(
    atoms: Atoms,
    calc: CalculatorLike | None,
    *,
    displacement: np.ndarray | None = None,
    mask: list[bool] | np.ndarray | None = None,
    parse_mask_from_atoms: bool = True,
    max_steps: int = 1000,
    fmax: float = 0.02,
    record_trajectory: bool = True,
    record_interval: int = 1,
    max_energy: float | None = None,
    max_displacement: float | None = None,
    stop_callback: Callable[[Atoms, int, float], bool] | None = None,
    **kwargs: Any,
) -> DimerResult:
    """Call dimer method to search transition state (thread-safe).

    Parameters
    ----------
    atoms : Atoms
        The atoms to optimize.
    calc : CalculatorLike | None
        The calculator, potential spec or calculator factory to use.
    displacement : np.ndarray | None, optional
        The displacement vector. Defaults to None.
    mask : list[bool] | np.ndarray | None, optional
        Which atoms will be moved during displacement. Defaults to None.
    parse_mask_from_atoms : bool, optional
        Whether to parse mask from atoms. Defaults to True.
    max_steps : int, optional
        The maximum number of steps. Defaults to 1000.
    fmax : float, optional
        The maximum force. Defaults to 0.02.
    record_trajectory : bool, optional
        When False, keep only the initial and final snapshots.
    record_interval : int, optional
        Record every ``record_interval``-th step when ``record_trajectory``.
    max_energy : float | None, optional
        Abort early if potential energy exceeds ``max_energy`` (eV).
    max_displacement : float | None, optional
        Abort early if max atomic displacement from initial positions exceeds
        ``max_displacement`` (Angstrom).
    stop_callback : Callable[[Atoms, int, float], bool] | None, optional
        Optional hook ``stop_callback(atoms, step, curvature) -> bool``;
        returning True halts the search early.
    **kwargs
        Passed to :class:`ase.mep.DimerControl`.
    """
    if record_interval < 1:
        raise ValueError("record_interval must be >= 1")
    resolved_mask = _resolve_mask(atoms, mask, parse_mask_from_atoms)
    if calc is not None:
        atoms.calc = make_calculator(calc)
    if atoms.calc is None:
        raise ValueError("Please set calculator.")

    param: dict[str, Any] = kwargs.copy()
    param.setdefault("logfile", None)
    param.update({"mask": resolved_mask})
    if displacement is not None:
        param["initial_eigenmode_method"] = "displacement"
        param["displacement_method"] = "vector"
        displacement = np.asarray(displacement, dtype=float, copy=True)
    else:
        param.setdefault("initial_eigenmode_method", "gauss")
        param.setdefault("displacement_method", "gauss")

    atoms.calc.reset()
    init_pos = np.asarray(atoms.positions, dtype=float).copy()
    init_energy = float(atoms.get_potential_energy())
    init_forces = np.asarray(atoms.get_forces(), dtype=float)
    if not np.isfinite(init_energy) or not np.all(np.isfinite(init_forces)):
        raise RuntimeError(_ERR_MSG)
    target = atoms.copy()
    target.calc = SPC(target, **_filter_spc_results(atoms.calc.results))
    target.info["dimer_curvature"] = np.inf
    data: list[Atoms] = [target]
    converged = False
    if max_steps <= 0:
        return DimerResult(lst=data, converged=False)

    with _DIMER_PARAMS_LOCK:
        saved_dimer_params = DimerControl.parameters.copy()
        try:
            with DimerControl(**param) as d_control:
                d_atoms = MinModeAtoms(atoms, d_control)
                d_atoms.displace(displacement_vector=displacement)
                with MinModeTranslate(
                    d_atoms, logfile=param["logfile"]
                ) as dim_rlx:
                    step_idx = 0
                    for converged in dim_rlx.irun(fmax=fmax, steps=max_steps):
                        step_idx += 1
                        cur_pos = np.asarray(atoms.positions, dtype=float)
                        if not np.all(np.isfinite(cur_pos)):
                            raise RuntimeError(_ERR_MSG)
                        cur_e = float(d_atoms.get_potential_energy())
                        cur_f = np.asarray(
                            d_atoms.get_forces(real=True), dtype=float
                        )
                        cur_curv = float(d_atoms.get_curvature())
                        if not np.isfinite(cur_e) or not np.all(
                            np.isfinite(cur_f)
                        ):
                            raise RuntimeError(_ERR_MSG)

                        should_record = record_trajectory and (
                            step_idx % record_interval == 0 or converged
                        )
                        if should_record:
                            _trajectory_record(container=data, object=dim_rlx)

                        if (
                            max_energy is not None
                            and cur_e > float(max_energy)
                        ):
                            converged = False
                            break
                        if max_displacement is not None:
                            disp_max = float(
                                np.max(
                                    np.linalg.norm(cur_pos - init_pos, axis=1)
                                )
                            )
                            if disp_max > float(max_displacement):
                                converged = False
                                break
                        if stop_callback is not None and stop_callback(
                            atoms, step_idx, cur_curv
                        ):
                            break
                        if converged:
                            break
                    if not record_trajectory or len(data) == 1:
                        _trajectory_record(container=data, object=dim_rlx)
        finally:
            DimerControl.parameters.clear()
            DimerControl.parameters.update(saved_dimer_params)
    return DimerResult(lst=data, converged=bool(converged))


def _eval_batch_or_loop(
    frames: list[Atoms],
    calc: Any,
) -> tuple[np.ndarray, list[np.ndarray]]:
    pot = getattr(calc, "potential", None)
    eval_batch = getattr(pot, "evaluate_batch", None)
    if (
        pot is not None
        and callable(eval_batch)
        and bool(getattr(pot.capabilities, "batched", False))
    ):
        res: Any = eval_batch(frames, properties=("energy", "forces"))
        e_arr = np.asarray(res["energy"], dtype=float).reshape(len(frames))
        f_cat = np.asarray(res["forces"], dtype=float)
        f_out: list[np.ndarray] = []
        off = 0
        for fr in frames:
            n = len(fr)
            f_out.append(f_cat[off : off + n].copy())
            off += n
        return e_arr, f_out

    energies = np.empty(len(frames), dtype=float)
    f_out = []
    for i, fr in enumerate(frames):
        fr.calc = calc
        energies[i] = float(fr.get_potential_energy())
        f_out.append(np.asarray(fr.get_forces(), dtype=float).copy())
    return energies, f_out


def _normalize_masked(vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.asarray(vec, dtype=float).copy()
    out[~mask] = 0.0
    norm = float(np.linalg.norm(out))
    if norm <= 1e-15:
        raise ValueError("Initial mode vector has zero norm on free atoms.")
    return out / norm


class BatchedDimer:
    """Thread-safe, stateless-global Dimer saddle searcher with batching.

    Evaluates dimer endpoint images together via ``evaluate_batch()`` when the
    underlying potential supports batching, with zero mutation of ASE's global
    ``DimerControl.parameters``.
    """

    def __init__(
        self,
        calc: CalculatorLike,
        *,
        dimer_separation: float = 0.005,
        max_rotations: int = 8,
        rot_angle_tol: float = 0.05,
        step_size: float = 0.05,
        max_step: float = 0.2,
    ) -> None:
        self.calc = make_calculator(calc)
        if self.calc is None:
            raise ValueError("BatchedDimer requires a calculator.")
        self.dimer_separation = float(dimer_separation)
        self.max_rotations = int(max_rotations)
        self.rot_angle_tol = float(rot_angle_tol)
        self.step_size = float(step_size)
        self.max_step = float(max_step)

    def _endpoint_frames(
        self, base: Atoms, mode: np.ndarray
    ) -> tuple[Atoms, Atoms]:
        dr = self.dimer_separation * mode
        a_plus = base.copy()
        a_plus.calc = None
        a_plus.constraints = []
        a_plus.positions = base.positions + dr
        a_minus = base.copy()
        a_minus.calc = None
        a_minus.constraints = []
        a_minus.positions = base.positions - dr
        return a_plus, a_minus

    def _rotate(
        self, base: Atoms, mode: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Minimize curvature along ``mode``; return ``(mode, curv, e, f)``."""
        d_r = self.dimer_separation
        n_vec = mode
        e_base, f_base_list = _eval_batch_or_loop([base.copy()], self.calc)
        e0 = float(e_base[0])
        f0 = f_base_list[0]
        curv = np.inf
        rotated = False
        for _ in range(self.max_rotations):
            a_p, a_m = self._endpoint_frames(base, n_vec)
            _, forces_list = _eval_batch_or_loop([a_p, a_m], self.calc)
            f_p = forces_list[0]
            f_m = forces_list[1]
            f_p[~mask] = 0.0
            f_m[~mask] = 0.0
            f_diff = f_p - f_m
            curv = float(-np.sum(f_diff * n_vec) / (2.0 * d_r))
            rotated = False
            f_rot = f_diff - np.sum(f_diff * n_vec) * n_vec
            rot_norm = float(np.linalg.norm(f_rot))
            if rot_norm <= 1e-12:
                break
            theta_dir = f_rot / rot_norm
            # Trial rotation by small angle d_theta to estimate dC/dtheta.
            d_theta = 0.05
            n_trial = math.cos(d_theta) * n_vec + math.sin(d_theta) * theta_dir
            n_trial = _normalize_masked(n_trial, mask)
            tp, tm = self._endpoint_frames(base, n_trial)
            _, tf = _eval_batch_or_loop([tp, tm], self.calc)
            tf_diff = tf[0] - tf[1]
            tf_diff[~mask] = 0.0
            d_c_0 = float(-np.sum(f_diff * theta_dir) / d_r)
            d_c_1 = float(
                -np.sum(
                    tf_diff
                    * (
                        -math.sin(d_theta) * n_vec
                        + math.cos(d_theta) * theta_dir
                    )
                )
                / d_r
            )
            sin_2dt = math.sin(2.0 * d_theta)
            if abs(sin_2dt) < 1e-12:
                break
            # Exact Fourier fit C(theta) = C_avg + a cos(2t) + b sin(2t)
            # from C'(0) = d_c_0 and C'(d_theta) = d_c_1.
            b_coeff = 0.5 * d_c_0
            a_coeff = (
                d_c_0 * math.cos(2.0 * d_theta) - d_c_1
            ) / (2.0 * sin_2dt)
            if math.hypot(a_coeff, b_coeff) <= 1e-15:
                break
            theta = 0.5 * math.atan2(-b_coeff, -a_coeff)
            theta = float(np.clip(theta, -0.5 * math.pi, 0.5 * math.pi))
            n_vec = _normalize_masked(
                math.cos(theta) * n_vec + math.sin(theta) * theta_dir, mask
            )
            curv = float(
                curv
                + a_coeff * (math.cos(2.0 * theta) - 1.0)
                + b_coeff * math.sin(2.0 * theta)
            )
            rotated = True
            if abs(theta) < self.rot_angle_tol:
                break
        if rotated:
            a_p, a_m = self._endpoint_frames(base, n_vec)
            _, forces_list = _eval_batch_or_loop([a_p, a_m], self.calc)
            f_p = forces_list[0]
            f_m = forces_list[1]
            f_p[~mask] = 0.0
            f_m[~mask] = 0.0
            curv = float(-np.sum((f_p - f_m) * n_vec) / (2.0 * d_r))
        return n_vec, curv, e0, f0

    def run(
        self,
        atoms: Atoms,
        *,
        initial_mode: np.ndarray | None = None,
        mask: list[bool] | np.ndarray | None = None,
        fmax: float = 0.02,
        max_steps: int = 200,
        max_energy: float | None = None,
        max_displacement: float | None = None,
        record_trajectory: bool = True,
        rng: np.random.Generator | int | None = None,
        stop_callback: Callable[[Atoms, int, float], bool] | None = None,
    ) -> DimerResult:
        work = atoms.copy()
        work.calc = None
        free_mask = np.asarray(_resolve_mask(work, mask, True), dtype=bool)
        if not np.any(free_mask):
            raise ValueError("BatchedDimer has no free atoms to move.")
        init_pos = work.positions.copy()

        if initial_mode is None:
            gen = np.random.default_rng(rng)
            raw = gen.standard_normal(work.positions.shape)
            mode = _normalize_masked(raw, free_mask)
        else:
            mode = _normalize_masked(initial_mode, free_mask)

        history: list[Atoms] = []
        converged = False
        vel = np.zeros_like(work.positions)
        dt = self.step_size

        for step in range(max_steps + 1):
            mode, curv, energy, forces = self._rotate(work, mode, free_mask)
            if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
                raise RuntimeError(_ERR_MSG)
            eff_forces = forces.copy()
            eff_forces[~free_mask] = 0.0
            f_max_cur = float(np.max(np.linalg.norm(eff_forces, axis=1)))
            if record_trajectory or step == 0:
                snap = work.copy()
                snap.calc = SPC(snap, energy=energy, forces=forces.copy())
                snap.info["dimer_curvature"] = float(curv)
                snap.info["dimer_mode"] = mode.copy()
                history.append(snap)

            if curv < 0.0 and f_max_cur <= fmax:
                converged = True
                break
            if step >= max_steps:
                break
            if max_energy is not None and energy > float(max_energy):
                break
            if max_displacement is not None:
                disp = float(
                    np.max(np.linalg.norm(work.positions - init_pos, axis=1))
                )
                if disp > float(max_displacement):
                    break
            if stop_callback is not None and stop_callback(work, step, curv):
                break

            # Modified dimer translation force: invert parallel component when
            # curvature is negative; push strictly uphill along mode when > 0.
            f_par = float(np.sum(eff_forces * mode)) * mode
            if curv < 0.0:
                f_mod = eff_forces - 2.0 * f_par
            else:
                f_mod = -f_par
            # Damped steepest / velocity-Verlet step with trust radius.
            if float(np.sum(vel * f_mod)) <= 0.0:
                vel[:] = 0.0
            vel = 0.5 * vel + dt * f_mod
            step_vec = vel
            max_disp_step = float(np.max(np.linalg.norm(step_vec, axis=1)))
            if max_disp_step > self.max_step:
                step_vec = step_vec * (self.max_step / max_disp_step)
            step_vec[~free_mask] = 0.0
            work.positions = work.positions + step_vec

        if not record_trajectory:
            snap = work.copy()
            e_fin, f_fin = _eval_batch_or_loop([snap], self.calc)
            snap.calc = SPC(snap, energy=float(e_fin[0]), forces=f_fin[0])
            snap.info["dimer_curvature"] = float(curv)
            snap.info["dimer_mode"] = mode.copy()
            history.append(snap)
        return DimerResult(lst=history, converged=converged)


class LanczosSaddleSearch:
    """Minimum-mode saddle searcher using Lanczos tridiagonalization.

    Supports batched central finite-difference Hessian-vector products
    (``hvp_method="fd"``) and exact Torch/JAX forward-over-reverse autodiff
    HVPs (``hvp_method="autodiff"``; ``"auto"`` selects autodiff when backed
    by a Torch/JAX :class:`~arrayff.models.base.Potential`).
    """

    def __init__(
        self,
        calc: CalculatorLike,
        *,
        hvp_method: Literal["auto", "fd", "autodiff"] = "auto",
        fd_step: float = 1e-3,
        lanczos_steps: int = 12,
        lanczos_tol: float = 1e-3,
        step_size: float = 0.05,
        max_step: float = 0.2,
    ) -> None:
        self.calc = make_calculator(calc)
        if self.calc is None:
            raise ValueError("LanczosSaddleSearch requires a calculator.")
        if hvp_method not in ("auto", "fd", "autodiff"):
            raise ValueError(
                "hvp_method must be 'auto', 'fd', or 'autodiff'; "
                f"got {hvp_method!r}"
            )
        self.hvp_method = hvp_method
        self.fd_step = float(fd_step)
        self.lanczos_steps = int(lanczos_steps)
        self.lanczos_tol = float(lanczos_tol)
        self.step_size = float(step_size)
        self.max_step = float(max_step)

    def _can_autodiff_hvp(self) -> bool:
        from arrayff.models.base import Potential

        pot = getattr(self.calc, "potential", None)
        if not (isinstance(pot, Potential) and pot.backend in ("torch", "jax")):
            return False
        if not bool(
            getattr(pot.capabilities, "exact_second_derivatives", True)
        ):
            return False
        if getattr(pot, "charge_response", None) == "frozen":
            return False
        charge_model = getattr(pot, "charge_model", None)
        return getattr(charge_model, "response", None) != "frozen"

    def _hvp_fd(
        self, atoms: Atoms, vec: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        h = self.fd_step
        a_p = atoms.copy()
        a_p.calc = None
        a_p.constraints = []
        a_p.positions = atoms.positions + h * vec
        a_m = atoms.copy()
        a_m.calc = None
        a_m.constraints = []
        a_m.positions = atoms.positions - h * vec
        _, forces = _eval_batch_or_loop([a_p, a_m], self.calc)
        hv = (forces[1] - forces[0]) / (2.0 * h)
        hv[~mask] = 0.0
        return hv

    def _make_autodiff_hvp(
        self, atoms: Atoms, mask: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Build reusable HVP closure once per position across Krylov steps."""
        from arrayff.core.exceptions import ScopeError

        if not self._can_autodiff_hvp():
            raise ScopeError(
                "hvp_method='autodiff' is unavailable for this potential "
                "(requires a Torch/JAX Potential with exact second "
                "derivatives; use hvp_method='fd' or charge_response='relaxed')"
            )
        pot = getattr(self.calc, "potential", None)
        assert pot is not None
        if pot.backend == "torch":
            import torch

            system, nbrs, params = pot._context(atoms)
            pos = system.positions.detach().clone().requires_grad_(True)
            sys_cur = system.replace(positions=pos)
            energy = pot.total_energy(sys_cur, nbrs, params).sum()
            grad = torch.autograd.grad(energy, pos, create_graph=True)[0]

            def _hvp_torch(vec: np.ndarray) -> np.ndarray:
                v_masked = vec.copy()
                v_masked[~mask] = 0.0
                v_t = torch.as_tensor(
                    v_masked, dtype=pos.dtype, device=pos.device
                )
                hv = torch.autograd.grad(
                    (grad * v_t).sum(), pos, retain_graph=True
                )[0]
                out = np.asarray(hv.detach().cpu().numpy(), dtype=float)
                out[~mask] = 0.0
                return out

            return _hvp_torch

        import jax
        import jax.numpy as jnp

        system, nbrs, params = pot._context(atoms)
        pos0 = system.positions

        def _grad_fn(p: Any) -> Any:
            return jax.grad(
                lambda x: jnp.sum(
                    pot.total_energy(system.replace(positions=x), nbrs, params)
                )
            )(p)

        _, jvp_fn = jax.linearize(_grad_fn, pos0)

        def _hvp_jax(vec: np.ndarray) -> np.ndarray:
            v_masked = vec.copy()
            v_masked[~mask] = 0.0
            hv = jvp_fn(jnp.asarray(v_masked))
            out = np.asarray(hv, dtype=float)
            out[~mask] = 0.0
            return out

        return _hvp_jax

    def min_eigenmode(
        self,
        atoms: Atoms,
        v0: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Estimate the lowest Hessian eigenvalue and unit eigenvector."""
        use_ad = self.hvp_method == "autodiff" or (
            self.hvp_method == "auto" and self._can_autodiff_hvp()
        )
        hvp_step = (
            self._make_autodiff_hvp(atoms, mask)
            if use_ad
            else (lambda q: self._hvp_fd(atoms, q, mask))
        )

        n_free_dof = int(np.count_nonzero(mask)) * 3
        max_k = min(self.lanczos_steps, max(1, n_free_dof))
        q_list: list[np.ndarray] = [_normalize_masked(v0, mask)]
        alphas: list[float] = []
        betas: list[float] = []
        prev_lam = np.inf

        for k in range(max_k):
            q_k = q_list[k]
            w = hvp_step(q_k)
            alpha = float(np.sum(q_k * w))
            alphas.append(alpha)
            w = w - alpha * q_k
            if k > 0:
                w = w - betas[k - 1] * q_list[k - 1]
            # Full re-orthogonalization for numerical stability.
            for q_prev in q_list:
                w = w - float(np.sum(q_prev * w)) * q_prev
            w[~mask] = 0.0
            beta = float(np.linalg.norm(w))

            m = k + 1
            tridiag = np.diag(alphas)
            if m > 1:
                off = np.asarray(betas[: m - 1], dtype=float)
                tridiag += np.diag(off, 1) + np.diag(off, -1)
            eigvals, eigvecs = np.linalg.eigh(tridiag)
            lam = float(eigvals[0])
            if k >= 1 and abs(lam - prev_lam) < self.lanczos_tol:
                vec = sum(
                    float(eigvecs[i, 0]) * q_list[i] for i in range(m)
                )
                return lam, _normalize_masked(np.asarray(vec), mask)
            prev_lam = lam
            if beta <= 1e-12 or k + 1 == max_k:
                vec = sum(
                    float(eigvecs[i, 0]) * q_list[i] for i in range(m)
                )
                return lam, _normalize_masked(np.asarray(vec), mask)
            betas.append(beta)
            q_list.append(w / beta)

        return prev_lam, q_list[0]

    def run(
        self,
        atoms: Atoms,
        *,
        initial_mode: np.ndarray | None = None,
        mask: list[bool] | np.ndarray | None = None,
        fmax: float = 0.02,
        max_steps: int = 200,
        max_energy: float | None = None,
        max_displacement: float | None = None,
        record_trajectory: bool = True,
        rng: np.random.Generator | int | None = None,
        stop_callback: Callable[[Atoms, int, float], bool] | None = None,
    ) -> DimerResult:
        work = atoms.copy()
        work.calc = None
        free_mask = np.asarray(_resolve_mask(work, mask, True), dtype=bool)
        if not np.any(free_mask):
            raise ValueError("LanczosSaddleSearch has no free atoms to move.")
        init_pos = work.positions.copy()
        if initial_mode is None:
            gen = np.random.default_rng(rng)
            mode = _normalize_masked(
                gen.standard_normal(work.positions.shape), free_mask
            )
        else:
            mode = _normalize_masked(initial_mode, free_mask)

        history: list[Atoms] = []
        converged = False
        vel = np.zeros_like(work.positions)
        curv = np.inf

        for step in range(max_steps + 1):
            e_arr, f_list = _eval_batch_or_loop([work.copy()], self.calc)
            energy = float(e_arr[0])
            forces = f_list[0]
            if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
                raise RuntimeError(_ERR_MSG)
            curv, mode = self.min_eigenmode(work, mode, free_mask)
            eff_forces = forces.copy()
            eff_forces[~free_mask] = 0.0
            f_max_cur = float(np.max(np.linalg.norm(eff_forces, axis=1)))
            if record_trajectory or step == 0:
                snap = work.copy()
                snap.calc = SPC(snap, energy=energy, forces=forces.copy())
                snap.info["dimer_curvature"] = float(curv)
                snap.info["dimer_mode"] = mode.copy()
                history.append(snap)

            if curv < 0.0 and f_max_cur <= fmax:
                converged = True
                break
            if step >= max_steps:
                break
            if max_energy is not None and energy > float(max_energy):
                break
            if max_displacement is not None:
                disp = float(
                    np.max(np.linalg.norm(work.positions - init_pos, axis=1))
                )
                if disp > float(max_displacement):
                    break
            if stop_callback is not None and stop_callback(work, step, curv):
                break

            f_par = float(np.sum(eff_forces * mode)) * mode
            f_mod = (eff_forces - 2.0 * f_par) if curv < 0.0 else -f_par
            if float(np.sum(vel * f_mod)) <= 0.0:
                vel[:] = 0.0
            vel = 0.5 * vel + self.step_size * f_mod
            step_vec = vel
            max_step_cur = float(np.max(np.linalg.norm(step_vec, axis=1)))
            if max_step_cur > self.max_step:
                step_vec = step_vec * (self.max_step / max_step_cur)
            step_vec[~free_mask] = 0.0
            work.positions = work.positions + step_vec

        if not record_trajectory:
            snap = work.copy()
            e_fin, f_fin = _eval_batch_or_loop([snap], self.calc)
            snap.calc = SPC(snap, energy=float(e_fin[0]), forces=f_fin[0])
            snap.info["dimer_curvature"] = float(curv)
            snap.info["dimer_mode"] = mode.copy()
            history.append(snap)
        return DimerResult(lst=history, converged=converged)
