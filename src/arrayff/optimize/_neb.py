import dataclasses as dc
import inspect
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import IO, Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.mep.neb import NEB, DyNEB

from ._helper import (
    CalculatorLike,
    OptimizationResult,
    call_optimization,
    make_calculator,
)


@dc.dataclass(frozen=True)
class NEBResult(OptimizationResult):
    nimages: int

    @property
    def latest(self) -> list[Atoms]:
        """The last recorded images (check ``converged`` separately)."""
        return self.lst[-abs(self.nimages) :]


class BatchedNEB(NEB):
    """NEB band evaluating all interior images in one batched potential call.

    Uses a single :class:`~arrayff.models.base.PotentialBase` instance with
    ``evaluate_batch()`` (avoiding duplicating heavy MLIP weights across
    images) while delegating all spring, tangent, and climbing-image algebra
    to ASE's :class:`ase.mep.neb.NEB`.
    """

    def __init__(
        self,
        images: list[Atoms],
        potential: Any,
        *,
        k: float = 0.1,
        climb: bool = True,
        method: str = "improvedtangent",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            images=images,
            k=k,
            climb=climb,
            method=method,
            allow_shared_calculator=True,
            **kwargs,
        )
        self._potential = potential

    def _populate_endpoints(self) -> None:
        endpoints = [self.images[0], self.images[-1]]
        res = self._potential.evaluate_batch(
            endpoints, properties=("energy", "forces")
        )
        n0 = len(endpoints[0])
        e_arr = np.asarray(res["energy"], dtype=float).reshape(2)
        f_arr = np.asarray(res["forces"], dtype=float)
        endpoints[0].calc = SPC(
            endpoints[0], energy=float(e_arr[0]), forces=f_arr[:n0].copy()
        )
        endpoints[1].calc = SPC(
            endpoints[1], energy=float(e_arr[1]), forces=f_arr[n0:].copy()
        )

    def get_forces(self) -> np.ndarray:
        if self.images[0].calc is None or self.images[-1].calc is None:
            self._populate_endpoints()
        interior = self.images[1:-1]
        if interior:
            res = self._potential.evaluate_batch(
                interior, properties=("energy", "forces")
            )
            e_arr = np.asarray(res["energy"], dtype=float).reshape(
                len(interior)
            )
            f_all = np.asarray(res["forces"], dtype=float)
            offset = 0
            for idx, img in enumerate(interior):
                n = len(img)
                f_img = f_all[offset : offset + n].copy()
                offset += n
                img.calc = SPC(img, energy=float(e_arr[idx]), forces=f_img)
        return super().get_forces()


def _interpolate_neb(
    neb: NEB, method: str, *, mic: bool
) -> None:
    sig = inspect.signature(neb.interpolate).parameters
    if "mic" in sig:
        neb.interpolate(method=method, mic=mic)
    else:
        neb.interpolate(method=method)


def call_neb_raw(
    images: list[Atoms],
    calc: CalculatorLike,
    *,
    climb: bool = True,
    k4spring: float = 0.1,
    dynamic_relaxation: bool = True,
    method4spring: str = "improvedtangent",
    method4interpolate: str | None = None,
    method4opt: str = "FIRE",
    max_steps: int = 100,
    fmax: float = 0.05,
    record_interval: int = 1,
    mic: bool | None = None,
    logfile: IO[str] | Path | str | None = "-",
    allow_shared_calculator: bool = False,
    batched: bool = False,
    pre_relax_steps: int = 0,
    opt_kwargs: Mapping[str, Any] | None = None,
) -> NEBResult:
    """Call NEB method to search transition state."""
    use_mic = bool(images[0].pbc.any()) if mic is None else bool(mic)
    pre_steps = max(0, int(pre_relax_steps))
    initial_climb = False if (climb and pre_steps > 0) else bool(climb)

    batched_pot: Any = None
    if batched:
        probe_calc = make_calculator(calc)
        pot = getattr(probe_calc, "potential", None)
        if (
            pot is not None
            and callable(getattr(pot, "evaluate_batch", None))
            and bool(getattr(pot.capabilities, "batched", False))
        ):
            batched_pot = pot

    if batched_pot is not None:
        neb: NEB = BatchedNEB(
            images=images,
            potential=batched_pot,
            k=k4spring,
            climb=initial_climb,
            method=method4spring,
        )
        if method4interpolate is not None:
            _interpolate_neb(neb, method4interpolate, mic=use_mic)
        neb._populate_endpoints()
    else:
        neb_extra: dict[str, Any] = {}
        neb_sig = inspect.signature(
            DyNEB if dynamic_relaxation else NEB
        ).parameters
        if allow_shared_calculator and "allow_shared_calculator" in neb_sig:
            neb_extra["allow_shared_calculator"] = True
        if dynamic_relaxation:
            options: dict[str, Any] = dict(
                fmax=fmax,
                method=method4spring,
                climb=initial_climb,
                k=k4spring,
                **neb_extra,
            )
            if "dynamic_relaxation" in neb_sig:
                options["dynamic_relaxation"] = True  # ASE < 3.30
            neb = DyNEB(images=images, **options)  # type: ignore[arg-type]
        else:
            neb = NEB(
                images=images,
                method=method4spring,
                climb=initial_climb,
                k=k4spring,
                **neb_extra,
            )

        if method4interpolate is not None:
            _interpolate_neb(neb, method4interpolate, mic=use_mic)

        shared_inst = (
            make_calculator(calc) if allow_shared_calculator else None
        )
        for at in images:
            if shared_inst is not None:
                at.calc = shared_inst
            elif isinstance(calc, Calculator):
                at.calc = deepcopy(calc)
            else:
                at.calc = make_calculator(calc)
            at.calc.reset()  # type: ignore[union-attr]
        for endpoint in (images[0], images[-1]):
            e_ep = float(endpoint.get_potential_energy())
            f_ep = np.asarray(endpoint.get_forces(), dtype=float).copy()
            if shared_inst is not None:
                endpoint.calc = SPC(endpoint, energy=e_ep, forces=f_ep)

    if climb and pre_steps > 0:
        # Two-stage CI-NEB: relax elastic band first without climbing image.
        call_optimization(
            neb,  # type: ignore[arg-type]
            None,
            method=method4opt,
            max_steps=pre_steps,
            fmax=max(fmax * 2.0, fmax),
            record_interval=max(1, pre_steps),
            logfile=logfile,
            record_trajectory=False,
            opt_kwargs=opt_kwargs,
        )
        neb.climb = True

    result = call_optimization(
        neb,  # type: ignore[arg-type]
        None,
        method=method4opt,
        max_steps=max_steps,
        fmax=fmax,
        record_interval=record_interval,
        logfile=logfile,
        opt_kwargs=opt_kwargs,
    )
    return NEBResult(
        lst=result.lst,
        converged=result.converged,
        nimages=len(images),
        nsteps=result.nsteps,
    )


def call_neb(
    atoms: Atoms,
    calc: CalculatorLike,
    final_atoms: Atoms,
    *,
    nimages: int = 5,
    climb: bool = True,
    k4spring: float = 0.1,
    dynamic_relaxation: bool = True,
    method4spring: str = "improvedtangent",
    method4interpolate: str = "idpp",
    method4opt: str = "FIRE",
    max_steps: int = 100,
    fmax: float = 0.05,
    record_interval: int = 1,
    mic: bool | None = None,
    logfile: IO[str] | Path | str | None = "-",
    allow_shared_calculator: bool = False,
    batched: bool = False,
    pre_relax_steps: int = 0,
    optimize_endpoints: bool = True,
    copy_endpoints: bool = True,
    opt_kwargs: Mapping[str, Any] | None = None,
) -> NEBResult:
    """Call NEB method to search transition state."""
    images: list[Atoms] = []
    if nimages < 3:
        raise ValueError("nimages must be at least 3.")
    start_at = atoms.copy() if copy_endpoints else atoms
    end_at = final_atoms.copy() if copy_endpoints else final_atoms
    for k, at in zip(["first", "final"], [start_at, end_at], strict=True):
        if optimize_endpoints:
            res = call_optimization(
                at,
                calc,
                method=method4opt,
                max_steps=max_steps,
                fmax=fmax,
                logfile=logfile,
                opt_kwargs=opt_kwargs,
            )
            if not res.converged:
                raise RuntimeError(
                    f"Optimization did not converge for {k} image."
                )
            images.append(res.latest)
        else:
            images.append(at)
    assert len(images) == 2
    for _ in range(nimages - 2):
        target = images[0].copy()
        images.insert(0, target)
    assert len(images) == nimages
    return call_neb_raw(
        images=images,
        calc=calc,
        climb=climb,
        method4spring=method4spring,
        dynamic_relaxation=dynamic_relaxation,
        method4interpolate=method4interpolate,
        method4opt=method4opt,
        max_steps=max_steps,
        k4spring=k4spring,
        fmax=fmax,
        record_interval=record_interval,
        mic=mic,
        logfile=logfile,
        allow_shared_calculator=allow_shared_calculator,
        batched=batched,
        pre_relax_steps=pre_relax_steps,
        opt_kwargs=opt_kwargs,
    )
