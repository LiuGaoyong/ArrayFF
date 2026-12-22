import dataclasses as dc
import inspect
from copy import deepcopy

from ase import Atoms
from ase.calculators.calculator import Calculator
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
) -> NEBResult:
    """Call NEB method to search transition state.

    Parameters
    ----------
    images : list[Atoms]
        The images to optimize.
    calc : CalculatorLike
        A potential spec or calculator factory (one fresh calculator per
        image), or a calculator instance (deep-copied per image).
    climb : bool, optional
        Whether to climb. Defaults to True.
    k4spring : float, optional
        The spring constant. Defaults to 0.1.
    dynamic_relaxation : bool, optional
        Whether to use dynamic relaxation. Defaults to True.
        True skips images with forces below the convergence criterion.
        This is updated after each force call; if a previously converged
        image goes out of tolerance (due to spring adjustments between
        the image and its neighbors), it will be optimized again.
        False reverts to the default NEB implementation.
    method4spring : str | None, optional
        The method to use for spring optimization. Defaults to None.
        Choice betweeen five methods:

            * aseneb: legacy ase NEB implementation
            * improvedtangent: Paper I NEB implementation (default)
            * eb: Paper III full spring force implementation
            * spline: Paper IV spline interpolation (supports precon)
            * string: Paper IV string method (supports precon)

    method4interpolate : str | None, optional
        Method by which to interpolate the images first: 'linear' or 'idpp'
        (``None`` keeps the given positions). linear provides a standard
        straight-line interpolation, while idpp uses an image-dependent pair
        potential.
    record_interval : int, optional
        Record every ``record_interval``-th optimizer step (the final step is
        always recorded). Defaults to 1.


    Paper I:
        G. Henkelman, B. P. Uberuaga, and H. Jonsson, Chem. Phys,
        113, 9901 (2000).
        :doi:`10.1063/1.1329672`
    Paper III:
        E. L. Kolsbjerg, M. N. Groves, and B. Hammer, J. Chem. Phys,
        145, 094107 (2016)
        :doi:`10.1063/1.4961868`
    Paper IV:
        S. Makri, C. Ortner and J. R. Kermode, J. Chem. Phys.
        150, 094109 (2019)
        https://dx.doi.org/10.1063/1.5064465


    Returns:
    -------
    NEBResult
        The optimized images trajectory and whether the optimization converged.
    """
    if dynamic_relaxation:
        # DyNEB zeroes the forces of images below its own ``fmax``; it must
        # match the optimizer tolerance or convergence is reported early.
        options = dict(fmax=fmax, method=method4spring, climb=climb, k=k4spring)
        if "dynamic_relaxation" in inspect.signature(DyNEB).parameters:
            options["dynamic_relaxation"] = True  # ASE < 3.30
        neb = DyNEB(images=images, **options)  # type: ignore
    else:
        neb = NEB(
            images=images,
            method=method4spring,
            climb=climb,
            k=k4spring,
        )

    if method4interpolate is not None:
        neb.interpolate(method=method4interpolate)
    for at in images:
        if isinstance(calc, Calculator):
            at.calc = deepcopy(calc)
        else:
            at.calc = make_calculator(calc)
        at.calc.reset()  # type: ignore
    # Ensure fixed endpoints carry evaluated energy/forces even under
    # spring methods such as 'aseneb' that never query endpoint calculators.
    for endpoint in (images[0], images[-1]):
        endpoint.get_potential_energy()
        endpoint.get_forces()
    result = call_optimization(
        neb,  # type: ignore[arg-type]
        None,
        method=method4opt,
        max_steps=max_steps,
        fmax=fmax,
        record_interval=record_interval,
    )
    return NEBResult(
        lst=result.lst,
        converged=result.converged,
        nimages=len(images),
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
) -> NEBResult:
    """Call NEB method to search transition state.

    Parameters
    ----------
    atoms : Atoms
        The atoms to optimize.
    calc : CalculatorLike
        A potential spec or calculator factory (one fresh calculator per
        image), or a calculator instance (deep-copied per image).
    final_atoms : Atoms
        The final atoms to optimize.
    nimages : int, optional
        The number of images. Defaults to 5.
    climb : bool, optional
        Whether to climb. Defaults to True.
    k4spring : float, optional
        The spring constant. Defaults to 0.1.
    dynamic_relaxation : bool, optional
        Whether to use dynamic relaxation. Defaults to True.
        True skips images with forces below the convergence criterion.
        This is updated after each force call; if a previously converged
        image goes out of tolerance (due to spring adjustments between
        the image and its neighbors), it will be optimized again.
        False reverts to the default NEB implementation.
    method4spring : str | None, optional
        The method to use for spring optimization. Defaults to None.
        Choice betweeen five methods:

            * aseneb: legacy ase NEB implementation
            * improvedtangent: Paper I NEB implementation (default)
            * eb: Paper III full spring force implementation
            * spline: Paper IV spline interpolation (supports precon)
            * string: Paper IV string method (supports precon)

    method4interpolate : str, optional
        Method by which to interpolate the images: 'idpp' (default) or
        'linear'. idpp uses an image-dependent pair potential and avoids
        unphysically short distances; linear is a straight-line path.
    record_interval : int, optional
        Record every ``record_interval``-th optimizer step (the final step is
        always recorded). Defaults to 1.


    Paper I:
        G. Henkelman and H. Jonsson, Chem. Phys, 113, 9978 (2000).
        :doi:`10.1063/1.1323224`

    Paper II:
        G. Henkelman, B. P. Uberuaga, and H. Jonsson, Chem. Phys,
        113, 9901 (2000).
        :doi:`10.1063/1.1329672`

    Paper III:
        E. L. Kolsbjerg, M. N. Groves, and B. Hammer, J. Chem. Phys,
        145, 094107 (2016)
        :doi:`10.1063/1.4961868`

    Paper IV:
        S. Makri, C. Ortner and J. R. Kermode, J. Chem. Phys.
        150, 094109 (2019)
        https://dx.doi.org/10.1063/1.5064465


    Returns:
    -------
    NEBResult
        The optimized images trajectory and whether the optimization converged.
    """
    images: list[Atoms] = []
    if nimages < 3:
        raise ValueError("nimages must be at least 3.")
    for k, at in zip(["first", "final"], [atoms, final_atoms], strict=True):
        res = call_optimization(
            at,
            calc,
            method=method4opt,
            max_steps=max_steps,
            fmax=fmax,
        )
        if not res.converged:
            raise RuntimeError(f"Optimization did not converge for {k} image.")
        images.append(res.latest)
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
    )
