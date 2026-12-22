"""Tests for arrayff.optimize submodule."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100, molecule
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.constraints import FixAtoms

from arrayff.optimize import (
    DimerResult,
    NEBResult,
    OptimizationResult,
    call_dimer,
    call_dimer_displace,
    call_neb,
    call_optimization,
    call_vib,
)
from arrayff.optimize._helper import OPTIMIZE_METHODS
from arrayff.optimize._neb import call_neb_raw

SIGMA = 3.405
EPSILON = 0.01032
CUTOFF = 10.0


def _lj_calc():
    """Create an ASE Lennard-Jones calculator."""
    return LennardJones(sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF)


def _ar_cluster():
    """Create a small Ar cluster."""
    return Atoms(
        "Ar4",
        positions=[
            [0.0, 0.0, 0.0],
            [3.5, 0.0, 0.0],
            [0.0, 3.5, 0.0],
            [3.5, 3.5, 0.0],
        ],
        cell=None,
        pbc=False,
    )


def test_optimization_result_basic():
    """Test OptimizationResult dataclass."""
    atoms = _ar_cluster()
    result = OptimizationResult(lst=[atoms], converged=True)
    assert result.converged is True
    assert len(result.lst) == 1
    assert result.latest is atoms


def test_call_optimization_basic():
    """Test basic structure optimization."""
    atoms = _ar_cluster()
    calc = _lj_calc()
    result = call_optimization(
        atoms, calc, method="LBFGS", max_steps=50, fmax=0.01
    )
    assert isinstance(result, OptimizationResult)
    assert len(result.lst) > 0
    # After optimization, forces should be small
    optimized = result.latest
    forces = optimized.get_forces()
    assert np.linalg.norm(forces, axis=1).max() < 0.1


def test_call_optimization_methods():
    """Test that different optimizer methods work."""
    atoms = _ar_cluster()
    calc = _lj_calc()
    for method in ["LBFGS", "BFGS", "FIRE"]:
        atoms_copy = atoms.copy()
        result = call_optimization(
            atoms_copy, calc, method=method, max_steps=50, fmax=0.05
        )
        assert isinstance(result, OptimizationResult)
        assert len(result.lst) > 0


def test_call_optimization_invalid_method():
    """Test that invalid method raises ValueError."""
    atoms = _ar_cluster()
    calc = _lj_calc()
    with pytest.raises(ValueError):
        call_optimization(atoms, calc, method="InvalidMethod", max_steps=10)


def test_call_vib():
    """Test vibration analysis."""
    from ase.calculators.emt import EMT

    atoms = molecule("H2O")
    calc = EMT()
    # Optimize first to avoid imaginary frequencies
    result = call_optimization(
        atoms, calc, method="LBFGS", max_steps=50, fmax=0.01
    )
    optimized = result.latest
    freq, modes = call_vib(optimized.copy(), calc)
    assert freq.shape[0] == 9  # 3N = 3*3 = 9 for H2O
    assert modes.shape == (9, 3, 3)
    # Six frequencies should be near zero (translations/rotations)
    # After ignore_fqmin=10, they should be set to 1e-5
    near_zero = np.abs(freq) < 100
    assert near_zero.sum() >= 5  # At least translations + rotations


def test_call_dimer_basic():
    """Test basic dimer calculation."""
    # Use a simple double-well potential scenario
    atoms = _ar_cluster()
    atoms.positions[0] += 0.5  # Displace one atom to create non-equilibrium
    calc = _lj_calc()
    result = call_dimer(atoms, calc, max_steps=5, fmax=0.1, logfile="-")
    assert isinstance(result, DimerResult)
    assert len(result.lst) >= 2  # Initial + at least one step
    assert result.lst[0].info.get("dimer_curvature") is not None


def test_call_dimer_displace():
    """Test call_dimer_displace returns displacement vector."""
    atoms = _ar_cluster()
    calc = _lj_calc()
    displacement = call_dimer_displace(atoms, calc, logfile="-")
    assert displacement.shape == (4, 3)  # 4 atoms, 3 dimensions


def test_call_neb_basic():
    """Test basic NEB calculation."""
    # Create initial and final states by displacing one atom
    initial = _ar_cluster()
    final = _ar_cluster()
    final.positions[0] += 2.0  # Move first atom by 2 Angstrom

    calc = _lj_calc()
    # Use few images and steps for quick test
    result = call_neb(
        initial,
        calc,
        final,
        nimages=3,
        climb=False,
        max_steps=10,
        fmax=0.1,
        method4interpolate="linear",
    )
    assert isinstance(result, NEBResult)
    assert len(result.lst) > 0


def test_call_neb_raw():
    """Test NEB with raw image list."""
    images = [_ar_cluster() for _ in range(5)]
    # Create path by linearly interpolating positions
    start = _ar_cluster().positions
    end = _ar_cluster().positions.copy()
    end[0] += 2.0
    for i, img in enumerate(images):
        alpha = i / (len(images) - 1)
        img.positions = start * (1 - alpha) + end * alpha

    calc = _lj_calc()
    result = call_neb_raw(
        images,
        calc,
        climb=False,
        max_steps=5,
        fmax=0.2,
        method4spring="improvedtangent",
    )
    assert isinstance(result, OptimizationResult)
    assert len(result.lst) > 0


def test_neb_passes_fmax_to_dyneb(monkeypatch):
    """DyNEB must use the optimizer fmax, not its own 0.05 default."""
    import arrayff.optimize._neb as neb_module

    captured = {}
    real = neb_module.DyNEB

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(neb_module, "DyNEB", spy)
    images = [_ar_cluster() for _ in range(3)]
    images[-1].positions[0] += 2.0
    call_neb_raw(
        images,
        _lj_calc(),
        climb=False,
        max_steps=1,
        fmax=0.02,
        method4interpolate="linear",
    )
    assert captured["fmax"] == 0.02


def test_call_dimer_without_mask():
    """mask=None with parse_mask_from_atoms=False moves every atom."""
    atoms = _ar_cluster()
    atoms.positions[0] += 0.5
    result = call_dimer(
        atoms,
        _lj_calc(),
        parse_mask_from_atoms=False,
        max_steps=2,
        fmax=0.1,
        logfile=None,
    )
    assert isinstance(result, DimerResult)


def test_record_interval_keeps_last_step():
    full = call_optimization(
        molecule("C6H6"), EMT(), fmax=1e-4, record_interval=1
    )
    sparse = call_optimization(
        molecule("C6H6"), EMT(), fmax=1e-4, record_interval=4
    )
    assert sparse.converged
    assert len(sparse.lst) < len(full.lst)
    np.testing.assert_allclose(
        sparse.latest.positions, full.latest.positions, atol=1e-12
    )
    with pytest.raises(ValueError, match="record_interval"):
        call_optimization(molecule("H2O"), EMT(), record_interval=0)


def test_call_optimization_logfile_trajectory_and_no_record(tmp_path):
    from ase.io import read

    traj_path = tmp_path / "opt.traj"
    log_path = tmp_path / "opt.log"
    res = call_optimization(
        molecule("H2O"),
        EMT(),
        fmax=1e-2,
        logfile=str(log_path),
        trajectory=str(traj_path),
        record_trajectory=False,
    )
    assert res.converged
    assert len(res.lst) == 1
    assert log_path.is_file() and log_path.stat().st_size > 0
    frames = read(str(traj_path), index=":")
    assert isinstance(frames, list) and len(frames) >= 2
    # Appending to the same trajectory preserves previous frames.
    n_prev = len(frames)
    res2 = call_optimization(
        res.latest.copy(),
        EMT(),
        fmax=1e-3,
        trajectory=str(traj_path),
        append_trajectory=True,
        record_trajectory=False,
    )
    assert res2.converged
    frames2 = read(str(traj_path), index=":")
    assert isinstance(frames2, list) and len(frames2) >= n_prev + 1


def test_neb_latest_without_convergence():
    images = [_ar_cluster() for _ in range(3)]
    images[-1].positions[0] += 2.0
    result = call_neb_raw(
        images,
        _lj_calc(),
        climb=False,
        max_steps=1,
        fmax=1e-6,
        method4interpolate="linear",
    )
    assert not result.converged
    assert len(result.latest) == 3


def test_version_matches_metadata():
    from importlib.metadata import version

    import arrayff

    assert arrayff.__version__ == version("arrayff")


def test_optimize_methods() -> None:
    for k, cls in OPTIMIZE_METHODS.items():
        print(k, cls)


def test_optimize() -> None:
    res = call_optimization(
        molecule("C6H6"),
        EMT(),
        fmax=1e-4,
    )
    print(res.converged)
    print(res.lst[-1])
    for i, r in enumerate(res.lst):
        print(i, r.get_potential_energy())
    assert len(res.lst) == 10
    assert res.converged


def test_dimer() -> None:
    atoms = fcc100("Pt", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    mask = [atom.tag > 0 for atom in atoms]
    atoms.set_constraint(FixAtoms(mask=mask))
    displacement_vector = [[0.0] * 3] * 5
    displacement_vector[-1][1] = -0.1
    displacement_vector = np.array(displacement_vector)

    res = call_dimer(
        atoms,
        EMT(),
        displacement=displacement_vector,
        fmax=0.01,
    )
    for i, r in enumerate(res.lst):
        print(i, r.get_potential_energy())
    assert len(res.lst) == 19
    assert res.converged


def test_neb() -> None:
    slab = fcc100("Al", size=(2, 2, 3))
    add_adsorbate(slab, "Au", 1.7, "hollow")
    slab.center(axis=2, vacuum=4.0)
    mask = [atom.tag > 1 for atom in slab]
    slab.set_constraint(FixAtoms(mask=mask))

    last = slab.copy()
    last[-1].x += slab.cell.array[0, 0] / 2

    res = call_neb(
        slab,
        EMT(),
        last,
        method4opt="BFGS",
        nimages=5,
    )
    assert len(res.lst) == 5 * 17
    assert res.converged
    arr = np.array([at.get_potential_energy() for at in res.lst]).reshape(-1, 5)
    np.set_printoptions(precision=5)
    print(arr)


def test_optimize_append_step0_extra_results_aseneb_and_dimer_edge():
    """Regressions: ODE12r excluded, append_trajectory keeps step 0, extra
    calculator results filtered cleanly, aseneb evaluates endpoints, and
    call_dimer handles max_steps=0 without bogus curvature or duplicate frames.
    """
    from ase.calculators.calculator import Calculator

    assert "ODE12r" not in OPTIMIZE_METHODS

    class _ExtraKeyCalc(Calculator):
        implemented_properties = ("energy", "forces")

        def __init__(self):
            super().__init__()
            self._inner = EMT()

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=None
        ):
            changes = system_changes or ["positions"]
            super().calculate(atoms, properties, changes)
            self._inner.calculate(self.atoms, properties, changes)
            self.results = dict(self._inner.results)
            self.results["virial"] = np.zeros((3, 3))

    res = call_optimization(
        molecule("H2O"),
        _ExtraKeyCalc(),
        fmax=1e-2,
        append_trajectory=True,
        record_trajectory=True,
    )
    assert res.converged and len(res.lst) >= 2
    assert np.isfinite(res.lst[0].get_potential_energy())

    # aseneb must evaluate both fixed endpoints.
    images = [_ar_cluster() for _ in range(4)]
    images[-1].positions[0] += 1.5
    neb_res = call_neb_raw(
        images,
        _lj_calc(),
        climb=False,
        max_steps=2,
        fmax=0.2,
        method4spring="aseneb",
        method4interpolate="linear",
    )
    assert np.isfinite(neb_res.latest[0].get_potential_energy())
    assert np.isfinite(neb_res.latest[-1].get_potential_energy())

    # call_dimer with max_steps=0 must not displace atoms or crash.
    ar = _ar_cluster()
    pos0 = ar.positions.copy()
    disp = np.zeros((len(ar), 3))
    disp[0, 0] = 0.1
    dres0 = call_dimer(
        ar,
        _lj_calc(),
        displacement=disp,
        parse_mask_from_atoms=False,
        max_steps=0,
        fmax=0.05,
        logfile=None,
    )
    assert len(dres0.lst) == 1
    np.testing.assert_allclose(dres0.latest.positions, pos0)
    assert dres0.latest.info["dimer_curvature"] != 100.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
