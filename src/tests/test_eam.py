"""EAM: agreement with ASE on a generated setfl file."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.eam import EAM as AseEAM

from arrayff.models import EAM


def _write_table(
    path: pathlib.Path, dr: float = 0.001, nr: int = 6000
) -> pathlib.Path:
    nrho, drho, cutoff = 2000, 0.01, 6.0
    rho = np.arange(nrho) * drho
    r = np.arange(nr) * dr
    embedded = -np.sqrt(rho) + 0.1 * rho
    density = 10.0 * np.clip(1.0 - r / cutoff, 0.0, None) ** 4
    rphi = np.zeros(nr)
    rphi[1:] = 2.0 * (2.5 / r[1:]) ** 6 - 0.5 * (2.5 / r[1:]) ** 3
    with open(path, "w") as handle:
        handle.write("synthetic Cu\n\narrayff test\n1\nCu\n")
        handle.write(f"{nrho} {drho} {nr} {dr} {cutoff}\n")
        handle.write("29 63.546 3.615 FCC\n")
        for values in (embedded, density, rphi):
            handle.write("\n".join(f"{v:.10e}" for v in values) + "\n")
    return path


@pytest.fixture(scope="module")
def table_file(tmp_path_factory):
    return _write_table(tmp_path_factory.mktemp("eam") / "Cu.eam.alloy")


def _atoms():
    return bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))


def test_energy_and_forces_match_ase(table_file):
    atoms = _atoms()
    energy, forces = EAM(table_file).energy_and_forces(atoms)
    atoms.calc = AseEAM(potential=str(table_file))
    # Same not-a-knot cubic spline as ASE: agreement to round-off.
    assert energy == pytest.approx(atoms.get_potential_energy(), rel=1e-9)
    np.testing.assert_allclose(forces, atoms.get_forces(), atol=1e-8)


def test_forces_are_continuous_across_grid_points(tmp_path):
    """The spline slope is continuous, so forces do not jump at knots."""
    path = _write_table(tmp_path / "coarse.eam.alloy", dr=0.01, nr=600)
    calc = EAM(path, skin=0.0)
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True)
    forces = []
    for x in np.linspace(0.0, 0.02, 201):
        moved = atoms.copy()
        moved.positions[0, 0] += x
        forces.append(calc.energy_and_forces(moved)[1][0, 0])
    steps = np.abs(np.diff(forces))
    # A kink would make some steps much larger than the typical one.
    assert steps.max() < 1.01 * np.median(steps)


@pytest.mark.parametrize("backend", ["torch", "jax", "autograd"])
def test_backends_agree(table_file, backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _atoms()
    energy_ref, forces_ref = EAM(table_file).energy_and_forces(atoms)
    energy, forces = EAM(table_file, backend=backend).energy_and_forces(atoms)
    assert energy == pytest.approx(energy_ref, rel=1e-8)
    np.testing.assert_allclose(forces, forces_ref, atol=1e-8)


def test_forces_match_finite_differences(table_file):
    atoms = _atoms()
    calc = EAM(table_file)
    _, forces = calc.energy_and_forces(atoms)
    step = 1e-6
    numeric = np.zeros_like(forces)
    for atom in range(2):
        for axis in range(3):
            moved = atoms.copy()
            moved.positions[atom, axis] += step
            plus = calc.energy(moved)
            moved.positions[atom, axis] -= 2 * step
            minus = calc.energy(moved)
            numeric[atom, axis] = -(plus - minus) / (2 * step)
    np.testing.assert_allclose(forces[:2], numeric[:2], atol=1e-5)


def test_unknown_element(table_file):
    atoms = bulk("Ag", "fcc", a=4.09, cubic=True)
    with pytest.raises(KeyError, match="Z=47"):
        EAM(table_file).energy(atoms)


def test_analytic_matches_autodiff_and_stress(table_file):
    pytest.importorskip("autograd")
    atoms = _atoms()
    calc = EAM(table_file)
    analytic = calc.energy_and_forces(atoms, method="analytic")
    autodiff = calc.energy_and_forces(atoms, method="autodiff")
    assert analytic[0] == pytest.approx(autodiff[0], rel=1e-12)
    np.testing.assert_allclose(analytic[1], autodiff[1], atol=1e-8)
    np.testing.assert_allclose(
        calc.stress(atoms, method="analytic"),
        calc.stress(atoms, method="autodiff"),
        atol=1e-8,
    )


def test_all_bundled_eam_files_parse():
    from arrayff.data import data_dir
    from arrayff.io.eam_setfl import read_eam

    eam_dir = data_dir("eam")
    files = [
        p
        for p in sorted(eam_dir.iterdir())
        if p.suffix in (".alloy", ".fs", ".setfl")
    ]
    assert len(files) >= 20
    for p in files:
        tbl = read_eam(p)
        assert len(tbl.elements) > 0
        assert all(z > 0 for z in tbl.elements)
    # Cu_zhou.eam.alloy declares ``1 Cu`` in line 4 and ``1`` in line 6.
    assert read_eam(eam_dir / "Cu_zhou.eam.alloy").elements == (29,)
    # NiO.eam.fs omits the optional lattice name on O's header line.
    assert read_eam(eam_dir / "NiO.eam.fs").elements == (28, 8)


@pytest.mark.parametrize(
    ("case", "pot_file", "e_atol", "f_atol"),
    [
        ("eam_cu_zhou", "Cu_zhou.eam.alloy", 1e-10, 1e-9),
        ("eam_alcu", "AlCu.eam.alloy", 5e-2, 5e-2),
    ],
)
def test_eam_alloy_matches_lammps_snapshot(
    case: str, pot_file: str, e_atol: float, f_atol: float
):
    from _lammps_snapshot import (
        assert_frames_match,
        load_snapshot,
        unpack_frames,
    )

    frames = unpack_frames(load_snapshot(__file__), case)
    pot = EAM(pot_file, backend="numpy")
    assert_frames_match(
        pot, frames, energy_atol=e_atol, energy_rtol=1e-2, force_atol=f_atol
    )


@pytest.mark.parametrize(
    ("case", "pot_file", "specs", "e_atol", "f_atol"),
    [
        ("eam_cu_zhou", "Cu_zhou.eam.alloy", ["Cu"], 1e-10, 1e-9),
        ("eam_alcu", "AlCu.eam.alloy", ["Al", "Cu"], 5e-2, 5e-2),
    ],
)
def test_eam_alloy_matches_lammps(
    case: str, pot_file: str, specs: list[str], e_atol: float, f_atol: float
):
    from _lammps_snapshot import (
        load_snapshot,
        require_lammps,
        run_lammps_single_point,
        unpack_frames,
    )
    from arrayff.data import resolve_potential

    cmd = require_lammps(pair_styles=("eam/alloy",))
    atoms = unpack_frames(load_snapshot(__file__), case)[0]["atoms"]
    pot_path = resolve_potential(pot_file, "eam")
    pot = EAM(pot_path, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    e_lmp, f_lmp, _ = run_lammps_single_point(
        cmd,
        atoms,
        f"pair_style eam/alloy\npair_coeff * * {pot_path} {' '.join(specs)}",
        specorder=specs,
    )
    assert np.isclose(float(e), e_lmp, atol=e_atol, rtol=1e-2)
    np.testing.assert_allclose(f, f_lmp, atol=f_atol)


def test_eam_torch_large_grid_and_nonzero_endpoint():
    """EAMTorch matches EAM to machine precision for T > 256 grids and
    preserves nonzero table endpoints near the cutoff (AlCu, NiAlH_jea).
    """
    pytest.importorskip("torch")
    from ase import Atoms
    from ase.build import bulk

    from arrayff.models.eam._torch import EAMTorch

    for pot_file, atoms in (
        (
            "AlCu.eam.alloy",
            Atoms("AlCu", positions=[[0.0, 0.0, 0.0], [6.49, 0.0, 0.0]]),
        ),
        (
            "NiAlH_jea.eam.fs",
            bulk("Ni", "fcc", a=3.52, cubic=True),
        ),
    ):
        ref = EAM(pot_file, backend="numpy")
        mod = EAMTorch(pot_file)
        e_ref, f_ref = ref.energy_and_forces(atoms)
        e_mod, f_mod = mod.energy_and_forces(atoms)
        assert float(e_mod) == pytest.approx(float(e_ref), abs=1e-11)
        np.testing.assert_allclose(f_mod, f_ref, atol=1e-11)
