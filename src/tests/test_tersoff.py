"""Tests for Tersoff potentials (standard, mod, zbl)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _lammps_snapshot import (
    assert_frames_match,
    load_snapshot,
    require_lammps,
    run_lammps_single_point,
    unpack_frames,
)
from ase import Atoms
from ase.build import bulk

from arrayff import build_potential
from arrayff.data import resolve_potential
from arrayff.io.export import export
from arrayff.models.tersoff import Tersoff


def _rattled_sic() -> Atoms:
    atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    rng = np.random.default_rng(13)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


def _rattled_si() -> Atoms:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    rng = np.random.default_rng(17)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


@pytest.mark.parametrize(
    ("pot_file", "factory"),
    [
        ("SiC.tersoff", _rattled_sic),
        ("Si.tersoff.mod", _rattled_si),
        ("SiC.tersoff.zbl", _rattled_sic),
    ],
)
def test_tersoff_analytic_vs_autodiff(pot_file: str, factory) -> None:
    pytest.importorskip("autograd")
    atoms = factory()
    pot = Tersoff(pot_file, backend="numpy")
    res_a = pot.evaluate(
        atoms,
        properties=("energy", "energies", "forces", "stress"),
        method="analytic",
    )
    res_ad = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert np.isclose(
        float(res_a["energy"]), float(np.sum(res_a["energies"])), atol=1e-12
    )
    assert np.isclose(
        float(res_a["energy"]), float(res_ad["energy"]), atol=1e-12
    )
    assert np.allclose(res_a["forces"], res_ad["forces"], atol=1e-11)
    assert np.allclose(res_a["stress"], res_ad["stress"], atol=1e-11)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_tersoff_backends(backend: str) -> None:
    if backend != "numpy":
        pytest.importorskip(backend)
        pytest.importorskip("autoray")
    atoms = _rattled_sic()
    ref = Tersoff("SiC.tersoff", backend="numpy")
    pot = build_potential("tersoff", potential="SiC.tersoff", backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-3 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.parametrize(
    ("case", "pot_file", "tol"),
    [
        ("tersoff_sic", "SiC.tersoff", 1e-9),
        ("tersoff_mod_si", "Si.tersoff.mod", 1e-9),
        ("tersoff_zbl_sic", "SiC.tersoff.zbl", 1e-6),
    ],
)
def test_tersoff_matches_lammps_snapshot(
    case: str, pot_file: str, tol: float
) -> None:
    frames = unpack_frames(load_snapshot(__file__), case)
    pot = Tersoff(pot_file, backend="numpy")
    assert_frames_match(pot, frames, energy_atol=tol, force_atol=tol)


@pytest.mark.parametrize(
    ("pot_file", "style", "specs", "factory", "tol"),
    [
        ("SiC.tersoff", "tersoff", ["Si", "C"], _rattled_sic, 1e-9),
        ("Si.tersoff.mod", "tersoff/mod", ["Si"], _rattled_si, 1e-9),
        ("SiC.tersoff.zbl", "tersoff/zbl", ["Si", "C"], _rattled_sic, 1e-6),
    ],
)
def test_tersoff_matches_lammps(
    pot_file: str, style: str, specs: list[str], factory, tol: float
) -> None:
    cmd = require_lammps(pair_styles=(style,))
    atoms = factory()
    pot_path = resolve_potential(pot_file, "tersoff")
    pot = Tersoff(pot_path, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    pe, fl, _ = run_lammps_single_point(
        cmd,
        atoms,
        f"pair_style {style}\npair_coeff * * {pot_path} {' '.join(specs)}",
        specorder=specs,
    )
    assert np.isclose(float(e), pe, atol=tol, rtol=tol)
    assert np.allclose(f, fl, atol=tol)


def test_tersoff_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.models.tersoff._torch import TersoffTorch

    atoms = _rattled_sic()
    mod = TersoffTorch("SiC.tersoff")
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.B_param.grad is not None
    grad = float(mod.B_param.grad[0, 1].detach().item())
    # Symmetrized B_param uses 0.5*(B + B.T), so perturb [0, 1] directly.
    eps = 1e-6
    with torch.no_grad():
        orig = float(mod.B_param[0, 1].item())
        mod.B_param[0, 1] = orig + eps
        ep = float(mod.energy_tensor(atoms).detach().item())
        mod.B_param[0, 1] = orig - eps
        em = float(mod.energy_tensor(atoms).detach().item())
        mod.B_param[0, 1] = orig
    assert np.isclose(grad, (ep - em) / (2.0 * eps), atol=1e-5, rtol=1e-4)

    out_path = tmp_path / "trained.tersoff"
    export(mod, out_path)
    reloaded = Tersoff(out_path, backend="numpy")
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )


def test_tersoff_d0_modc_and_export_suffixes(tmp_path):
    """D=0 (SiC_1990.tersoff) is NaN/warning-free; Si.tersoff.modc parses 21
    tokens with c0 + alpha^m; directory export picks variant-specific suffix.
    """
    from ase import Atoms
    from ase.build import bulk

    sic = _rattled_sic()
    t90 = Tersoff("SiC_1990.tersoff", backend="numpy")
    e90, f90 = t90.energy_and_forces(sic)
    assert np.isfinite(e90) and np.all(np.isfinite(f90))

    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(0.08, seed=6)
    tmc = Tersoff("Si.tersoff.modc", backend="numpy")
    assert tmc.variant == "modc"
    emc, fmc = tmc.energy_and_forces(si)
    fmc_fd = tmc.energy_and_forces(si, method="finite-difference")[1]
    assert np.isfinite(emc)
    np.testing.assert_allclose(fmc, fmc_fd, atol=1e-6)

    # Transition-zone dimer (r = R -> fc = 0.5, dfc != 0) checks dfc * c0.
    si2 = Atoms(
        "Si2",
        positions=[[5.0, 5.0, 5.0], [5.0 + 2.87478837, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
    )
    _, f2 = tmc.energy_and_forces(si2)
    f2_fd = tmc.energy_and_forces(si2, method="finite-difference")[1]
    np.testing.assert_allclose(f2, f2_fd, atol=1e-6)

    # Directory export preserves .tersoff.mod / .tersoff.modc / .tersoff.zbl.
    for fname, expected_suffix in (
        ("Si.tersoff.mod", ".tersoff.mod"),
        ("Si.tersoff.modc", ".tersoff.modc"),
        ("SiC.tersoff.zbl", ".tersoff.zbl"),
    ):
        pot = Tersoff(fname, backend="numpy")
        sub = tmp_path / fname.replace(".", "_")
        sub.mkdir()
        written = export(pot, sub)
        assert len(written) == 1
        assert written[0].name.endswith(expected_suffix)
        reloaded = Tersoff(written[0], backend="numpy")
        assert reloaded.variant == pot.variant
        probe = sic if "SiC" in fname else si
        assert reloaded.energy(probe) == pytest.approx(
            pot.energy(probe), abs=1e-10
        )

    # Non-unit beta in tersoff/mod/c must enter b_ij = (1 + (beta*zeta)^eta)^q,
    # and _infer_variant recognizes .mod/.modc/+tersoff.mod filenames.
    import dataclasses as dc
    from arrayff.io.tersoff import (
        TersoffParameters,
        read_tersoff,
        write_tersoff,
    )

    orig_p = tmc.potential_params
    e0 = orig_p.entry("Si", "Si", "Si")
    p_beta2 = TersoffParameters(
        entries={("Si", "Si", "Si"): dc.replace(e0, beta=2.0)},
        elements=("Si",),
        variant="modc",
    )
    tmc_b2 = Tersoff(p_beta2, backend="numpy")
    e_b2, f_b2 = tmc_b2.energy_and_forces(si)
    assert abs(e_b2 - emc) > 0.1
    f_b2_fd = tmc_b2.energy_and_forces(si, method="finite-difference")[1]
    np.testing.assert_allclose(f_b2, f_b2_fd, atol=1e-6)
    p_short = tmp_path / "custom.modc"
    write_tersoff(p_beta2, p_short)
    assert read_tersoff(p_short).variant == "modc"
    p_plus = tmp_path / "Si.streitz+tersoff.mod"
    write_tersoff(Tersoff("Si.tersoff.mod").potential_params, p_plus)
    assert read_tersoff(p_plus).variant == "mod"


def test_tersoff_d0_and_modc_match_lammps():
    from ase.build import bulk
    from _lammps_snapshot import require_lammps, run_lammps_single_point
    from arrayff.data import resolve_potential

    cmd = require_lammps(pair_styles=("tersoff", "tersoff/mod/c"))
    sic = _rattled_sic()
    p90 = resolve_potential("SiC_1990.tersoff", "tersoff")
    e90, f90 = Tersoff(p90, backend="numpy").energy_and_forces(sic)
    pe90, fl90, _ = run_lammps_single_point(
        cmd,
        sic,
        f"pair_style tersoff\npair_coeff * * {p90} Si C",
        specorder=["Si", "C"],
    )
    assert np.isclose(e90, pe90, atol=1e-10)
    assert np.allclose(f90, fl90, atol=1e-10)

    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(0.08, seed=6)
    pmc = resolve_potential("Si.tersoff.modc", "tersoff")
    emc, fmc = Tersoff(pmc, backend="numpy").energy_and_forces(si)
    pemc, flmc, _ = run_lammps_single_point(
        cmd,
        si,
        f"pair_style tersoff/mod/c\npair_coeff * * {pmc} Si",
        specorder=["Si"],
    )
    assert np.isclose(emc, pemc, atol=1e-10)
    assert np.allclose(fmc, flmc, atol=1e-10)
