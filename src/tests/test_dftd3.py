"""Tests for the Grimme DFT-D3 dispersion potential across backends."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from arrayff.models import DFTD3, build_potential


def _water_dimer() -> Atoms:
    atoms = Atoms(
        "OH2OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.957, 0.0, 0.0],
            [-0.240, 0.927, 0.0],
            [2.900, 0.100, 0.200],
            [3.820, 0.250, -0.100],
            [2.650, -0.820, 0.150],
        ],
    )
    return atoms


def _periodic_cu() -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.06, seed=7)
    return atoms


@pytest.mark.parametrize("damping", ["bj", "bjm", "zero", "zerom"])
def test_dftd3_analytic_forces_match_finite_differences(damping: str) -> None:
    atoms = _water_dimer()
    pot = DFTD3(damping=damping, functional="pbe", cutoff=8.0, backend="numpy")
    e_analytic, f_analytic = pot.energy_and_forces(atoms, method="analytic")
    assert np.isfinite(e_analytic)
    assert e_analytic < 0.0
    f_fd = pot.energy_and_forces(atoms, method="finite-difference")[1]
    np.testing.assert_allclose(f_analytic, f_fd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("damping", ["bj", "zero", "zerom"])
def test_dftd3_periodic_forces_and_stress_match_fd(damping: str) -> None:
    atoms = _periodic_cu()
    pot = DFTD3(
        damping=damping,
        functional="pbe",
        cutoff=6.5,
        cn_cutoff=5.5,
        backend="numpy",
    )
    out = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="analytic"
    )
    assert out["energy"] < 0.0
    f_fd = pot.energy_and_forces(atoms, method="finite-difference")[1]
    s_fd = pot.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(out["forces"], f_fd, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out["stress"], s_fd, rtol=1e-5, atol=1e-5)


def test_dftd3_per_atom_energies_sum_to_total() -> None:
    atoms = _water_dimer()
    pot = DFTD3(damping="bj", functional="pbe", cutoff=8.0, backend="numpy")
    e_tot = pot.energy(atoms)
    e_atoms = pot.energies(atoms)
    assert e_atoms.shape == (len(atoms),)
    assert float(e_atoms.sum()) == pytest.approx(e_tot, rel=1e-12, abs=1e-12)


def test_dftd3_composite_with_lj_via_registry() -> None:
    atoms = molecule("CH4")
    lj = build_potential("lj", backend="numpy")
    d3 = build_potential("d3", backend="numpy", damping="bj", functional="pbe")
    comp = build_potential(
        "lj+d3",
        backend="numpy",
        dftd3={"damping": "bj", "functional": "pbe"},
    )
    e_c, f_c = comp.energy_and_forces(atoms)
    e_lj, f_lj = lj.energy_and_forces(atoms)
    e_d3, f_d3 = d3.energy_and_forces(atoms)
    assert e_c == pytest.approx(e_lj + e_d3, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(f_c, f_lj + f_d3, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("damping", ["bj", "zero"])
def test_dftd3_torch_matches_numpy_and_has_parameter_gradients(
    damping: str,
) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.models.dispersion._torch import DFTD3Torch

    atoms = _water_dimer()
    ref = DFTD3(damping=damping, functional="pbe", cutoff=8.0, backend="numpy")
    e_ref, f_ref = ref.energy_and_forces(atoms, method="analytic")

    pot_torch = DFTD3(
        damping=damping, functional="pbe", cutoff=8.0, backend="torch"
    )
    e_ad, f_ad = pot_torch.energy_and_forces(atoms, method="autodiff")
    assert e_ad == pytest.approx(e_ref, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(f_ad, f_ref, rtol=1e-10, atol=1e-10)

    module = DFTD3Torch(damping=damping, functional="pbe", cutoff=8.0)
    out = module.evaluate(atoms, properties=("energy", "forces"))
    assert out["energy"] == pytest.approx(e_ref, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(out["forces"], f_ref, rtol=1e-10, atol=1e-10)

    system, nbrs, params = module._context(atoms)
    energy = module.total_energy(system, nbrs, params)
    energy.backward()
    for name, p in module.named_parameters():
        assert p.grad is not None and float(p.grad.abs().item()) > 0.0, name
    _ = torch


def test_dftd3_jax_matches_numpy() -> None:
    jax = pytest.importorskip("jax")
    pytest.importorskip("autoray")
    atoms = _water_dimer()
    ref = DFTD3(damping="bj", functional="pbe", cutoff=8.0, backend="numpy")
    e_ref, f_ref = ref.energy_and_forces(atoms, method="analytic")

    pot_jax = DFTD3(
        damping="bj", functional="pbe", cutoff=8.0, backend="jax", jit=False
    )
    e_j, f_j = pot_jax.energy_and_forces(atoms, method="autodiff")
    tol = 1e-10 if bool(jax.config.read("jax_enable_x64")) else 1e-6
    assert e_j == pytest.approx(e_ref, rel=tol, abs=tol)
    np.testing.assert_allclose(f_j, f_ref, rtol=tol * 10, atol=tol * 10)
