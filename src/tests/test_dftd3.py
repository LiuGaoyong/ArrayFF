"""Tests for the Grimme DFT-D3 dispersion potential across backends."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from arrayff.models import DFTD3, build_potential


def _water_dimer() -> Atoms:
    return Atoms(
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


def _periodic_cu() -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.06, seed=7)
    return atoms


def _manual_fd_forces(
    pot: DFTD3, atoms: Atoms, h: float = 1e-5
) -> np.ndarray:
    """True central finite-difference forces (does not use analytic forces)."""
    forces = np.zeros((len(atoms), 3), dtype=float)
    base = atoms.copy()
    for i in range(len(atoms)):
        for axis in range(3):
            a_p = base.copy()
            a_p.positions[i, axis] += h
            a_m = base.copy()
            a_m.positions[i, axis] -= h
            forces[i, axis] = -(pot.energy(a_p) - pot.energy(a_m)) / (2.0 * h)
    return forces


@pytest.mark.parametrize("damping", ["bj", "bjm", "zero", "zerom"])
def test_dftd3_analytic_forces_match_true_fd(damping: str) -> None:
    atoms = _water_dimer()
    extra = {"s8": 0.5} if damping == "zerom" else {}
    pot = DFTD3(
        damping=damping, functional="pbe", cutoff=8.0, backend="numpy", **extra
    )
    e_analytic, f_analytic = pot.energy_and_forces(atoms, method="analytic")
    assert np.isfinite(e_analytic)
    assert e_analytic < 0.0
    f_fd = _manual_fd_forces(pot, atoms)
    np.testing.assert_allclose(f_analytic, f_fd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("damping", ["bj", "bjm", "zero", "zerom"])
def test_dftd3_periodic_forces_and_stress_match_true_fd(damping: str) -> None:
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
    # Check manual FD forces on a subset of atoms and full FD stress.
    h = 1e-5
    f_fd = np.zeros((4, 3), dtype=float)
    for i in range(4):
        for axis in range(3):
            a_p = atoms.copy()
            a_p.positions[i, axis] += h
            a_m = atoms.copy()
            a_m.positions[i, axis] -= h
            f_fd[i, axis] = -(pot.energy(a_p) - pot.energy(a_m)) / (2.0 * h)
    s_fd = pot.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(out["forces"][:4], f_fd, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out["stress"], s_fd, rtol=1e-5, atol=1e-5)


def test_dftd3_factorized_matches_exact_ar2_analytical_formula() -> None:
    """Exact Ar2 single-reference check vs analytic Grimme D3-BJ formula."""
    from ase import units

    r_ang = 3.76
    atoms = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [r_ang, 0.0, 0.0]])
    pot = DFTD3(
        damping="bj",
        functional="pbe",
        cutoff=15.0,
        smoothing=False,
        backend="numpy",
    )
    # Ar has a single reference point (CN=0) in Grimme D3 table.
    c6_ar = float(pot._d3_table["c6ab"][18, 18, 0, 0, 0])
    r2r4_ar = float(pot._d3_table["r2r4"][18])
    three_q = 3.0 * r2r4_ar * r2r4_ar
    r_b = r_ang / float(units.Bohr)
    r_bj = 0.4289 * np.sqrt(three_q) + 4.4407
    e_expected = -float(units.Hartree) * c6_ar * (
        1.0 / (r_b**6 + r_bj**6) + 0.7875 * three_q / (r_b**8 + r_bj**8)
    )
    assert pot.energy(atoms) == pytest.approx(e_expected, rel=1e-12, abs=1e-12)


def test_dftd3_per_atom_energies_batch_padded_and_element_map() -> None:
    atoms = _water_dimer()
    pot = DFTD3(damping="bj", functional="pbe", cutoff=8.0, backend="numpy")
    e_tot = pot.energy(atoms)
    e_atoms = pot.energies(atoms)
    assert e_atoms.shape == (len(atoms),)
    assert float(e_atoms.sum()) == pytest.approx(e_tot, rel=1e-12, abs=1e-12)

    # Padded layout agrees with edge-list half-edge path.
    pot_pad = DFTD3(
        damping="bj",
        functional="pbe",
        cutoff=8.0,
        layout="padded",
        backend="numpy",
    )
    e_p, f_p = pot_pad.energy_and_forces(atoms)
    e_e, f_e = pot.energy_and_forces(atoms)
    assert e_p == pytest.approx(e_e, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(f_p, f_e, rtol=1e-12, atol=1e-12)

    # Batch evaluation agrees with single-frame calls.
    ch4 = molecule("CH4")
    batch = pot.evaluate_batch(
        [atoms, ch4], properties=("energy", "forces")
    )
    assert float(batch["energy"][0]) == pytest.approx(e_tot, rel=1e-12)
    assert float(batch["energy"][1]) == pytest.approx(
        pot.energy(ch4), rel=1e-12
    )

    # element_map remaps dummy atomic numbers cleanly.
    mapped_atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [3.76, 0.0, 0.0]])
    ar2 = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [3.76, 0.0, 0.0]])
    pot_map = DFTD3(
        damping="bj",
        functional="pbe",
        cutoff=10.0,
        element_map={18: 2},
        backend="numpy",
    )
    assert pot_map.energy(mapped_atoms) == pytest.approx(
        DFTD3(damping="bj", functional="pbe", cutoff=10.0, backend="numpy")
        .energy(ar2),
        rel=1e-12,
    )

    # Cuton validation.
    with pytest.raises(ValueError, match="cuton"):
        DFTD3(cutoff=8.0, cuton=9.0, backend="numpy")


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


@pytest.mark.parametrize("damping", ["bj", "bjm", "zero", "zerom"])
def test_dftd3_torch_matches_numpy_gradients_and_export(
    damping: str, tmp_path
) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.io.export import export
    from arrayff.models.dispersion._torch import DFTD3Torch

    atoms = _water_dimer()
    extra = {"s8": 0.5} if damping == "zerom" else {}
    ref = DFTD3(
        damping=damping, functional="pbe", cutoff=8.0, backend="numpy", **extra
    )
    e_ref, f_ref = ref.energy_and_forces(atoms, method="analytic")

    pot_torch = DFTD3(
        damping=damping, functional="pbe", cutoff=8.0, backend="torch", **extra
    )
    e_ad, f_ad = pot_torch.energy_and_forces(atoms, method="autodiff")
    assert e_ad == pytest.approx(e_ref, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(f_ad, f_ref, rtol=1e-10, atol=1e-10)

    module = DFTD3Torch(damping=damping, functional="pbe", cutoff=8.0, **extra)
    out = module.evaluate(atoms, properties=("energy", "forces"))
    assert out["energy"] == pytest.approx(e_ref, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(out["forces"], f_ref, rtol=1e-10, atol=1e-10)

    # Parameter gradients against finite differences.
    system, nbrs, params = module._context(atoms)
    energy = module.total_energy(system, nbrs, params)
    energy.backward()
    eps = 1e-6
    for name, p in module.named_parameters():
        assert p.grad is not None, name
        g_ad = float(p.grad.detach().item())
        with torch.no_grad():
            orig = float(p.item())
            p.fill_(orig + eps)
            s_p, n_p, pr_p = module._context(atoms)
            e_p = float(module.total_energy(s_p, n_p, pr_p).detach().item())
            p.fill_(orig - eps)
            s_m, n_m, pr_m = module._context(atoms)
            e_m = float(module.total_energy(s_m, n_m, pr_m).detach().item())
            p.fill_(orig)
        g_fd = (e_p - e_m) / (2.0 * eps)
        assert g_ad == pytest.approx(g_fd, rel=1e-5, abs=1e-6), name

    # as_potential() & export() round-trip.
    plain = module.as_potential()
    assert type(plain) is DFTD3
    assert plain.energy(atoms) == pytest.approx(e_ref, rel=1e-11, abs=1e-11)

    jpath = tmp_path / f"d3_{damping}.json"
    export(module, jpath)
    payload = json.loads(jpath.read_text())
    assert payload["model"] == "dftd3"
    assert payload["damping"] == damping


@pytest.mark.slow
def test_dftd3_jax_matches_numpy_and_jit() -> None:
    jax = pytest.importorskip("jax")
    pytest.importorskip("autoray")
    atoms = _water_dimer()
    ref = DFTD3(damping="bj", functional="pbe", cutoff=8.0, backend="numpy")
    e_ref, f_ref = ref.energy_and_forces(atoms, method="analytic")

    pot_jax = DFTD3(
        damping="bj", functional="pbe", cutoff=8.0, backend="jax", jit=True
    )
    e_j, f_j = pot_jax.energy_and_forces(atoms, method="autodiff")
    tol = 1e-10 if bool(jax.config.read("jax_enable_x64")) else 1e-5
    assert e_j == pytest.approx(e_ref, rel=tol, abs=tol)
    np.testing.assert_allclose(f_j, f_ref, rtol=tol * 10, atol=tol * 10)


def test_dftd3_zerom_negative_rs8_float32_autodiff() -> None:
    """zerom damping with negative rs8 stays finite in float32 autodiff."""
    pytest.importorskip("autograd")
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    pot = DFTD3(
        damping="zerom",
        s6=1.0,
        s8=0.5,
        rs6=1.2,
        rs8=-0.5,
        alp=14.0,
        cutoff=8.0,
        backend="numpy",
        dtype=np.float32,
    )
    res_a = pot.evaluate(
        atoms, properties=("energy", "forces"), method="analytic"
    )
    res_ad = pot.evaluate(
        atoms, properties=("energy", "forces"), method="autodiff"
    )
    assert np.isfinite(res_a["energy"])
    assert np.all(np.isfinite(res_a["forces"]))
    assert np.all(np.isfinite(res_ad["forces"]))
    np.testing.assert_allclose(res_a["forces"], res_ad["forces"], atol=1e-4)
