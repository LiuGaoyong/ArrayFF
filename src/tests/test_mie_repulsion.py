"""Tests for Mie, PowerRepulsion, GeneralizedLJ(float), and adsorbate strain."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.models import Mie, PowerRepulsion, build_potential
from arrayff.models.pairwise import (
    KIM_LJ_PARAMETERS,
    GeneralizedLJ,
    PowerRepulsionForm,
    adsorbate_strain_energy,
)


def _fd_forces(pot, atoms: Atoms, step: float = 1e-5) -> np.ndarray:
    fd = np.zeros((len(atoms), 3), dtype=float)
    for i in range(len(atoms)):
        for ax in range(3):
            p = atoms.copy()
            p.positions[i, ax] += step
            ep = pot.energy(p)
            p.positions[i, ax] -= 2.0 * step
            em = pot.energy(p)
            fd[i, ax] = -(ep - em) / (2.0 * step)
    return fd


def _fd_stress(pot, atoms: Atoms, eps: float = 1e-5) -> np.ndarray:
    vol = atoms.get_volume()
    fd = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            s = np.zeros((3, 3))
            s[i, j] += 0.5 * eps
            s[j, i] += 0.5 * eps
            plus = atoms.copy()
            plus.set_cell(atoms.cell.array @ (np.eye(3) + s), scale_atoms=True)
            minus = atoms.copy()
            minus.set_cell(atoms.cell.array @ (np.eye(3) - s), scale_atoms=True)
            de = pot.energy(plus) - pot.energy(minus)
            fd[i, j] = de / (2.0 * eps * vol)
    return fd


def test_kim_lj_parameters_exported_from_pairwise():
    assert 29 in KIM_LJ_PARAMETERS
    assert len(KIM_LJ_PARAMETERS[29]) == 3


def test_mie_fractional_exponents_forces_stress_and_registry():
    form = GeneralizedLJ(m=14.5, n=6.5)
    assert form.m == 14.5
    assert form.n == 6.5

    atoms = bulk("Ar", "fcc", a=5.3, cubic=True)
    atoms.rattle(0.08, seed=1)

    pot = Mie(
        r0=3.8, depth=0.012, cutoff=6.5, m=14.5, n=6.5, shift=True, smooth=True
    )
    res = pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    np.testing.assert_allclose(res["forces"], _fd_forces(pot, atoms), atol=1e-6)
    np.testing.assert_allclose(res["stress"], _fd_stress(pot, atoms), atol=1e-5)

    pot_reg = build_potential(
        "mie",
        r0=3.8,
        depth=0.012,
        cutoff=6.5,
        m=14.5,
        n=6.5,
        shift=True,
        smooth=True,
    )
    assert pot_reg.energy(atoms) == pytest.approx(res["energy"], rel=1e-12)

    # KIM default table + sigma/epsilon parameterization
    pot_kim = Mie(m=10.0, n=5.0)
    assert np.isfinite(pot_kim.energy(atoms))
    pot_sig = Mie(sigma=3.4, epsilon=0.01, cutoff=6.0, m=12.0, n=6.0)
    assert np.isfinite(pot_sig.energy(atoms))


def test_power_repulsion_forces_stress_and_adsorbate_strain():
    form = PowerRepulsionForm(n=4.0)
    assert form.n == 4
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.06, seed=2)

    pot = PowerRepulsion(
        r0=2.5, strength=0.2, cutoff=5.0, n=3.5, shift=True, smooth=True
    )
    res = pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert res["energy"] > 0.0
    np.testing.assert_allclose(res["forces"], _fd_forces(pot, atoms), atol=1e-6)
    np.testing.assert_allclose(res["stress"], _fd_stress(pot, atoms), atol=1e-5)

    pot_alias = build_potential(
        "repulsion",
        r0=2.5,
        strength=0.2,
        cutoff=5.0,
        n=3.5,
        shift=True,
        smooth=True,
    )
    assert pot_alias.energy(atoms) == pytest.approx(res["energy"], rel=1e-12)

    # Adsorbate lateral strain energy: two CO molecules close vs far
    slab_close = Atoms(
        "Pt2C2O2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 3.15],
            [1.9, 0.0, 2.0],
            [1.9, 0.0, 3.15],
        ],
        cell=[12.0, 12.0, 15.0],
        pbc=[True, True, False],
    )
    slab_far = slab_close.copy()
    slab_far.positions[4:6, 0] += 4.0
    is_ads = [False, False, True, True, True, True]
    groups = [[2, 3], [4, 5]]
    e_close = adsorbate_strain_energy(
        slab_close, is_ads, adsorbate_groups=groups
    )
    e_far = adsorbate_strain_energy(slab_far, is_ads, adsorbate_groups=groups)
    assert e_close > e_far >= 0.0


def test_mie_and_repulsion_torch_gradients():
    torch = pytest.importorskip("torch")
    from arrayff.interfaces.torch import TorchModel

    atoms = bulk("Ar", "fcc", a=5.2, cubic=True)
    atoms.rattle(0.05, seed=3)
    for spec, init in (
        ("mie", {"initial": {18: {"r0": 3.7, "depth": 0.01}}, "m": 10, "n": 5}),
        (
            "power_repulsion",
            {"initial": {18: {"r0": 3.0, "strength": 0.1}}, "n": 4.0},
        ),
    ):
        model = TorchModel(spec, species=[18], **{spec: init})
        out = model([atoms], forces=True)
        loss = out["energy"].sum() + (out["forces"] ** 2).mean()
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
        exported = model.to_potential()
        assert np.isfinite(exported.energy(atoms))


def test_adsorbate_strain_energy_mic_unwrap() -> None:
    from arrayff.models import LennardJones

    # CO straddling a 10 A periodic x boundary vs unwrapped CO.
    lj = LennardJones(sigma=1.1, epsilon=0.1, cutoff=4.0, shift=True)
    co_wrap = Atoms(
        "CO",
        positions=[[9.9, 5.0, 5.0], [1.05, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    co_iso = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.15, 0.0, 0.0]],
        pbc=False,
    )
    e_wrap = adsorbate_strain_energy(co_wrap, [0, 1], lj)
    e_iso = adsorbate_strain_energy(co_iso, [0, 1], lj)
    assert e_wrap == pytest.approx(e_iso, abs=1e-10)
