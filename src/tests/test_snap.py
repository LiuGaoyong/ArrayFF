"""Tests for SNAP and Quadratic SNAP potentials."""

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
from arrayff.models.snap import SNAP
from arrayff.models.snap.fit import ridge_fit, template


def _rattled(symbol: str, crystal: str, a: float, seed: int = 42) -> Atoms:
    atoms = bulk(symbol, crystal, a=a, cubic=True)
    atoms.positions += np.random.default_rng(seed).normal(
        scale=0.05, size=atoms.positions.shape
    )
    return atoms


@pytest.mark.parametrize(
    ("name", "atoms_args"),
    [
        ("Cu_Zuo_JPCA2020", ("Cu", "fcc", 3.61)),
        ("Si_Zuo_JPCA2020.quadratic", ("Si", "diamond", 5.43)),
        ("InP_JCPA2020", ("InP", "zincblende", 5.87)),
    ],
)
def test_snap_analytic_vs_autodiff(
    name: str, atoms_args: tuple[str, str, float]
) -> None:
    pytest.importorskip("autograd")
    atoms = _rattled(*atoms_args)
    pot = SNAP(name, backend="numpy")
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
def test_snap_backends(backend: str) -> None:
    if backend != "numpy":
        pytest.importorskip(backend)
        pytest.importorskip("autoray")
    atoms = _rattled("Cu", "fcc", 3.61)
    ref = SNAP("Cu_Zuo_JPCA2020", backend="numpy")
    pot = build_potential("snap", coeff="Cu_Zuo_JPCA2020", backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.parametrize(
    ("case", "stem"),
    [
        ("snap_cu", "Cu_Zuo_JPCA2020"),
        ("snap_si_quad", "Si_Zuo_JPCA2020.quadratic"),
        ("snap_inp_chem", "InP_JCPA2020"),
    ],
)
def test_snap_matches_lammps_snapshot(case: str, stem: str) -> None:
    frames = unpack_frames(load_snapshot(__file__), case)
    pot = SNAP(stem, backend="numpy")
    assert_frames_match(pot, frames, energy_atol=1e-9, force_atol=1e-8)


@pytest.mark.parametrize(
    ("stem", "specs", "atoms_args"),
    [
        ("Cu_Zuo_JPCA2020", ["Cu"], ("Cu", "fcc", 3.61)),
        ("Si_Zuo_JPCA2020.quadratic", ["Si"], ("Si", "diamond", 5.43)),
        ("InP_JCPA2020", ["In", "P"], ("InP", "zincblende", 5.87)),
    ],
)
def test_snap_matches_lammps(
    stem: str, specs: list[str], atoms_args: tuple[str, str, float]
) -> None:
    cmd = require_lammps(pair_styles=("snap",))
    atoms = _rattled(*atoms_args)
    coeff = resolve_potential(f"{stem}.snapcoeff", "snap")
    param = resolve_potential(f"{stem}.snapparam", "snap")
    pot = SNAP(coeff, param, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    pe, fl, _ = run_lammps_single_point(
        cmd,
        atoms,
        f"pair_style snap\npair_coeff * * {coeff} {param} {' '.join(specs)}",
        specorder=specs,
    )
    assert np.isclose(float(e), pe, atol=1e-9, rtol=1e-9)
    assert np.allclose(f, fl, atol=1e-8)


def test_snap_ridge_fit() -> None:
    teacher = SNAP("Cu_Zuo_JPCA2020", backend="numpy")
    structures = [
        _rattled("Cu", "fcc", 3.55 + 0.03 * k, seed=k) for k in range(6)
    ]
    energies = [float(teacher.energy(a)) for a in structures]
    start = SNAP(
        template(["Cu"], rcutfac=4.1, twojmax=4, bzeroflag=0), backend="numpy"
    )
    fitted = ridge_fit(start, structures, energies, alpha=1e-10)
    preds = [float(fitted.energy(a)) for a in structures]
    assert np.allclose(preds, energies, atol=1e-4)


def test_snap_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.models.snap._torch import SNAPTorch

    atoms = _rattled("Si", "diamond", 5.43)
    mod = SNAPTorch("Si_Zuo_JPCA2020.quadratic")
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.beta_param.grad is not None
    assert mod.alpha_param is not None and mod.alpha_param.grad is not None

    grad = float(mod.beta_param.grad[0, 3].detach().item())
    eps = 1e-6
    with torch.no_grad():
        orig = float(mod.beta_param[0, 3].item())
        mod.beta_param[0, 3] = orig + eps
        ep = float(mod.energy_tensor(atoms).detach().item())
        mod.beta_param[0, 3] = orig - eps
        em = float(mod.energy_tensor(atoms).detach().item())
        mod.beta_param[0, 3] = orig
    assert np.isclose(grad, (ep - em) / (2.0 * eps), atol=1e-5, rtol=1e-4)

    out_coeff = tmp_path / "trained.snapcoeff"
    written = export(mod, out_coeff)
    assert len(written) == 2
    reloaded = SNAP(written[0], written[1], backend="numpy")
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )
