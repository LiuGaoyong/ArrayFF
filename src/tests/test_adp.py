"""Tests for Angular Dependent Potential (ADP)."""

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
from arrayff.io.adp import read_adp, write_adp
from arrayff.io.export import export
from arrayff.models.adp import ADP


def _rattled_alcu() -> Atoms:
    atoms = bulk("Al", "fcc", a=3.85, cubic=True)
    atoms.set_chemical_symbols(["Al", "Cu", "Al", "Cu"])
    rng = np.random.default_rng(21)
    atoms.positions += rng.normal(scale=0.08, size=atoms.positions.shape)
    return atoms


def test_adp_read_write_roundtrip(tmp_path: pathlib.Path) -> None:
    table = read_adp(resolve_potential("Ni.adp", "adp"))
    out = tmp_path / "copy.adp"
    write_adp(table, out)
    reloaded = read_adp(out)
    assert np.allclose(reloaded.embedded, table.embedded)
    assert np.allclose(reloaded.u, table.u)
    assert np.allclose(reloaded.w, table.w)


def test_adp_analytic_vs_autodiff() -> None:
    pytest.importorskip("autograd")
    atoms = _rattled_alcu()
    pot = ADP("AlCu.adp", backend="numpy")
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
def test_adp_backends(backend: str) -> None:
    if backend != "numpy":
        pytest.importorskip(backend)
        pytest.importorskip("autoray")
    atoms = _rattled_alcu()
    ref = ADP("AlCu.adp", backend="numpy")
    pot = build_potential("adp", potential="AlCu.adp", backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


def test_adp_matches_lammps_snapshot() -> None:
    frames = unpack_frames(load_snapshot(__file__), "adp_alcu")
    pot = ADP("AlCu.adp", backend="numpy")
    assert_frames_match(pot, frames, energy_atol=1e-6, force_atol=1e-6)


def test_adp_matches_lammps() -> None:
    cmd = require_lammps(pair_styles=("adp",))
    atoms = _rattled_alcu()
    pot_path = resolve_potential("AlCu.adp", "adp")
    pot = ADP(pot_path, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    pe, fl, _ = run_lammps_single_point(
        cmd,
        atoms,
        f"pair_style adp\npair_coeff * * {pot_path} Al Cu",
        specorder=["Al", "Cu"],
    )
    assert np.isclose(float(e), pe, atol=1e-6, rtol=1e-6)
    assert np.allclose(f, fl, atol=1e-6)


def test_adp_torch_and_export(tmp_path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.models.adp._torch import ADPTorch

    atoms = _rattled_alcu()
    mod = ADPTorch("AlCu.adp")
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.u_param.grad is not None
    assert mod.w_param.grad is not None
    assert torch.any(mod.u_param.grad != 0.0)
    assert torch.any(mod.w_param.grad != 0.0)

    out_path = tmp_path / "trained.adp"
    export(mod, out_path)
    reloaded = ADP(out_path, backend="numpy")
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )


def test_adp_torch_large_grid_matches_numpy() -> None:
    """ADPTorch matches ADP to machine precision on T > 256 grids."""
    pytest.importorskip("torch")
    from arrayff.models.adp._torch import ADPTorch

    atoms = _rattled_alcu()
    ref = ADP("AlCu.adp", backend="numpy")
    mod = ADPTorch("AlCu.adp")
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e_mod, f_mod = mod.energy_and_forces(atoms)
    assert float(e_mod) == pytest.approx(float(e_ref), abs=1e-11)
    np.testing.assert_allclose(f_mod, f_ref, atol=1e-11)
