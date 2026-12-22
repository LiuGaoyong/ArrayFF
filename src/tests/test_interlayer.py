"""Tests for 2D interlayer potentials (Kolmogorov-Crespi and ILP)."""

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

from arrayff import build_potential
from arrayff.data import resolve_potential
from arrayff.io.export import export
from arrayff.models.interlayer import ILP, KolmogorovCrespi


def _bilayer_graphene() -> tuple[Atoms, np.ndarray]:
    a = 2.46
    c_sep = 3.35
    cell = np.array(
        [
            [a, 0.0, 0.0],
            [a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, 20.0],
        ]
    )
    basis1 = np.array(
        [[0.0, 0.0, 5.0], [a / 2.0, a / (2.0 * np.sqrt(3.0)), 5.0]]
    )
    basis2 = np.array(
        [
            [a / 2.0, a / (2.0 * np.sqrt(3.0)), 5.0 + c_sep],
            [a, a / np.sqrt(3.0), 5.0 + c_sep],
        ]
    )
    pos, mols = [], []
    for ix in range(2):
        for iy in range(2):
            shift = ix * cell[0] + iy * cell[1]
            for p in basis1:
                pos.append(p + shift)
                mols.append(1)
            for p in basis2:
                pos.append(p + shift)
                mols.append(2)
    atoms = Atoms(
        "C" * len(pos),
        positions=pos,
        cell=[2.0 * cell[0], 2.0 * cell[1], cell[2]],
        pbc=True,
    )
    atoms.positions += np.random.default_rng(77).normal(
        scale=0.04, size=atoms.positions.shape
    )
    return atoms, np.array(mols, dtype=np.int64)


def _write_lmp_full(path: pathlib.Path, atoms: Atoms, mols: np.ndarray) -> None:
    cell = atoms.get_cell().array
    lx, ly, lz = cell[0, 0], cell[1, 1], cell[2, 2]
    xy = cell[1, 0]
    lines = [
        "Bilayer graphene",
        f"{len(atoms)} atoms",
        "1 atom types",
        f"0.0 {lx:.15f} xlo xhi",
        f"0.0 {ly:.15f} ylo yhi",
        f"0.0 {lz:.15f} zlo zhi",
        f"{xy:.15f} 0.0 0.0 xy xz yz",
        "",
        "Masses",
        "",
        "1 12.011",
        "",
        "Atoms",
        "",
    ]
    for i, (p, m) in enumerate(
        zip(atoms.get_positions(), mols, strict=True), start=1
    ):
        lines.append(f"{i} {m} 1 0.0 {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [
        ("kc", {"potential": "CC.KC-full", "cutoff": 14.0, "mode": "full"}),
        ("kc", {"potential": "CC.KC", "cutoff": 14.0, "mode": "z"}),
        ("ilp", {"potential": "BNCH.ILP", "cutoff": 14.0}),
    ],
)
def test_interlayer_analytic_vs_autodiff(kind: str, kwargs: dict) -> None:
    pytest.importorskip("autograd")
    atoms, _ = _bilayer_graphene()
    pot = build_potential(kind, **kwargs, backend="numpy")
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
    assert np.allclose(res_a["forces"], res_ad["forces"], atol=1e-12)
    assert np.allclose(res_a["stress"], res_ad["stress"], atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("kind", ["kc", "ilp"])
def test_interlayer_backends(kind: str, backend: str) -> None:
    if backend != "numpy":
        pytest.importorskip(backend)
        pytest.importorskip("autoray")
    atoms, _ = _bilayer_graphene()
    ref = build_potential(kind, cutoff=14.0, backend="numpy")
    pot = build_potential(kind, cutoff=14.0, backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.parametrize(
    ("case", "kind", "pfile", "extra"),
    [
        ("kc_full", "kc", "CC.KC-full", {"mode": "full"}),
        ("kc_z", "kc", "CC.KC", {"mode": "z"}),
        ("ilp_c", "ilp", "BNCH.ILP", {}),
    ],
)
def test_interlayer_matches_lammps_snapshot(
    case: str, kind: str, pfile: str, extra: dict
) -> None:
    frames = unpack_frames(load_snapshot(__file__), case)
    pot = (
        KolmogorovCrespi(pfile, cutoff=14.0, backend="numpy", **extra)
        if kind == "kc"
        else ILP(pfile, cutoff=14.0, backend="numpy")
    )
    assert_frames_match(pot, frames, energy_atol=1e-10, force_atol=1e-10)


def _write_lmp_kcz(path: pathlib.Path, atoms: Atoms, mols: np.ndarray) -> None:
    c = atoms.cell.array
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("bilayer-z\n\n")
        fh.write(f"{len(atoms)} atoms\n2 atom types\n\n")
        fh.write(f"0.0 {c[0, 0]:.15g} xlo xhi\n")
        fh.write(f"0.0 {c[1, 1]:.15g} ylo yhi\n")
        fh.write(f"0.0 {c[2, 2]:.15g} zlo zhi\n")
        fh.write(f"{c[1, 0]:.15g} {c[2, 0]:.15g} {c[2, 1]:.15g} xy xz yz\n\n")
        fh.write("Masses\n\n1 12.011\n2 12.011\n\nAtoms\n\n")
        for idx, (m, p) in enumerate(zip(mols, atoms.positions, strict=True)):
            fh.write(
                f"{idx + 1} {int(m)} {p[0]:.15g} {p[1]:.15g} {p[2]:.15g}\n"
            )


@pytest.mark.parametrize(
    ("kind", "style", "name", "pfile"),
    [
        (
            "kc_full",
            "kolmogorov/crespi/full 14.0 1",
            "kolmogorov/crespi/full",
            "CC.KC-full",
        ),
        (
            "kc_z",
            "kolmogorov/crespi/z 14.0",
            "kolmogorov/crespi/z",
            "CC.KC",
        ),
        ("ilp", "ilp/graphene/hbn 14.0 1", "ilp/graphene/hbn", "BNCH.ILP"),
    ],
)
def test_interlayer_matches_lammps(
    kind: str, style: str, name: str, pfile: str
) -> None:
    cmd = require_lammps(pair_styles=(name,))
    atoms, mols = _bilayer_graphene()
    pot_path = resolve_potential(pfile, "interlayer")
    if kind == "kc_full":
        pot = KolmogorovCrespi(
            pot_path, mode="full", cutoff=14.0, backend="numpy"
        )
    elif kind == "kc_z":
        pot = KolmogorovCrespi(
            pot_path, mode="z", cutoff=14.0, backend="numpy"
        )
    else:
        pot = ILP(pot_path, cutoff=14.0, backend="numpy")
    e, f = pot.energy_and_forces(atoms)

    if kind == "kc_z":
        script = (
            f"pair_style hybrid/overlay {style}\n"
            "pair_coeff * * none\n"
            f"pair_coeff 1 2 {name} {pot_path} C C"
        )
        pe, fl, _ = run_lammps_single_point(
            cmd,
            atoms,
            script,
            specorder=["C"],
            atom_style="atomic",
            data_writer=lambda path, a: _write_lmp_kcz(path, a, mols),
        )
    else:
        script = (
            f"pair_style hybrid/overlay {style}\n"
            f"pair_coeff * * {name} {pot_path} C"
        )
        pe, fl, _ = run_lammps_single_point(
            cmd,
            atoms,
            script,
            specorder=["C"],
            atom_style="full",
            data_writer=lambda path, a: _write_lmp_full(path, a, mols),
        )
    assert np.isclose(float(e), pe, atol=1e-9, rtol=1e-9)
    assert np.allclose(f, fl, atol=1e-8)


def test_interlayer_torch_gradients_export_and_composite(
    tmp_path: pathlib.Path,
) -> None:
    torch = pytest.importorskip("torch")
    from arrayff.models.interlayer._torch import ILPTorch, KCTorch

    atoms, _ = _bilayer_graphene()
    kc_mod = KCTorch("CC.KC-full", cutoff=14.0)
    e = kc_mod.energy_tensor(atoms)
    e.backward()
    assert kc_mod.A_param.grad is not None
    grad = float(kc_mod.A_param.grad[0, 0].detach().item())
    eps = 1e-6
    with torch.no_grad():
        orig = float(kc_mod.A_param[0, 0].item())
        kc_mod.A_param[0, 0] = orig + eps
        ep = float(kc_mod.energy_tensor(atoms).detach().item())
        kc_mod.A_param[0, 0] = orig - eps
        em = float(kc_mod.energy_tensor(atoms).detach().item())
        kc_mod.A_param[0, 0] = orig
    assert np.isclose(grad, (ep - em) / (2.0 * eps), atol=1e-5, rtol=1e-4)

    kc_out = tmp_path / "trained.KC-full"
    export(kc_mod, kc_out)
    kc_re = KolmogorovCrespi(kc_out, cutoff=14.0, backend="numpy")
    assert np.isclose(
        float(kc_re.energy(atoms)),
        float(kc_mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )

    ilp_mod = ILPTorch("BNCH.ILP", cutoff=14.0)
    e2 = ilp_mod.energy_tensor(atoms)
    e2.backward()
    assert ilp_mod.C6_param.grad is not None
    ilp_out = tmp_path / "trained.ILP"
    export(ilp_mod, ilp_out)
    ilp_re = ILP(ilp_out, cutoff=14.0, backend="numpy")
    assert np.isclose(
        float(ilp_re.energy(atoms)),
        float(ilp_mod.energy_tensor(atoms).detach().item()),
        atol=1e-9,
    )

    # Composite intralayer Tersoff + interlayer ILP
    comp = build_potential(
        "tersoff+ilp",
        tersoff={"potential": "SiC.tersoff"},
        ilp={"potential": "BNCH.ILP", "cutoff": 14.0},
        backend="numpy",
    )
    e_c, f_c = comp.energy_and_forces(atoms)
    assert np.isfinite(float(e_c))
    assert f_c.shape == (len(atoms), 3)


def test_interlayer_zero_pairs_stress_shape_and_layer_cache_invalidation():
    """ILP and KC return (3, 3) stress when 0 interlayer pairs are active, and
    invalidate cached topology when mol-id/layer or species change.
    """
    # Monolayer (all atoms in one layer -> 0 interlayer pairs).
    mono, _ = _bilayer_graphene()
    mono.set_array("mol-id", np.zeros(len(mono), dtype=np.int64))
    for pot in (
        ILP("BNCH.ILP", cutoff=14.0, backend="numpy"),
        KolmogorovCrespi("CC.KC-full", cutoff=14.0, backend="numpy"),
    ):
        res = pot.evaluate(mono, properties=("energy", "forces", "stress"))
        assert res["energy"] == 0.0
        assert res["forces"].shape == (len(mono), 3)
        assert res["stress"].shape == (3, 3)

    # Mutating mol-id in place must invalidate cached interlayer topology.
    bilayer, mols = _bilayer_graphene()
    bilayer.set_array("mol-id", np.zeros(len(bilayer), dtype=np.int64))
    ilp = ILP("BNCH.ILP", cutoff=14.0, backend="numpy")
    assert ilp.energy(bilayer) == 0.0
    bilayer.set_array("mol-id", mols.astype(np.int64))
    e_bi = ilp.energy(bilayer)
    assert abs(e_bi) > 1e-3
