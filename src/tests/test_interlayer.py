"""Tests for 2D interlayer potentials (Kolmogorov-Crespi and ILP)."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms

from arrayff import build_potential
from arrayff.data import resolve_potential
from arrayff.io.export import export
from arrayff.models.interlayer import ILP, KolmogorovCrespi
from arrayff.models.interlayer._torch import ILPTorch, KCTorch

HAS_LMP = shutil.which("lmp_serial") is not None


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
    for i, (p, m) in enumerate(zip(atoms.get_positions(), mols), start=1):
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
    atoms, _ = _bilayer_graphene()
    ref = build_potential(kind, cutoff=14.0, backend="numpy")
    pot = build_potential(kind, cutoff=14.0, backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
@pytest.mark.parametrize(
    ("kind", "style", "name", "pfile"),
    [
        (
            "kc",
            "kolmogorov/crespi/full 14.0 1",
            "kolmogorov/crespi/full",
            "CC.KC-full",
        ),
        ("ilp", "ilp/graphene/hbn 14.0 1", "ilp/graphene/hbn", "BNCH.ILP"),
    ],
)
def test_interlayer_matches_lammps(
    kind: str, style: str, name: str, pfile: str
) -> None:
    import tempfile

    atoms, mols = _bilayer_graphene()
    pot_path = resolve_potential(pfile, "interlayer")
    pot = (
        KolmogorovCrespi(pot_path, cutoff=14.0, backend="numpy")
        if kind == "kc"
        else ILP(pot_path, cutoff=14.0, backend="numpy")
    )
    e, f = pot.energy_and_forces(atoms)
    with tempfile.TemporaryDirectory() as tmp:
        _write_lmp_full(pathlib.Path(tmp) / "data.lmp", atoms, mols)
        pathlib.Path(tmp, "in.lmp").write_text(
            f"""
units metal
atom_style full
boundary p p p
read_data data.lmp
pair_style hybrid/overlay {style}
pair_coeff * * {name} {pot_path} C
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 dump.txt id fx fy fz
dump_modify d format float %.15g sort id
run 0
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["lmp_serial", "-in", "in.lmp"],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = res.stdout.splitlines()
        pe = [
            float(lines[i + 1].split()[1])
            for i, line in enumerate(lines)
            if "Step" in line and "PotEng" in line
        ][0]
        dl = pathlib.Path(tmp, "dump.txt").read_text().splitlines()
        st = dl.index("ITEM: ATOMS id fx fy fz") + 1
        fl = np.array(
            [
                [float(x) for x in dl[st + i].split()[1:4]]
                for i in range(len(atoms))
            ]
        )
    assert np.isclose(float(e), pe, atol=1e-9, rtol=1e-9)
    assert np.allclose(f, fl, atol=1e-8)


def test_interlayer_torch_gradients_export_and_composite(
    tmp_path: pathlib.Path,
) -> None:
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
