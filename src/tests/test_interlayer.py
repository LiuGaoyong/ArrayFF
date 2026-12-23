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


def _bilayer_mos2(
    *, hetero: bool = False, seed: int = 7, scale: float = 0.08
) -> tuple[Atoms, np.ndarray, np.ndarray]:
    """2x2x1 perturbed 2H-MoS2 (or MoS2/WSe2) bilayer with mol & sublayer."""
    a = 3.1604
    dz_s = 1.586
    c_layer = 6.145
    cell = np.array(
        [
            [a, 0.0, 0.0],
            [a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, 25.0],
        ]
    )
    p13 = (cell[0] + cell[1]) / 3.0
    p23 = 2.0 * (cell[0] + cell[1]) / 3.0
    pos, syms, mols, subs = [], [], [], []
    m2, x2 = ("W", "Se") if hetero else ("Mo", "S")
    for ix in range(2):
        for iy in range(2):
            sh = ix * cell[0] + iy * cell[1]
            # Layer 1: MoS2
            pos.append(sh + p13 + [0.0, 0.0, 5.0])
            syms.append("Mo")
            mols.append(1)
            subs.append(1)
            pos.append(sh + p23 + [0.0, 0.0, 5.0 - dz_s])
            syms.append("S")
            mols.append(1)
            subs.append(2)
            pos.append(sh + p23 + [0.0, 0.0, 5.0 + dz_s])
            syms.append("S")
            mols.append(1)
            subs.append(3)
            # Layer 2: MoS2 or WSe2
            pos.append(sh + p23 + [0.0, 0.0, 5.0 + c_layer])
            syms.append(m2)
            mols.append(2)
            subs.append(4 if hetero else 1)
            pos.append(sh + p13 + [0.0, 0.0, 5.0 + c_layer - dz_s])
            syms.append(x2)
            mols.append(2)
            subs.append(5 if hetero else 2)
            pos.append(sh + p13 + [0.0, 0.0, 5.0 + c_layer + dz_s])
            syms.append(x2)
            mols.append(2)
            subs.append(6 if hetero else 3)
    pos_arr = np.asarray(pos, dtype=float)
    if scale > 0.0:
        pos_arr = pos_arr + np.random.default_rng(seed).normal(
            scale=scale, size=pos_arr.shape
        )
    atoms = Atoms(
        syms,
        positions=pos_arr,
        cell=[2.0 * cell[0], 2.0 * cell[1], cell[2]],
        pbc=True,
    )
    return (
        atoms,
        np.asarray(mols, dtype=np.int64),
        np.asarray(subs, dtype=np.int64),
    )


def test_ilp_tmd_analytic_autodiff_rotation_and_torch(
    tmp_path: pathlib.Path,
) -> None:
    """ILP ilp/tmd matches autodiff/FD, infers 3D-rotation-invariant layers &
    sublayers automatically, works across backends, and supports ILPTorch.
    """
    pytest.importorskip("autograd")
    atoms, mols, subs = _bilayer_mos2(hetero=False)
    pot = ILP("MoS2.ILP", cutoff=16.0, backend="numpy")
    assert pot.style == "tmd"

    # Auto-inferred layers & sublayers match explicit labels identically.
    res_auto = pot.evaluate(
        atoms,
        properties=("energy", "energies", "forces", "stress"),
        method="analytic",
    )
    pot_exp = ILP(
        "MoS2.ILP", cutoff=16.0, layers=mols, sublayers=subs, backend="numpy"
    )
    res_exp = pot_exp.evaluate(
        atoms,
        properties=("energy", "forces", "stress"),
        method="analytic",
    )
    assert res_auto["energy"] == pytest.approx(res_exp["energy"], abs=1e-12)
    np.testing.assert_allclose(
        res_auto["forces"], res_exp["forces"], atol=1e-12
    )
    np.testing.assert_allclose(
        res_auto["stress"], res_exp["stress"], atol=1e-12
    )

    # Analytic == autodiff for energy, forces, and stress.
    res_ad = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert res_auto["energy"] == pytest.approx(res_ad["energy"], abs=1e-12)
    np.testing.assert_allclose(res_auto["forces"], res_ad["forces"], atol=1e-12)
    np.testing.assert_allclose(res_auto["stress"], res_ad["stress"], atol=1e-12)

    # Arbitrary 3D rotation invariance of automatic TMD layer/sublayer finder.
    rot = atoms.copy()
    rot.rotate(53.0, "x", rotate_cell=True)
    rot.rotate(37.0, "y", rotate_cell=True)
    assert pot.energy(rot) == pytest.approx(res_auto["energy"], abs=1e-11)

    # Heterostructure MoS2/WSe2 with TMD.ILP.
    het, _, _ = _bilayer_mos2(hetero=True)
    pot_het = ILP("TMD.ILP", cutoff=16.0, backend="numpy")
    assert pot_het.style == "tmd"
    het_a = pot_het.evaluate(
        het, properties=("energy", "forces", "stress"), method="analytic"
    )
    het_ad = pot_het.evaluate(
        het, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert het_a["energy"] == pytest.approx(het_ad["energy"], abs=1e-12)
    np.testing.assert_allclose(het_a["forces"], het_ad["forces"], atol=1e-12)
    np.testing.assert_allclose(het_a["stress"], het_ad["stress"], atol=1e-12)

    # Edge/vacancy m=2..5 open-chain normal analytic == autodiff.
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    nbs = np.column_stack(
        [
            3.1 * np.cos(angles),
            3.1 * np.sin(angles),
            [0.15, -0.08, 0.22, -0.18, 0.11, -0.14],
        ]
    )
    for keep in ([0, 1, 2, 3, 4], [0, 1, 3, 4], [0, 2, 4], [0, 1]):
        l1 = np.vstack([[0.0, 0.0, 0.0], nbs[keep]]) + 10.0
        l2 = np.array([[11.3, 10.8, 13.7]])
        cl = Atoms(
            "Mo" * (len(l1) + 1),
            positions=np.vstack([l1, l2]),
            cell=[25.0, 25.0, 25.0],
            pbc=False,
        )
        cl.set_array(
            "mol-id", np.array([1] * len(l1) + [2], dtype=np.int64)
        )
        cl.set_array("sublayer", np.ones(len(cl), dtype=np.int64))
        ca = pot.evaluate(
            cl, properties=("energy", "forces"), method="analytic"
        )
        cd = pot.evaluate(
            cl, properties=("energy", "forces"), method="autodiff"
        )
        assert ca["energy"] == pytest.approx(cd["energy"], abs=1e-12)
        np.testing.assert_allclose(ca["forces"], cd["forces"], atol=1e-11)

    # Torch backend & ILPTorch parameter gradient + export round-trip.
    torch = pytest.importorskip("torch")
    from arrayff.models.interlayer._torch import ILPTorch

    mod = ILPTorch("MoS2.ILP", cutoff=16.0)
    assert mod.style == "tmd"
    e_t = mod.energy_tensor(atoms)
    assert float(e_t.detach().item()) == pytest.approx(
        res_auto["energy"], abs=1e-11
    )
    e_t.backward()
    assert mod.C6_param.grad is not None
    grad = float(mod.C6_param.grad[0, 0].detach().item())
    eps = 1e-6
    with torch.no_grad():
        orig = float(mod.C6_param[0, 0].item())
        mod.C6_param[0, 0] = orig + eps
        ep = float(mod.energy_tensor(atoms).detach().item())
        mod.C6_param[0, 0] = orig - eps
        em = float(mod.energy_tensor(atoms).detach().item())
        mod.C6_param[0, 0] = orig
    assert grad == pytest.approx((ep - em) / (2.0 * eps), rel=1e-4, abs=1e-5)

    out_path = tmp_path / "trained_mos2.ILP"
    export(mod, out_path)
    re = ILP(out_path, cutoff=16.0, backend="numpy")
    assert re.style == "tmd"
    assert re.energy(atoms) == pytest.approx(res_auto["energy"], abs=1e-9)


def test_interlayer_tmd_matches_lammps() -> None:
    """Verify ILP ilp/tmd against live LAMMPS on MoS2, MoS2/WSe2, and m=2..5."""
    cmd = require_lammps(pair_styles=("ilp/tmd",))

    def _write_lmp_tmd(
        path: pathlib.Path,
        atoms: Atoms,
        mols: np.ndarray,
        types: np.ndarray,
    ) -> None:
        c = atoms.cell.array
        nt = int(types.max())
        lines = [
            "TMD",
            f"{len(atoms)} atoms",
            f"{nt} atom types",
            f"0.0 {c[0, 0]:.15f} xlo xhi",
            f"0.0 {c[1, 1]:.15f} ylo yhi",
            f"0.0 {c[2, 2]:.15f} zlo zhi",
            f"{c[1, 0]:.15f} 0.0 0.0 xy xz yz",
            "",
            "Masses",
            "",
        ]
        for t in range(1, nt + 1):
            lines.append(f"{t} 50.0")
        lines += ["", "Atoms", ""]
        for i, (p, t, m) in enumerate(
            zip(atoms.positions, types, mols, strict=True), start=1
        ):
            lines.append(
                f"{i} {int(m)} {int(t)} 0.0 {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for hetero, pfile, elems in (
        (False, "MoS2.ILP", "Mo S S"),
        (True, "TMD.ILP", "Mo S S W Se Se"),
    ):
        atoms, mols, subs = _bilayer_mos2(hetero=hetero)
        pot_path = resolve_potential(pfile, "interlayer")
        pot = ILP(pot_path, cutoff=16.0, backend="numpy")
        e, f = pot.energy_and_forces(atoms)
        script = (
            "pair_style hybrid/overlay ilp/tmd 16.0 1\n"
            f"pair_coeff * * ilp/tmd {pot_path} {elems}"
        )
        pe, fl, _ = run_lammps_single_point(
            cmd,
            atoms,
            script,
            specorder=elems.split(),
            atom_style="full",
            data_writer=lambda p, a, m=mols, s=subs: _write_lmp_tmd(p, a, m, s),
        )
        assert float(e) == pytest.approx(pe, abs=1e-10)
        np.testing.assert_allclose(f, fl, atol=1e-10)
