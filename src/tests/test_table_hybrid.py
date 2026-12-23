"""Tests for LAMMPS table IO, TabulatedPair, ZBL pairs, SNAP, and hybrid."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff import (
    ArrayFFCalculator,
    TabulatedPair,
    build_potential,
    load_lammps_hybrid,
)
from arrayff.core.backend import is_available
from arrayff.data import resolve_potential
from arrayff.io import TableSection, read_table, write_table
from arrayff.models.pairwise.zbl import ZBL
from arrayff.models.snap import SNAP

HAS_LAMMPS = shutil.which("lmp_serial") is not None


def _run_lammps_hybrid(script: str, atoms: Atoms) -> tuple[float, np.ndarray]:
    """Run ``lmp_serial`` on ``atoms`` with the given LAMMPS pair script."""
    species = list(dict.fromkeys(atoms.get_chemical_symbols()))
    type_map = {s: i + 1 for i, s in enumerate(species)}
    cell = atoms.cell.array
    pbc = atoms.pbc
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        data_file = tmp_dir / "data.lmp"
        dump_file = tmp_dir / "forces.dump"
        # Write orthogonal or triclinic data file
        lx, ly, lz = cell[0, 0], cell[1, 1], cell[2, 2]
        xy, xz, yz = cell[1, 0], cell[2, 0], cell[2, 1]
        has_tilt = any(abs(v) > 1e-12 for v in (xy, xz, yz))
        lines = [
            "LAMMPS data",
            "",
            f"{len(atoms)} atoms",
            f"{len(species)} atom types",
            "",
            f"0.0 {lx:.16g} xlo xhi",
            f"0.0 {ly:.16g} ylo yhi",
            f"0.0 {lz:.16g} zlo zhi",
        ]
        if has_tilt:
            lines.append(f"{xy:.16g} {xz:.16g} {yz:.16g} xy xz yz")
        lines += ["", "Masses", ""]
        for i, s in enumerate(species, start=1):
            m = atoms.get_masses()[atoms.get_chemical_symbols().index(s)]
            lines.append(f"{i} {m:.10g} # {s}")
        lines += ["", "Atoms # atomic", ""]
        for i, (sym, pos) in enumerate(
            zip(atoms.get_chemical_symbols(), atoms.positions, strict=True),
            start=1,
        ):
            lines.append(
                f"{i} {type_map[sym]} "
                f"{pos[0]:.16g} {pos[1]:.16g} {pos[2]:.16g}"
            )
        data_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        bflags = " ".join("p" if flag else "f" for flag in pbc)
        inp = tmp_dir / "in.lmp"
        inp.write_text(
            f"units metal\n"
            f"atom_style atomic\n"
            f"boundary {bflags}\n"
            f"read_data {data_file}\n"
            f"{script}\n"
            f"thermo_style custom step pe\n"
            f"thermo_modify format float %.16g\n"
            f"dump 1 all custom 1 {dump_file} id fx fy fz\n"
            f"dump_modify 1 sort id format float %.16g\n"
            f"run 0\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["lmp_serial", "-in", str(inp), "-log", "none"],
            capture_output=True,
            text=True,
            check=True,
        )
        pe = None
        out_lines = res.stdout.splitlines()
        for i, line in enumerate(out_lines):
            if "PotEng" in line:
                pe = float(out_lines[i + 1].split()[1])
                break
        assert pe is not None, res.stdout
        dlines = dump_file.read_text(encoding="utf-8").splitlines()
        f_start = dlines.index("ITEM: ATOMS id fx fy fz") + 1
        forces = np.array(
            [
                [float(x) for x in row.split()[1:4]]
                for row in dlines[f_start : f_start + len(atoms)]
            ],
            dtype=float,
        )
        return pe, forces


def _make_whe_cell() -> Atoms:
    rng = np.random.default_rng(7)
    w = bulk("W", "bcc", a=3.185, cubic=True).repeat((2, 2, 2))
    # Octahedral interstitial sites (well separated from BCC W atoms)
    he_pos = np.array([[1.5925, 0.0, 0.0], [4.7775, 0.0, 0.0]])
    atoms = w + Atoms("He2", positions=he_pos)
    atoms.set_cell(w.cell)
    atoms.set_pbc(True)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    return atoms


def test_read_write_table_roundtrip(tmp_path):
    whe_path = resolve_potential("W_He_JW2013.table", "snap")
    sec = read_table(whe_path, keyword="WHe")
    assert sec.keyword == "WHe"
    assert len(sec.r) == 325
    assert sec.cutoff == pytest.approx(float(sec.r[-1]))

    all_secs = read_table(whe_path)
    assert list(all_secs) == ["WHe"]

    out_path = tmp_path / "copy.table"
    sec_fp = TableSection(
        keyword="TestPair",
        r=np.linspace(0.5, 4.0, 20),
        energy=np.exp(-np.linspace(0.5, 4.0, 20)),
        force=np.exp(-np.linspace(0.5, 4.0, 20)),
        rlo=0.5,
        rhi=4.0,
        fprime=(-np.exp(-0.5), -np.exp(-4.0)),
    )
    write_table({"WHe": sec, "TestPair": sec_fp}, out_path)
    reread = read_table(out_path)
    assert set(reread) == {"WHe", "TestPair"}
    np.testing.assert_allclose(reread["WHe"].r, sec.r, rtol=0, atol=0)
    np.testing.assert_allclose(reread["WHe"].energy, sec.energy, rtol=0, atol=0)
    np.testing.assert_allclose(reread["WHe"].force, sec.force, rtol=0, atol=0)
    assert reread["TestPair"].fprime == pytest.approx(sec_fp.fprime)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_tabulated_pair_backends_fd_and_batched(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    elif backend == "jax":
        pytest.importorskip("jax")
    atoms = _make_whe_cell()
    ref = TabulatedPair(
        {
            ("W", "He"): ("W_He_JW2013.table", "WHe"),
            ("He", "He"): ("He_He_JW2013.table", "HeHe"),
        },
        backend="numpy",
    )
    model = TabulatedPair(
        {
            ("W", "He"): ("W_He_JW2013.table", "WHe"),
            ("He", "He"): ("He_He_JW2013.table", "HeHe"),
        },
        backend=backend,
    )
    r_ref = ref.evaluate(
        atoms, properties=("energy", "energies", "forces", "stress")
    )
    r_an = model.evaluate(
        atoms,
        properties=("energy", "energies", "forces", "stress"),
        method="analytic",
    )
    assert r_an["energy"] == pytest.approx(
        r_ref["energy"], rel=1e-12, abs=1e-12
    )
    np.testing.assert_allclose(r_an["energies"], r_ref["energies"], atol=1e-12)
    np.testing.assert_allclose(r_an["forces"], r_ref["forces"], atol=1e-11)
    np.testing.assert_allclose(r_an["stress"], r_ref["stress"], atol=1e-11)
    if backend != "numpy" or is_available("autograd"):
        r_ad = model.evaluate(
            atoms,
            properties=("energy", "energies", "forces", "stress"),
            method="autodiff",
        )
        assert r_ad["energy"] == pytest.approx(
            r_ref["energy"], rel=1e-12, abs=1e-12
        )
        np.testing.assert_allclose(r_ad["forces"], r_ref["forces"], atol=1e-11)
        np.testing.assert_allclose(r_ad["stress"], r_ref["stress"], atol=1e-11)

    if backend == "numpy":
        r_fd = ref.evaluate(
            atoms,
            properties=("forces", "stress"),
            method="finite-difference",
        )
        np.testing.assert_allclose(r_an["forces"], r_fd["forces"], atol=1e-6)
        np.testing.assert_allclose(r_an["stress"], r_fd["stress"], atol=1e-6)

        # Unconfigured W-W pairs contribute identically zero.
        w_only = bulk("W", "bcc", a=3.185, cubic=True)
        rw = ref.evaluate(w_only, properties=("energy", "forces", "stress"))
        assert rw["energy"] == 0.0
        np.testing.assert_allclose(rw["forces"], 0.0, atol=0.0)
        np.testing.assert_allclose(rw["stress"], 0.0, atol=0.0)

        # Registry alias and batched evaluation
        via_reg = build_potential(
            "tabulated",
            tables={("W", "He"): ("W_He_JW2013.table", "WHe")},
            backend="numpy",
        )
        atoms2 = atoms.copy()
        atoms2.positions[0, 0] += 0.05
        batch = via_reg.evaluate_batch(
            [atoms, atoms2], properties=("energy", "forces")
        )
        n1 = len(atoms)
        for idx, s_at in enumerate([atoms, atoms2]):
            single = via_reg.evaluate(s_at, properties=("energy", "forces"))
            assert float(batch["energy"][idx]) == pytest.approx(
                single["energy"], rel=1e-12, abs=1e-12
            )
            f_slice = batch["forces"][idx * n1 : (idx + 1) * n1]
            np.testing.assert_allclose(f_slice, single["forces"], atol=1e-12)


def test_zbl_pairs_and_snap_ignore_missing():
    atoms = _make_whe_cell()
    zbl_ww = ZBL(inner=4.0, cutoff=4.8, pairs=[("W", "W")], backend="numpy")
    w_idx = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "W"]
    w_only = atoms[w_idx]
    rw = zbl_ww.evaluate(w_only, properties=("energy", "forces"))
    r_all = zbl_ww.evaluate(atoms, properties=("energy", "forces"))
    assert r_all["energy"] == pytest.approx(rw["energy"], abs=1e-12)
    he_idx = [
        i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "He"
    ]
    np.testing.assert_allclose(r_all["forces"][w_idx], rw["forces"], atol=1e-12)
    np.testing.assert_allclose(r_all["forces"][he_idx], 0.0, atol=0.0)

    # SNAP loading W_2940_2017_2_He_JW2013.snap auto-enables ignore_missing=True
    snap_whe = SNAP("W_2940_2017_2_He_JW2013.snap", backend="numpy")
    assert snap_whe.ignore_missing is True
    snap_w = SNAP("W_2940_2017_2.snap", backend="numpy")
    r_sw = snap_w.evaluate(w_only, properties=("energy", "forces"))
    r_swhe = snap_whe.evaluate(atoms, properties=("energy", "forces"))
    assert r_swhe["energy"] == pytest.approx(r_sw["energy"], abs=1e-12)
    np.testing.assert_allclose(
        r_swhe["forces"][w_idx], r_sw["forces"], atol=1e-12
    )
    np.testing.assert_allclose(r_swhe["forces"][he_idx], 0.0, atol=0.0)


def test_load_lammps_hybrid_all_bundled_scripts():
    whe = _make_whe_cell()
    m_whe = load_lammps_hybrid("W_2940_2017_2_He_JW2013.snap", backend="numpy")
    r_whe = m_whe.evaluate(whe, properties=("energy", "forces", "stress"))
    assert np.isfinite(r_whe["energy"])
    assert np.all(np.isfinite(r_whe["forces"]))

    # Registry & ArrayFFCalculator one-liner
    calc = ArrayFFCalculator(
        "hybrid", potential="W_2940_2017_2_He_JW2013.snap", backend="numpy"
    )
    whe_copy = whe.copy()
    whe_copy.calc = calc
    assert whe_copy.get_potential_energy() == pytest.approx(
        r_whe["energy"], abs=1e-12
    )

    # All 4 SNAP+ZBL scripts also load cleanly
    for script, atoms in [
        ("Ta06A.snap", bulk("Ta", "bcc", a=3.30, cubic=True)),
        ("W_2940_2017_2.snap", bulk("W", "bcc", a=3.185, cubic=True)),
        ("InP_JCPA2020.snap", bulk("InP", "zincblende", a=5.87, cubic=True)),
        (
            "WBe_Wood_PRB2019.snap",
            Atoms(
                "WBe",
                positions=[[0, 0, 0], [2.4, 0, 0]],
                cell=[10, 10, 10],
                pbc=True,
            ),
        ),
    ]:
        pot = load_lammps_hybrid(script, backend="numpy")
        res = pot.evaluate(atoms, properties=("energy", "forces"))
        assert np.isfinite(res["energy"])
        assert np.all(np.isfinite(res["forces"]))


@pytest.mark.skipif(not HAS_LAMMPS, reason="lmp_serial not found")
def test_hybrid_and_table_match_lammps():
    whe = _make_whe_cell()
    data_dir = resolve_potential("W_2940_2017_2_He_JW2013.snap", "snap").parent
    script_whe = (
        f"pair_style hybrid/overlay zbl 4 4.8 snap "
        f"table spline 10000 table spline 10000\n"
        f"pair_coeff 1 1 zbl 74 74\n"
        f"pair_coeff * * snap {data_dir}/W_2940_2017_2.snapcoeff "
        f"{data_dir}/W_2940_2017_2.snapparam W NULL\n"
        f"pair_coeff 2 2 table 1 {data_dir}/He_He_JW2013.table HeHe\n"
        f"pair_coeff 1 2 table 2 {data_dir}/W_He_JW2013.table WHe\n"
    )
    lmp_e, lmp_f = _run_lammps_hybrid(script_whe, whe)

    # Conservative=True matches LAMMPS energy to ~1e-12 eV
    m_cons = load_lammps_hybrid(
        "W_2940_2017_2_He_JW2013.snap",
        conservative_table=True,
        backend="numpy",
    )
    r_cons = m_cons.evaluate(whe, properties=("energy", "forces"))
    assert r_cons["energy"] == pytest.approx(lmp_e, abs=1e-9)

    # Conservative=False also matches LAMMPS F-spline forces to <1e-8 eV/A
    m_lmp = load_lammps_hybrid(
        "W_2940_2017_2_He_JW2013.snap",
        conservative_table=False,
        backend="numpy",
    )
    r_lmp = m_lmp.evaluate(whe, properties=("energy", "forces"))
    assert r_lmp["energy"] == pytest.approx(lmp_e, abs=1e-9)
    np.testing.assert_allclose(r_lmp["forces"], lmp_f, atol=1e-8)

    # Also check Ta06A.snap and InP_JCPA2020.snap against lmp_serial
    rng = np.random.default_rng(11)
    ta = bulk("Ta", "bcc", a=3.30, cubic=True).repeat((2, 2, 2))
    ta.positions += rng.normal(scale=0.05, size=ta.positions.shape)
    script_ta = (
        f"pair_style hybrid/overlay zbl 4 4.8 snap\n"
        f"pair_coeff 1 1 zbl 73 73\n"
        f"pair_coeff * * snap {data_dir}/Ta06A.snapcoeff "
        f"{data_dir}/Ta06A.snapparam Ta\n"
    )
    ta_e, ta_f = _run_lammps_hybrid(script_ta, ta)
    r_ta = load_lammps_hybrid("Ta06A.snap", backend="numpy").evaluate(
        ta, properties=("energy", "forces")
    )
    assert r_ta["energy"] == pytest.approx(ta_e, abs=1e-9)
    np.testing.assert_allclose(r_ta["forces"], ta_f, atol=1e-9)

    inp_at = bulk("InP", "zincblende", a=5.87, cubic=True)
    inp_at.positions += rng.normal(scale=0.05, size=inp_at.positions.shape)
    script_inp = (
        f"pair_style hybrid/overlay zbl 4 4.2 snap\n"
        f"pair_coeff 1 1 zbl 49 49\n"
        f"pair_coeff 1 2 zbl 49 15\n"
        f"pair_coeff 2 2 zbl 15 15\n"
        f"pair_coeff * * snap {data_dir}/InP_JCPA2020.snapcoeff "
        f"{data_dir}/InP_JCPA2020.snapparam In P\n"
    )
    inp_e, inp_f = _run_lammps_hybrid(script_inp, inp_at)
    r_inp = load_lammps_hybrid("InP_JCPA2020.snap", backend="numpy").evaluate(
        inp_at, properties=("energy", "forces")
    )
    assert r_inp["energy"] == pytest.approx(inp_e, abs=1e-9)
    np.testing.assert_allclose(r_inp["forces"], inp_f, atol=1e-9)
