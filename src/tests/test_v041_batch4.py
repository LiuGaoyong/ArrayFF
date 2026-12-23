"""Regression tests for v0.4.1 Batch 4 (electrostatics, optimize, train, IO)."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from arrayff import ArrayFFCalculator
from arrayff.core.exceptions import AccuracyWarning
from arrayff.data import resolve_potential
from arrayff.io import (
    export,
    read_ffield,
    read_ilp,
    read_kc,
    read_snap,
    read_sw,
    read_tersoff,
    read_vashishta,
    write_ilp,
    write_kc,
    write_setfl,
    write_snap,
    write_sw,
    write_tersoff,
    write_uf3_lammps,
    write_vashishta,
)
from arrayff.io.eam_setfl import read_fs
from arrayff.io.export import read_parameters_json
from arrayff.models.electrostatics import EEM, PQEq, QEq
from arrayff.models.electrostatics.solvers.pme import pme_setup
from arrayff.models.interlayer import ILP
from arrayff.models.pairwise import LennardJones
from arrayff.models.snap import SNAP
from arrayff.models.tersoff import Tersoff
from arrayff.models.uf.fit import template as uf3_template
from arrayff.optimize import call_dimer


def test_pme_accuracy_monotonic_and_oom_cap():
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2))
    nacl.rattle(stdev=0.05, seed=1)
    chi = {11: 2.8, 17: 8.3}
    jay = {11: 4.6, 17: 9.4}
    ref = QEq(
        chi=chi,
        J=jay,
        kernel="gaussian",
        solver="ewald",
        ewald_accuracy=1e-12,
        ewald_cutoff=8.0,
        backend="numpy",
    )
    e_ref = ref.energy(nacl)
    errs = []
    for acc in (1e-4, 1e-5, 1e-6, 1e-7):
        m = QEq(
            chi=chi,
            J=jay,
            kernel="gaussian",
            solver="pme",
            ewald_accuracy=acc,
            ewald_cutoff=8.0,
            backend="numpy",
        )
        errs.append(abs(m.energy(nacl) - e_ref))
    assert all(errs[i] > errs[i + 1] for i in range(len(errs) - 1)), errs

    # Huge cell with tight accuracy triggers AccuracyWarning and caps grid
    big_cell = np.diag([400.0, 400.0, 400.0])
    with pytest.warns(AccuracyWarning, match="exceeds"):
        setup = pme_setup(big_cell, accuracy=1e-8, real_cutoff=8.0)
    assert setup.mesh[0] * setup.mesh[1] * setup.mesh[2] <= 256**3


def test_pqeq_cg_indefinite_periodic_and_mixed_pbc():
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    nacl.rattle(stdev=0.06, seed=4)
    m_dense = PQEq(
        preset="universal",
        solver_method="dense",
        ewald_accuracy=1e-10,
        backend="numpy",
    )
    m_cg = PQEq(
        preset="universal",
        solver_method="cg",
        ewald_accuracy=1e-10,
        backend="numpy",
    )
    r_d = m_dense.evaluate(nacl, properties=("energy", "forces", "charges"))
    r_c = m_cg.evaluate(nacl, properties=("energy", "forces", "charges"))
    assert r_c["energy"] == pytest.approx(r_d["energy"], abs=1e-8)
    np.testing.assert_allclose(r_c["charges"], r_d["charges"], atol=1e-8)
    np.testing.assert_allclose(r_c["forces"], r_d["forces"], atol=1e-7)

    # Mixed PBC raises NotImplementedError consistently with QEq/EEM
    slab = nacl.copy()
    slab.set_pbc([True, True, False])
    with pytest.raises(NotImplementedError, match="fully periodic"):
        m_dense.energy(slab)


def test_electrostatics_numpy_float32_dtype_preserved():
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    nacl.rattle(stdev=0.05, seed=2)
    chi = {11: 2.8, 17: 8.3}
    jay = {11: 4.6, 17: 9.4}
    for solver, method in [("pme", "cg"), ("ewald", "minres")]:
        m = QEq(
            chi=chi,
            J=jay,
            kernel="gaussian",
            solver=solver,
            solver_method=method,
            ewald_accuracy=1e-5,
            ewald_cutoff=7.0,
            backend="numpy",
            dtype=np.float32,
        )
        system, nbrs, params = m._context(nacl)
        out = m.analytic(
            system, nbrs, params, ("energy", "forces", "stress", "charges")
        )
        assert out["charges"].dtype == np.float32
        assert out["forces"].dtype == np.float32
        assert out["stress"].dtype == np.float32


def test_call_dimer_records_exact_r0_energy_and_forces():
    # Simple LJ dimer saddle-like geometry
    atoms = Atoms(
        "Ar3",
        positions=[[0.0, 0.0, 0.0], [3.6, 0.0, 0.0], [1.8, 3.0, 0.0]],
    )
    pot = LennardJones(sigma=3.4, epsilon=0.01, cutoff=8.0, backend="numpy")
    res = call_dimer(
        atoms,
        calc=ArrayFFCalculator(pot),
        max_steps=3,
        fmax=1e-6,
        logfile=None,
    )
    assert len(res.lst) >= 2
    for frame in res.lst:
        rec_e = frame.get_potential_energy()
        rec_f = frame.get_forces()
        fresh = pot.evaluate(frame, properties=("energy", "forces"))
        assert rec_e == pytest.approx(fresh["energy"], abs=1e-12)
        np.testing.assert_allclose(rec_f, fresh["forces"], atol=1e-12)


def test_ase_calculator_invalidates_on_layer_array_change():
    # Two graphene-like C atoms; changing mol-id flips intra vs inter-layer
    atoms = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.4]],
        cell=[10.0, 10.0, 20.0],
        pbc=True,
    )
    atoms.set_array("mol-id", np.array([1, 2], dtype=int))
    calc = ArrayFFCalculator(ILP("BNCH.ILP", backend="numpy"))
    atoms.calc = calc
    e_inter = atoms.get_potential_energy()
    assert abs(e_inter) > 1e-5

    # Put both atoms in same layer without moving positions -> must recompute!
    atoms.arrays["mol-id"][:] = 1
    assert "mol-id" in calc.check_state(atoms)
    e_same = atoms.get_potential_energy()
    assert e_same == pytest.approx(0.0, abs=1e-12)


def test_trainer_unlabeled_batch_and_loss_scheduler_columns(tmp_path):
    torch = pytest.importorskip("torch")
    from arrayff import TorchModel
    from arrayff.train.data import Reference
    from arrayff.train.metrics import evaluate_model
    from arrayff.train.trainer import Trainer

    # 1. evaluate_model skips unlabeled mini-batch without NaN poisoning
    per = bulk("Ar", "fcc", a=5.26, cubic=True)
    per.rattle(stdev=0.05, seed=1)
    mol = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
    lj_ref = LennardJones(backend="numpy")
    r_per = lj_ref.evaluate(per, properties=("energy", "forces", "stress"))
    r_mol = lj_ref.evaluate(mol, properties=("energy", "forces"))

    tm = TorchModel("lj", species=[18])
    refs = [
        Reference(atoms=mol, energy=None, forces=None, stress=None),
        Reference(
            atoms=per,
            energy=r_per["energy"],
            forces=r_per["forces"],
            stress=r_per["stress"],
        ),
    ]
    metrics = evaluate_model(
        tm,
        refs,
        loss_cfg={"type": "mse", "energy": 0.0, "forces": 0.0, "stress": 1.0},
        batch_size=1,
    )
    assert np.isfinite(metrics["loss"])

    # 2. LossCoeffScheduler dynamically enables stress at epoch 2
    from ase.io import write as ase_write

    p1 = per.copy()
    p1.info["energy"] = float(r_per["energy"])
    p1.arrays["forces"] = r_per["forces"]
    p1.info["stress"] = r_per["stress"]
    p2 = per.copy()
    p2.positions[0, 0] += 0.04
    r2 = lj_ref.evaluate(p2, properties=("energy", "forces", "stress"))
    p2.info["energy"] = float(r2["energy"])
    p2.arrays["forces"] = r2["forces"]
    p2.info["stress"] = r2["stress"]
    train_xyz = tmp_path / "train.xyz"
    valid_xyz = tmp_path / "valid.xyz"
    ase_write(train_xyz, [p1, p2], format="extxyz")
    ase_write(valid_xyz, [p1, p2], format="extxyz")

    # Nudge initial parameters so loss improves
    with torch.no_grad():
        tm.component("lj").raw_epsilon.add_(0.2)
    cfg = {
        "model": {"spec": "lj", "species": [18]},
        "data": {
            "train": str(train_xyz),
            "valid": str(valid_xyz),
            "valid_fraction": 0.2,
            "energy_key": "energy",
            "forces_key": "forces",
            "stress_key": "stress",
        },
        "loss": {
            "type": "mse",
            "energy": 1.0,
            "forces": 0.0,
            "stress": 0.0,
            "per_atom_energy": True,
            "schedule": [
                {"epoch": 2, "energy": 1.0, "forces": 1.0, "stress": 100.0}
            ],
        },
        "train": {
            "seed": 0,
            "device": "cpu",
            "dtype": "float64",
            "optimizer": "adam",
            "lr": 1e-2,
            "epochs": 3,
            "batch_size": 2,
            "patience": 10,
            "monitor": "loss",
            "scheduler": "none",
        },
        "output": {"dir": str(tmp_path / "out")},
    }
    summary = Trainer(cfg, model=tm).fit()
    assert summary["epoch"] == 3
    with (tmp_path / "out" / "log.csv").open() as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    assert "valid_stress_mae" in header
    assert "valid_stress_rmse" in header
    # Epoch 2 row should have non-empty stress MAE & best.pt updated
    idx_s = header.index("valid_stress_mae")
    assert rows[2][idx_s] != ""
    assert (tmp_path / "out" / "best.pt").exists()
    # Keep unused variable quiet
    assert np.isfinite(r_mol["energy"])


def test_io_and_export_roundtrips_and_guards(tmp_path):
    pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import QEqTorch
    from arrayff.models.pairwise._torch import (
        BuckinghamTorch,
        LJ93Torch,
        LJTorch,
        MorseTorch,
    )

    # 1. Explicit LJ per-element cutoffs preserved in JSON export
    lj_t = LJTorch([18, 29])
    lj_plain = lj_t.as_potential()
    (lj_json,) = export(lj_plain, tmp_path / "lj.json")
    lj_data = read_parameters_json(lj_json)
    assert isinstance(lj_data["cutoff"], dict)
    assert set(lj_data["cutoff"].keys()) == {18, 29}

    # 2. MorseTorch / LJ93Torch / BuckinghamTorch preserve shift & smooth
    for mod, fname in [
        (
            MorseTorch([29], {29: {"r0": 2.5, "depth": 0.4, "a": 1.4}}),
            "m.json",
        ),
        (LJ93Torch([29], {29: {"r0": 2.5, "depth": 0.4}}), "l93.json"),
        (
            BuckinghamTorch([29], {29: {"A": 500.0, "rho": 0.3, "C": 10.0}}),
            "b.json",
        ),
    ]:
        (p,) = export(mod, tmp_path / fname)
        d = read_parameters_json(p)
        assert "shift" in d and "smooth" in d

    # 3. QEq/EEM & Torch variants preserve kernel, ke, ewald_* in JSON
    water = molecule("H2O")
    water.set_cell([12.0, 12.0, 12.0])
    water.set_pbc(True)
    for model_obj, cls, key, fn in [
        (
            EEM(
                chi={1: 4.5, 8: 8.5},
                eta={1: 6.0, 8: 5.0},
                kernel="gaussian",
                ke=14.4,
                ewald_cutoff=8.5,
                ewald_accuracy=1e-7,
                backend="numpy",
            ),
            EEM,
            "eta",
            "eem.json",
        ),
        (
            QEqTorch(
                [1, 8],
                chi={1: 4.5, 8: 8.5},
                J={1: 12.0, 8: 10.0},
                kernel="gaussian",
                ke=14.4,
                ewald_cutoff=8.5,
                ewald_accuracy=1e-7,
            ),
            QEq,
            "J",
            "qeq.json",
        ),
    ]:
        (p,) = export(model_obj, tmp_path / fn)
        d = read_parameters_json(p)
        assert d["kernel"] == "gaussian"
        assert d["ke"] == pytest.approx(14.4)
        assert d["ewald_cutoff"] == pytest.approx(8.5)
        assert d["ewald_accuracy"] == pytest.approx(1e-7)
        reloaded = cls(
            chi=d["chi"],
            **{key: d[key]},
            shielding=d["shielding"],
            q_total=d["q_total"],
            kernel=d["kernel"],
            ke=d["ke"],
            ewald_cutoff=d["ewald_cutoff"],
            ewald_accuracy=d["ewald_accuracy"],
            backend="numpy",
        )
        assert reloaded.energy(water) == pytest.approx(
            model_obj.energy(water), abs=1e-11
        )

    # 4. export(SNAP, "foo.snap") writes .snapcoeff + .snapparam and reloads
    snap = SNAP("Ta06A.snapcoeff", backend="numpy")
    written = export(snap, tmp_path / "exported.snap")
    assert written[0].name == "exported.snapcoeff"
    assert written[1].name == "exported.snapparam"
    snap_re = SNAP(tmp_path / "exported.snap", backend="numpy")
    ta = bulk("Ta", "bcc", a=3.3, cubic=True)
    assert snap_re.energy(ta) == pytest.approx(snap.energy(ta), abs=1e-12)

    # 5. Tersoff export suffix variant mismatch rejected
    t_mod = Tersoff("Si.tersoff.mod", backend="numpy")
    with pytest.raises(ValueError, match="implies variant"):
        export(t_mod, tmp_path / "wrong.tersoff.zbl")

    # 6. write_setfl rejects Finnis-Sinclair tables
    fs_tbl = read_fs(resolve_potential("NiAlH_jea.eam.fs", "eam"))
    with pytest.raises(ValueError, match="write_fs"):
        write_setfl(fs_tbl, tmp_path / "bad.eam.alloy")

    # 7. Full float64 roundtrip for ILP, KC, Tersoff, SW, Vashishta, SNAP
    ilp_p = read_ilp(resolve_potential("BNCH.ILP", "interlayer"))
    write_ilp(ilp_p, tmp_path / "a.ILP")
    assert read_ilp(tmp_path / "a.ILP") == ilp_p

    kc_p = read_kc(resolve_potential("CC.KC-full", "interlayer"))
    write_kc(kc_p, tmp_path / "a.KC-full")
    assert read_kc(tmp_path / "a.KC-full") == kc_p

    t_p = read_tersoff(resolve_potential("Si.tersoff.modc", "tersoff"))
    write_tersoff(t_p, tmp_path / "a.tersoff.modc")
    assert read_tersoff(tmp_path / "a.tersoff.modc") == t_p

    sw_p = read_sw(resolve_potential("Si.sw", "sw"))
    write_sw(sw_p, tmp_path / "a.sw")
    assert read_sw(tmp_path / "a.sw") == sw_p

    v_p = read_vashishta(resolve_potential("SiO.1990.vashishta", "vashishta"))
    write_vashishta(v_p, tmp_path / "a.vashishta")
    assert read_vashishta(tmp_path / "a.vashishta") == v_p

    s_p = read_snap(
        resolve_potential("Ta06A.snapcoeff", "snap"),
        resolve_potential("Ta06A.snapparam", "snap"),
    )
    c_out, p_out = write_snap(s_p, tmp_path / "s.snapcoeff")
    s_re = read_snap(c_out, p_out)
    assert s_re.rcutfac == s_p.rcutfac
    np.testing.assert_array_equal(
        s_re.elements[0].beta, s_p.elements[0].beta
    )

    # 8. Warnings on duplicate ReaxFF symbol & nonzero UF3 onebody
    with pytest.warns(UserWarning, match="duplicate"):
        read_ffield(resolve_potential("ffield.reax.NiYSZCHO", "reaxff"))

    uf_p = uf3_template(["Cu"], r_min=1.5, r_cut=4.0, n_intervals=4)
    uf_p.onebody["Cu"] = -3.5
    with pytest.warns(UserWarning, match="onebody"):
        write_uf3_lammps(uf_p, tmp_path / "u.uf3")
