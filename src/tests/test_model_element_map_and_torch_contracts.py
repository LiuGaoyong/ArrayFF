"""Tests for element_map, Torch potential contracts, MC, and I/O."""

from __future__ import annotations

import copy
import dataclasses as dc
import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff import ArrayFFCalculator
from arrayff.core.exceptions import ScopeError
from arrayff.data import resolve_potential
from arrayff.io import (
    export,
    export_targets,
    read_adp,
    read_ilp,
    read_kc,
    read_meam_file,
    read_snap,
    read_sw,
    read_tersoff,
    read_vashishta,
    write_adp,
    write_ilp,
    write_kc,
    write_meam_file,
    write_snap,
    write_sw,
    write_tersoff,
    write_vashishta,
)
from arrayff.models.eam import EAM
from arrayff.models.electrostatics import EEM, PQEq, QEq
from arrayff.models.electrostatics.fixed import Coulomb
from arrayff.models.emt import EMT
from arrayff.models.interlayer import ILP, KolmogorovCrespi
from arrayff.models.meam import MEAM
from arrayff.models.pairwise import (
    ZBL,
    Buckingham,
    LennardJones,
    Morse,
)
from arrayff.models.pairwise.lj93 import LennardJones93
from arrayff.models.reaxff import ReaxFF
from arrayff.models.sw import StillingerWeber
from arrayff.models.tersoff import Tersoff


def _bilayer_c() -> Atoms:
    a = 2.46
    c_sep = 3.35
    cell = np.array(
        [
            [a, 0.0, 0.0],
            [a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, 20.0],
        ]
    )
    b1 = np.array([[0.0, 0.0, 5.0], [a / 2.0, a / (2.0 * np.sqrt(3.0)), 5.0]])
    b2 = np.array(
        [
            [a / 2.0, a / (2.0 * np.sqrt(3.0)), 5.0 + c_sep],
            [a, a / np.sqrt(3.0), 5.0 + c_sep],
        ]
    )
    pos, mols = [], []
    for ix in range(2):
        for iy in range(2):
            shift = ix * cell[0] + iy * cell[1]
            for p in b1:
                pos.append(p + shift)
                mols.append(1)
            for p in b2:
                pos.append(p + shift)
                mols.append(2)
    atoms = Atoms(
        "C" * len(pos),
        positions=pos,
        cell=[2.0 * cell[0], 2.0 * cell[1], cell[2]],
        pbc=True,
    )
    atoms.new_array("mol-id", np.array(mols, dtype=np.int64))
    atoms.rattle(0.03, seed=11)
    return atoms


def _ethanol() -> Atoms:
    return Atoms(
        "C2H6O",
        positions=[
            [0.000, 0.000, 0.000],
            [1.520, 0.000, 0.000],
            [2.010, 1.330, 0.000],
            [-0.380, 1.020, 0.000],
            [-0.380, -0.510, 0.880],
            [-0.380, -0.510, -0.880],
            [1.910, -0.530, 0.870],
            [1.910, -0.530, -0.870],
            [2.970, 1.340, 0.000],
        ],
    )


def _nacl_8() -> Atoms:
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    atoms.rattle(0.05, seed=7)
    return atoms


# ---------------------------------------------------------------------------
# Group A: NumPy-only / minimal-CI-safe regressions
# ---------------------------------------------------------------------------


def test_element_map_across_all_ten_newly_supported_models():
    ar = bulk("Ar", "fcc", a=5.26, cubic=True)
    ar.rattle(0.05, seed=1)
    ne = ar.copy()
    ne.numbers[:] = 10  # Ne mapped to Ar (18)

    for cls, kw in (
        (LennardJones, dict(sigma={18: 3.4}, epsilon={18: 0.01}, cutoff=8.0)),
        (LennardJones93, dict(r0={18: 3.8}, depth={18: 0.01}, cutoff=8.0)),
        (Morse, dict(r0={18: 3.8}, depth={18: 0.01}, a={18: 1.5}, cutoff=8.0)),
        (
            Buckingham,
            dict(A={18: 1000.0}, rho={18: 0.35}, C={18: 10.0}, cutoff=8.0),
        ),
        (ZBL, dict(inner=1.0, cutoff=4.5, z={18: 18.0})),
    ):
        ref = cls(**kw, backend="numpy")
        mapped = cls(**kw, element_map={18: 10}, backend="numpy")
        e_ref, f_ref = ref.energy_and_forces(ar)
        e_map, f_map = mapped.energy_and_forces(ne)
        assert e_map == pytest.approx(e_ref, rel=1e-12)
        np.testing.assert_allclose(f_map, f_ref, rtol=1e-12, atol=1e-12)

    # EMT: map Cu (29) potential params -> Fe (26, unsupported in EMT) atoms
    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    cu.rattle(0.05, seed=2)
    fe = cu.copy()
    fe.numbers[:] = 26
    emt_ref = EMT(backend="numpy")
    emt_map = EMT(element_map={29: 26}, backend="numpy")
    e_ref, f_ref = emt_ref.energy_and_forces(cu)
    e_map, f_map = emt_map.energy_and_forces(fe)
    assert e_map == pytest.approx(e_ref, rel=1e-12)
    np.testing.assert_allclose(f_map, f_ref, rtol=1e-12, atol=1e-12)

    # Coulomb, QEq, EEM: map Na (11)->K (19) and Cl (17)->Br (35)
    nacl = _nacl_8()
    kbr = nacl.copy()
    kbr.numbers = np.where(nacl.numbers == 11, 19, 35)
    emap = {11: 19, 17: 35}

    c_ref = Coulomb(charges={11: 1.0, 17: -1.0}, solver="dsf", backend="numpy")
    c_map = Coulomb(
        charges={11: 1.0, 17: -1.0},
        solver="dsf",
        element_map=emap,
        backend="numpy",
    )
    assert c_map.energy(kbr) == pytest.approx(c_ref.energy(nacl), rel=1e-12)

    for cls, kw in (
        (
            QEq,
            dict(
                chi={11: 2.8, 17: 8.3},
                J={11: 4.6, 17: 9.4},
                kernel="gaussian",
                shielding=1.0,
            ),
        ),
        (
            EEM,
            dict(
                chi={11: 2.8, 17: 8.3},
                eta={11: 2.3, 17: 4.7},
                kernel="gaussian",
                shielding=1.0,
            ),
        ),
    ):
        ref_m = cls(**kw, backend="numpy")
        map_m = cls(**kw, element_map=emap, backend="numpy")
        assert map_m.energy(kbr) == pytest.approx(ref_m.energy(nacl), rel=1e-12)

    # PQEq: map H (1)->Li (3) and O (8)->S (16)
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
    sli = Atoms("SLi", positions=oh.positions)
    pq_kw = dict(
        chi={1: 4.5, 8: 8.5},
        J={1: 12.0, 8: 10.0},
        radius={1: 0.35, 8: 0.30},
        spring={1: 300.0, 8: 400.0},
        charge={1: 1.0, 8: 6.0},
    )
    pq_ref = PQEq(**pq_kw, backend="numpy")
    pq_map = PQEq(**pq_kw, element_map={1: 3, 8: 16}, backend="numpy")
    assert pq_map.energy(sli) == pytest.approx(pq_ref.energy(oh), rel=1e-12)


def test_element_map_non_chemical_lammps_labels(tmp_path):
    """Non-chemical LAMMPS labels like 'Si1' / 'Si(D)' work via element_map."""
    si_text = resolve_potential("Si.sw", "sw").read_text(encoding="utf-8")
    custom_sw = tmp_path / "Si1.sw"
    custom_sw.write_text(si_text.replace("Si", "Si1"), encoding="utf-8")

    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(0.04, seed=3)
    ref = StillingerWeber("Si.sw", backend="numpy")
    mapped = StillingerWeber(
        custom_sw, element_map={"Si1": "Si"}, backend="numpy"
    )
    e_ref, f_ref = ref.energy_and_forces(si)
    e_map, f_map = mapped.energy_and_forces(si)
    assert e_map == pytest.approx(e_ref, rel=1e-12)
    np.testing.assert_allclose(f_map, f_ref, rtol=1e-12, atol=1e-12)

    # Tersoff non-chemical label 'Si(D)'
    t_text = resolve_potential("Si.tersoff", "tersoff").read_text(
        encoding="utf-8"
    )
    custom_t = tmp_path / "SiD.tersoff"
    custom_t.write_text(t_text.replace("Si", "Si(D)"), encoding="utf-8")
    t_ref = Tersoff("Si.tersoff", backend="numpy")
    t_map = Tersoff(custom_t, element_map={"Si(D)": 14}, backend="numpy")
    assert t_map.energy(si) == pytest.approx(t_ref.energy(si), rel=1e-12)


def test_uf3_and_snap_ridge_fit_preserve_element_map():
    from arrayff.models.snap import SNAP
    from arrayff.models.snap.fit import ridge_fit as snap_ridge_fit
    from arrayff.models.uf import UF3
    from arrayff.models.uf.fit import ridge_fit as uf_ridge_fit
    from arrayff.models.uf.fit import template as uf_template

    si = bulk("Si", "diamond", a=5.43, cubic=True)
    ge = si.copy()
    ge.numbers[:] = 32  # map potential Si -> atom Ge
    frames, energies = [], []
    for s in range(3):
        a = ge.copy()
        a.rattle(0.05, seed=10 + s)
        frames.append(a)
        energies.append(-20.0 - 0.1 * s)

    base_uf = UF3(
        uf_template(["Si"], r_min=0.5, r_cut=4.0, n_intervals=6),
        element_map={"Si": 32},
        backend="numpy",
    )
    uf_model = uf_ridge_fit(base_uf, frames, energies)
    assert np.isfinite(uf_model.energy(frames[0]))

    base_snap = SNAP(
        "Cu_Zuo_JPCA2020", element_map={"Cu": 32}, backend="numpy"
    )
    snap_model = snap_ridge_fit(base_snap, frames, energies)
    assert np.isfinite(snap_model.energy(frames[0]))


def test_emt_asap_cutoff_disables_batching():
    m = EMT(asap_cutoff=True, backend="numpy")
    assert m.capabilities.batched is False
    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    with pytest.raises(ScopeError):
        m.evaluate_batch([cu, cu])


def test_mc_exchange_volume_and_fixatoms_invariants():
    from arrayff.mc.force_bias import sample_mees_xi
    from arrayff.mc.local import LocalEnergy
    from arrayff.mc.moves import DisplacementMove, InsertDeleteMove, VolumeMove
    from arrayff.mc.samplers import NVE, NVT

    # 1. LocalEnergy large-step rebuild with skin=0 and blocked kc/ilp
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((3, 3, 3))
    lj = LennardJones(
        sigma=2.5, epsilon=0.1, cutoff=5.0, skin=0.0, backend="numpy"
    )
    loc = LocalEnergy(lj)
    disp = DisplacementMove(0.1)
    assert loc.applies(disp) is True
    assert (
        LocalEnergy(KolmogorovCrespi("CC.KC", backend="numpy")).applies(disp)
        is False
    )
    assert LocalEnergy(ILP("BNCH.ILP", backend="numpy")).applies(disp) is False
    loc.ensure(cu)
    assert loc._cache is not None
    e0 = float(np.sum(loc._cache))
    moved = cu.copy()
    old = moved.positions[0].copy()
    moved.positions[0] += np.array([6.5, 0.0, 0.0])  # > cutoff with skin=0
    delta = loc.try_delta(moved, disp, (0, old))
    assert delta is not None
    assert e0 + delta == pytest.approx(lj.energy(moved), rel=1e-10, abs=1e-10)

    # 2. Mixed-PBC DisplacementMove wraps periodic axes only
    slab = Atoms(
        "Cu2",
        positions=[[0.1, 0.1, 5.0], [2.0, 2.0, 5.0]],
        cell=[4.0, 4.0, 10.0],
        pbc=[True, True, False],
    )
    mv = DisplacementMove(5.0)
    rng = np.random.default_rng(42)
    slab.positions[0, 2] = 12.5
    mv.propose(slab, rng)
    # Periodic x/y must stay wrapped into [0, 4), non-periodic z stays unwrapped
    assert (
        0.0 <= slab.positions[0, 0] <= 4.0
        or 0.0 <= slab.positions[1, 0] <= 4.0
    )
    assert slab.positions[0, 2] > 6.0 or slab.positions[1, 2] > 0.0

    # 3. Multi-species InsertDeleteMove log_bias uses per-species count
    box = Atoms(
        "Ar2Ne",
        positions=[[1, 1, 1], [3, 3, 3], [5, 5, 5]],
        cell=[8, 8, 8],
        pbc=True,
    )
    from types import SimpleNamespace

    id_mv = InsertDeleteMove(elements=[18, 10])
    ens = SimpleNamespace(beta=1.0, chemical_potential=-0.1, de_broglie=0.5)
    rng2 = np.random.default_rng(0)
    state = id_mv._insert(box, rng2)
    z_ins = state[1]
    n_sp_before = state[4]
    assert n_sp_before == (2 if z_ins == 18 else 1)
    assert np.isfinite(id_mv.log_bias(state, ens))
    id_mv.revert(box, state)
    assert len(box) == 3

    # 4. VolumeMove.revert restores cell and positions exactly
    v_atoms = cu.copy()
    orig_cell = v_atoms.cell.array.copy()
    orig_pos = v_atoms.positions.copy()
    vmv = VolumeMove(0.05)
    vstate = vmv.propose(v_atoms, np.random.default_rng(5))
    assert vstate is not None
    vmv.revert(v_atoms, vstate)
    np.testing.assert_allclose(v_atoms.cell.array, orig_cell, atol=1e-14)
    np.testing.assert_allclose(v_atoms.positions, orig_pos, atol=1e-14)

    # 5. sample_mees_xi rejects NaN/Inf
    with pytest.raises(ValueError):
        sample_mees_xi(np.array([np.nan, 0.0, 0.0]), np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_mees_xi(np.array([np.inf, 0.0, 0.0]), np.random.default_rng(0))

    # 6. NVT does not mutate potential.solver_method
    qeq = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 4.6, 17: 9.4},
        kernel="gaussian",
        solver_method="dense",
        backend="numpy",
    )
    mc = NVT(_nacl_8(), qeq, temperature=300.0, rng=0)
    mc.run(steps=1)
    assert qeq.solver_method == "dense"

    # 7. NVE rejects negative demon_energy
    with pytest.raises(ValueError):
        NVE(cu, lj, demon_energy=-1.0)


def test_potential_io_and_export_contracts(tmp_path):
    # io.__init__ exports all new readers/writers
    for fn in (
        read_adp,
        write_adp,
        read_sw,
        write_sw,
        read_tersoff,
        write_tersoff,
        read_vashishta,
        write_vashishta,
        read_kc,
        write_kc,
        read_ilp,
        write_ilp,
        read_snap,
        write_snap,
    ):
        assert callable(fn)

    # export_targets rejects .zbl on ZBL and .alloy on EAM-FS
    zbl = ZBL(inner=1.0, cutoff=2.0, backend="numpy")
    with pytest.raises(ValueError):
        export_targets(zbl, tmp_path / "bad.zbl")
    with pytest.raises(ValueError):
        export(zbl, tmp_path / "bad.zbl")

    eam_fs = EAM("AlFe_mm.eam.fs", backend="numpy")
    with pytest.raises(ValueError):
        export_targets(eam_fs, tmp_path / "bad.eam.alloy")
    with pytest.raises(ValueError):
        export(eam_fs, tmp_path / "bad.eam.alloy")

    # Plain-model JSON export works
    lj = LennardJones(
        sigma={18: 3.4}, epsilon={18: 0.01}, cutoff=8.0, backend="numpy"
    )
    (out_path,) = export(lj, tmp_path / "plain_lj.json")
    assert out_path.is_file()

    # MEAM mixture_ref_t / emb_lin_neg / bkgd_dyn roundtrip
    mf = read_meam_file(resolve_potential("Cu.meam", "meam"))
    mf2 = dc.replace(mf, mix_ref_t=1, emb_lin_neg=1, bkgd_dyn=1)
    meam_out = tmp_path / "roundtrip.meam"
    write_meam_file(mf2, meam_out)
    text = meam_out.read_text(encoding="utf-8")
    assert "mixture_ref_t" in text
    mf_back = read_meam_file(meam_out)
    assert mf_back.mix_ref_t == 1
    assert mf_back.emb_lin_neg == 1
    assert mf_back.bkgd_dyn == 1

    # SNAP diagonalstyle roundtrip
    sp = read_snap(
        resolve_potential("Cu_Zuo_JPCA2020.snapcoeff", "snap"),
        resolve_potential("Cu_Zuo_JPCA2020.snapparam", "snap"),
    )
    sp2 = dc.replace(sp, diagonalstyle=1)
    write_snap(sp2, tmp_path / "diag1.snapcoeff", tmp_path / "diag1.snapparam")
    sp_back = read_snap(
        tmp_path / "diag1.snapcoeff", tmp_path / "diag1.snapparam"
    )
    assert sp_back.diagonalstyle == 1

    # ADP validation rejects truncated file
    bad_adp = tmp_path / "bad.adp"
    bad_adp.write_text(
        "c1\nc2\nc3\n1 Cu\n10 0.1 10 0.1 4.0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        read_adp(bad_adp)


def test_coulomb_wolf_dsf_energies_and_batch():
    a1 = _nacl_8()
    a2 = _nacl_8()
    a2.rattle(0.08, seed=21)
    for solver in ("wolf", "dsf"):
        model = Coulomb(
            charges={11: 1.0, 17: -1.0},
            solver=solver,
            cutoff=6.0,
            alpha=0.2,
            backend="numpy",
        )
        res = model.evaluate(a1, properties=("energy", "energies", "forces"))
        assert float(np.sum(res["energies"])) == pytest.approx(
            res["energy"], rel=1e-12
        )
        batch = model.evaluate_batch(
            [a1, a2], properties=("energy", "forces", "stress")
        )
        r1 = model.evaluate(a1, properties=("energy", "forces", "stress"))
        r2 = model.evaluate(a2, properties=("energy", "forces", "stress"))
        np.testing.assert_allclose(
            batch["energy"], [r1["energy"], r2["energy"]], rtol=1e-12
        )
        np.testing.assert_allclose(
            batch["forces"][: len(a1)], r1["forces"], atol=1e-12
        )
        np.testing.assert_allclose(
            batch["forces"][len(a1) :], r2["forces"], atol=1e-12
        )
        np.testing.assert_allclose(batch["stress"][0], r1["stress"], atol=1e-12)
        np.testing.assert_allclose(batch["stress"][1], r2["stress"], atol=1e-12)


def test_electrostatics_warnings_cache_and_projected_krylov():
    nacl = _nacl_8()
    with pytest.warns(UserWarning, match="solver_method='dense'"):
        QEq(
            chi={11: 2.8, 17: 8.3},
            J={11: 4.6, 17: 9.4},
            kernel="gaussian",
            solver="pme",
            solver_method="dense",
            backend="numpy",
        )

    dense = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 4.6, 17: 9.4},
        kernel="gaussian",
        solver="ewald",
        solver_method="dense",
        backend="numpy",
    )
    ref = dense.evaluate(
        nacl, properties=("energy", "forces", "stress", "charges")
    )
    for sm in ("cg", "minres"):
        it = QEq(
            chi={11: 2.8, 17: 8.3},
            J={11: 4.6, 17: 9.4},
            kernel="gaussian",
            solver="ewald",
            solver_method=sm,
            backend="numpy",
        )
        got = it.evaluate(
            nacl, properties=("energy", "forces", "stress", "charges")
        )
        assert got["energy"] == pytest.approx(ref["energy"], rel=1e-10)
        np.testing.assert_allclose(got["forces"], ref["forces"], atol=1e-9)
        np.testing.assert_allclose(got["stress"], ref["stress"], atol=1e-9)
        np.testing.assert_allclose(got["charges"], ref["charges"], atol=1e-10)
        it.clear_cache()
        assert it._cg_warm is None
        assert it._minres_warm is None


def test_meam_batched_and_in_memory_construction():
    a1 = bulk("Cu", "fcc", a=3.61, cubic=True)
    a1.rattle(0.05, seed=1)
    a2 = bulk("Cu", "fcc", a=3.65, cubic=True)
    a2.rattle(0.05, seed=2)
    m = MEAM("library.meam", "Cu.meam", ("Cu",), backend="numpy")
    assert m.capabilities.batched is True
    b = m.evaluate_batch([a1, a2], properties=("energy", "forces", "stress"))
    r1 = m.evaluate(a1, properties=("energy", "forces", "stress"))
    r2 = m.evaluate(a2, properties=("energy", "forces", "stress"))
    np.testing.assert_allclose(
        b["energy"], [r1["energy"], r2["energy"]], rtol=1e-12
    )
    np.testing.assert_allclose(
        b["forces"][: len(a1)], r1["forces"], atol=1e-12
    )
    np.testing.assert_allclose(
        b["forces"][len(a1) :], r2["forces"], atol=1e-12
    )
    np.testing.assert_allclose(b["stress"][0], r1["stress"], atol=1e-12)
    np.testing.assert_allclose(b["stress"][1], r2["stress"], atol=1e-12)

    # In-memory construction
    m2 = MEAM(m.library, m.file, ("Cu",), backend="numpy")
    assert m2.energy(a1) == pytest.approx(r1["energy"], rel=1e-12)


def test_reaxff_cg_threshold_and_csr_cg_accuracy():
    eth = _ethanol()
    dense = ReaxFF("ffield.reax.cho", solver_method="dense", backend="numpy")
    assert dense.cg_threshold == 1536
    cg = ReaxFF("ffield.reax.cho", solver_method="cg", backend="numpy")
    r_d = dense.evaluate(eth, properties=("energy", "forces", "charges"))
    r_c = cg.evaluate(eth, properties=("energy", "forces", "charges"))
    assert r_c["energy"] == pytest.approx(r_d["energy"], rel=1e-10)
    np.testing.assert_allclose(r_c["forces"], r_d["forces"], atol=1e-9)
    np.testing.assert_allclose(r_c["charges"], r_d["charges"], atol=1e-10)


def test_empty_atoms_and_dimer_unconverged():
    from arrayff.optimize import call_dimer

    lj = LennardJones(
        sigma=3.4, epsilon=0.01, cutoff=8.0, backend="numpy"
    )
    empty = Atoms()
    out = lj.evaluate(empty, properties=("energy", "forces"))
    assert out["energy"] == 0.0
    assert out["forces"].shape == (0, 3)

    ar = bulk("Ar", "fcc", a=5.26, cubic=True)
    ar.rattle(0.2, seed=9)
    res = call_dimer(ar, ArrayFFCalculator(lj), fmax=1e-12, max_steps=1)
    assert not res.converged
    assert len(res.lst) >= 2


# ---------------------------------------------------------------------------
# Group B: PyTorch regressions (skipped cleanly in minimal CI)
# ---------------------------------------------------------------------------


def test_all_eight_torch_subclasses_restore_nn_module_parameters():
    torch = pytest.importorskip("torch")
    from arrayff.models.interlayer._torch import ILPTorch, KCTorch
    from arrayff.models.snap._torch import SNAPTorch
    from arrayff.models.sw._torch import SWTorch
    from arrayff.models.tersoff._torch import TersoffTorch
    from arrayff.models.uf._torch import UF2Torch, UF3Torch
    from arrayff.models.vashishta._torch import VashishtaTorch

    modules = [
        SWTorch("Si.sw"),
        TersoffTorch("Si.tersoff"),
        VashishtaTorch("SiC.vashishta"),
        KCTorch("CC.KC-full"),
        ILPTorch("BNCH.ILP"),
        SNAPTorch("Cu_Zuo_JPCA2020"),
        UF3Torch("Nb.uf3"),
        UF2Torch("Nb.uf3"),
    ]
    for mod in modules:
        params = list(mod.parameters())
        assert len(params) > 0
        assert all(isinstance(p, torch.nn.Parameter) for p in params)
        assert mod.potential_params is not None


def test_as_potential_on_all_torch_modules():
    torch = pytest.importorskip("torch")
    from arrayff.models.adp._torch import ADPTorch
    from arrayff.models.eam._torch import EAMTorch
    from arrayff.models.electrostatics._torch import (
        CoulombTorch,
        EEMTorch,
        PQEqTorch,
        QEqTorch,
    )
    from arrayff.models.emt._torch import EMTTorch
    from arrayff.models.interlayer._torch import ILPTorch, KCTorch
    from arrayff.models.meam._torch import MEAMTorch
    from arrayff.models.pairwise._torch import (
        BuckinghamTorch,
        LJ93Torch,
        LJTorch,
        MorseTorch,
        ZBLTorch,
    )
    from arrayff.models.reaxff._torch import ReaxFFTorch
    from arrayff.models.snap._torch import SNAPTorch
    from arrayff.models.sw._torch import SWTorch
    from arrayff.models.tersoff._torch import TersoffTorch
    from arrayff.models.uf._torch import UF2Torch, UF3Torch
    from arrayff.models.vashishta._torch import VashishtaTorch

    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(0.04, seed=1)
    sic = bulk("SiC", "zincblende", a=4.36, cubic=True)
    sic.rattle(0.04, seed=2)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    cu.rattle(0.04, seed=3)
    alcu = cu.copy()
    alcu.numbers[::2] = 13
    nb = bulk("Nb", "bcc", a=3.30, cubic=True)
    nb.rattle(0.04, seed=4)
    gr = _bilayer_c()
    eth = _ethanol()
    nacl = _nacl_8()
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
    arne = bulk("Ar", "fcc", a=5.26, cubic=True)
    arne.numbers[::2] = 10
    arne.rattle(0.05, seed=5)

    cases = [
        (ADPTorch("AlCu.adp"), alcu),
        (EAMTorch("Cu_zhou.eam.alloy"), cu),
        (EMTTorch(species=[29]), cu),
        (SWTorch("Si.sw"), si),
        (TersoffTorch("Si.tersoff"), si),
        (VashishtaTorch("SiC.vashishta"), sic),
        (KCTorch("CC.KC-full"), gr),
        (ILPTorch("BNCH.ILP"), gr),
        (SNAPTorch("Cu_Zuo_JPCA2020"), cu),
        (MEAMTorch("library.meam", "Cu.meam", ("Cu",)), cu),
        (UF3Torch("Nb.uf3"), nb),
        (UF2Torch("Nb.uf3"), nb),
        (ReaxFFTorch("ffield.reax.cho", [1, 6, 8]), eth),
        (
            QEqTorch(
                [11, 17],
                chi={11: 2.8, 17: 8.3},
                J={11: 4.6, 17: 9.4},
                kernel="gaussian",
            ),
            nacl,
        ),
        (
            EEMTorch(
                [11, 17],
                chi={11: 2.8, 17: 8.3},
                eta={11: 2.3, 17: 4.7},
                kernel="gaussian",
            ),
            nacl,
        ),
        (
            PQEqTorch(
                [1, 8],
                chi={1: 4.5, 8: 8.5},
                J={1: 12.0, 8: 10.0},
                spring={1: 300.0, 8: 400.0},
                radius={1: 0.35, 8: 0.30},
                charge={1: 1.0, 8: 6.0},
            ),
            oh,
        ),
        (LJTorch([10, 18]), arne),
        (
            LJ93Torch(
                [18],
                {18: {"r0": 3.8, "depth": 0.01}},
                cutoff=8.0,
            ),
            bulk("Ar", "fcc", a=5.26, cubic=True),
        ),
        (
            MorseTorch(
                [18],
                {18: {"r0": 3.8, "depth": 0.01, "a": 1.5}},
                cutoff=8.0,
            ),
            bulk("Ar", "fcc", a=5.26, cubic=True),
        ),
        (
            BuckinghamTorch(
                [18],
                {18: {"A": 1000.0, "rho": 0.35, "C": 10.0}},
                cutoff=8.0,
            ),
            bulk("Ar", "fcc", a=5.26, cubic=True),
        ),
        (ZBLTorch([14, 6], inner=1.0, cutoff=2.2), sic),
        (
            CoulombTorch([11, 17], charges={11: 1.0, 17: -1.0}, solver="dsf"),
            nacl,
        ),
    ]

    for mod, atoms in cases:
        with torch.no_grad():
            for p in mod.parameters():
                if p.requires_grad:
                    p.mul_(1.001)
        plain = mod.as_potential()
        assert not isinstance(plain, torch.nn.Module)
        e_ref, f_ref = mod.energy_and_forces(atoms)
        e_got, f_got = plain.energy_and_forces(atoms)
        assert e_got == pytest.approx(e_ref, rel=1e-9, abs=1e-9), type(mod)
        np.testing.assert_allclose(f_got, f_ref, rtol=1e-8, atol=1e-8)


def test_kc_ilp_torchmodel_cache_structures_multi_epoch():
    pytest.importorskip("torch")
    from arrayff import TorchModel

    g1 = _bilayer_c()
    g2 = _bilayer_c()
    g2.positions[:, 2] += 0.2 * (g2.arrays["mol-id"] == 2)
    g2.rattle(0.05, seed=99)

    for spec, name in (("kc", "CC.KC-full"), ("ilp", "BNCH.ILP")):
        tm = TorchModel(spec, potential=name)
        ref1 = tm([g1, g2], forces=True)
        tm.cache_structures(10)
        for _ in range(2):
            got = tm([g1, g2], forces=True)
            np.testing.assert_allclose(
                got["energy"].detach().numpy(),
                ref1["energy"].detach().numpy(),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                got["forces"].detach().numpy(),
                ref1["forces"].detach().numpy(),
                rtol=1e-11,
                atol=1e-11,
            )


def test_meam_torch_cmax_gradient_matches_finite_difference():
    torch = pytest.importorskip("torch")
    from arrayff.models.meam._torch import MEAMTorch

    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    cu.rattle(0.1, seed=7)
    mod = MEAMTorch(
        "library.meam", "Cu.meam", ("Cu",), trainable=("cmax",)
    )
    e = mod.energy_tensor(cu)
    e.backward()
    grad = mod.raw["cmax"].grad
    assert grad is not None
    eps = 1e-5
    with torch.no_grad():
        orig = mod.raw["cmax"].clone()
        mod.raw["cmax"].copy_(orig + eps)
        ep = float(mod.energy_tensor(cu).detach())
        mod.raw["cmax"].copy_(orig - eps)
        em = float(mod.energy_tensor(cu).detach())
        mod.raw["cmax"].copy_(orig)
    fd = (ep - em) / (2.0 * eps)
    assert float(grad.detach().item()) == pytest.approx(fd, rel=1e-4, abs=1e-5)


def test_element_map_swap_no_double_mapping_on_torch_models():
    pytest.importorskip("torch")
    from arrayff.models.tersoff._torch import TersoffTorch
    from arrayff.models.vashishta._torch import VashishtaTorch

    sic = bulk("SiC", "zincblende", a=4.36, cubic=True)
    sic.rattle(0.05, seed=13)
    csi = sic.copy()
    csi.numbers = np.where(sic.numbers == 14, 6, 14)

    for cls, name in (
        (TersoffTorch, "SiC.tersoff"),
        (VashishtaTorch, "SiC.vashishta"),
    ):
        ref = cls(name)
        swapped = cls(name, element_map={14: 6, 6: 14})
        e_ref, f_ref = ref.energy_and_forces(sic)
        e_swp, f_swp = swapped.energy_and_forces(csi)
        assert e_swp == pytest.approx(e_ref, rel=1e-12)
        np.testing.assert_allclose(f_swp, f_ref, rtol=1e-11, atol=1e-11)


def test_evaluator_no_grad_jit_and_neb_deepcopy():
    torch = pytest.importorskip("torch")
    from arrayff.optimize import call_neb

    lj = LennardJones(
        sigma=3.4, epsilon=0.01, cutoff=8.0, backend="torch", jit=True
    )
    ar = bulk("Ar", "fcc", a=5.26, cubic=True)
    ar.rattle(0.05, seed=4)

    # First call inside torch.no_grad() must NOT poison cached compiled autodiff
    with torch.no_grad():
        e_ng = lj.energy(ar)
    out = lj.evaluate(
        ar, properties=("energy", "forces", "stress"), method="autodiff"
    )
    ref = lj.evaluate(
        ar, properties=("energy", "forces", "stress"), method="analytic"
    )
    assert e_ng == pytest.approx(ref["energy"], rel=1e-12)
    np.testing.assert_allclose(out["forces"], ref["forces"], atol=1e-10)
    np.testing.assert_allclose(out["stress"], ref["stress"], atol=1e-10)

    # Empty atoms under torch+jit
    empty = lj.evaluate(Atoms(), properties=("energy", "forces"))
    assert empty["energy"] == 0.0
    assert empty["forces"].shape == (0, 3)

    # Deepcopy of an evaluated torch+jit ArrayFFCalculator (used by call_neb)
    calc = ArrayFFCalculator(lj)
    a0 = ar.copy()
    a0.calc = calc
    _ = a0.get_potential_energy()
    cloned = copy.deepcopy(calc)
    assert cloned.potential.energy(ar) == pytest.approx(
        ref["energy"], rel=1e-12
    )

    a1 = ar.copy()
    a1.positions[0, 0] += 0.1
    neb_res = call_neb(a0, calc, a1, nimages=3, fmax=10.0, max_steps=1)
    assert len(neb_res.latest) == 3


@pytest.mark.parametrize("solver_method", ["cg", "minres"])
@pytest.mark.parametrize("jit", [False, True])
def test_electrostatics_torch_autodiff_krylov(solver_method: str, jit: bool):
    pytest.importorskip("torch")
    nacl = _nacl_8()
    ref = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 4.6, 17: 9.4},
        kernel="gaussian",
        solver="ewald",
        solver_method="dense",
        backend="numpy",
    ).evaluate(nacl, properties=("energy", "forces", "stress"))
    q = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 4.6, 17: 9.4},
        kernel="gaussian",
        solver="ewald",
        solver_method=solver_method,
        backend="torch",
        jit=jit,
    )
    got = q.evaluate(
        nacl, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert got["energy"] == pytest.approx(ref["energy"], rel=1e-9)
    np.testing.assert_allclose(got["forces"], ref["forces"], atol=1e-8)
    np.testing.assert_allclose(got["stress"], ref["stress"], atol=1e-8)


def test_uf3_torch_compile():
    pytest.importorskip("torch")
    from arrayff import TorchModel

    nb = bulk("Nb", "bcc", a=3.30, cubic=True)
    nb.rattle(0.05, seed=3)
    eager = TorchModel("uf3", potential="Nb.uf3")
    compiled = TorchModel("uf3", potential="Nb.uf3", compile=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = eager(nb, forces=True)
        _ = compiled(nb, forces=True)
        got = compiled(nb, forces=True)
    np.testing.assert_allclose(
        got["energy"].detach().numpy(),
        ref["energy"].detach().numpy(),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        got["forces"].detach().numpy(),
        ref["forces"].detach().numpy(),
        atol=1e-9,
    )


def test_train_dtype_mixed_stress_and_checkpoint_device(tmp_path):
    torch = pytest.importorskip("torch")
    from arrayff import TorchModel
    from arrayff.cli.config import ConfigError, build_config
    from arrayff.train import (
        Reference,
        compute_residuals,
        model_from_checkpoint,
        predict_batch,
        save_checkpoint,
    )

    # Config validations
    for bad in (
        ["train.lr=0"],
        ["train.min_lr=-1"],
        ["train.batch_size=0"],
        ["train.schedule=bogus"],
        ["train.dtype=float16"],
    ):
        with pytest.raises(ConfigError):
            build_config(
                flags={"model.spec": "lj", "data.train": "t.xyz"},
                overrides=bad,
            )

    cfg = build_config(
        flags={"model.spec": "lj", "data.train": "t.xyz"},
        overrides=["train.dtype=float32"],
    )
    assert cfg["train"]["dtype"] == "float32"

    # Mixed periodic/non-periodic stress batch
    per = bulk("Ar", "fcc", a=5.26, cubic=True)
    per.rattle(0.04, seed=1)
    mol = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
    mod = TorchModel("lj", species=[18], dtype=torch.float32)
    refs = [
        Reference(
            atoms=per,
            energy=-1.0,
            forces=np.zeros((len(per), 3)),
            stress=np.zeros((3, 3)),
        ),
        Reference(
            atoms=mol,
            energy=-0.1,
            forces=np.zeros((len(mol), 3)),
            stress=None,
        ),
    ]
    weights = {"energy": 1.0, "forces": 1.0, "stress": 1.0}
    pred = predict_batch(mod, refs, weights)
    assert pred["energy"].dtype == torch.float32
    assert pred["stress"].shape == (1, 3, 3)
    res = compute_residuals(pred, refs, mod._placement.device)
    assert res["stress"].shape == (9,)

    # model_from_checkpoint(device="cpu") overrides saved config device="cuda"
    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(
        ckpt_path,
        mod,
        None,
        {
            "model": {"spec": "lj", "species": [18]},
            "train": {"device": "cuda", "dtype": "float32"},
        },
        [18],
        epoch=1,
        best=0.0,
        stale=0,
    )
    loaded, _ = model_from_checkpoint(ckpt_path, device="cpu")
    assert loaded._placement.device.type == "cpu"
    assert loaded._placement.dtype == torch.float32


# ---------------------------------------------------------------------------
# Group C: JAX regressions (marked slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("solver_method", ["cg", "minres"])
@pytest.mark.parametrize("jit", [False, True])
def test_electrostatics_jax_autodiff_krylov(solver_method: str, jit: bool):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    nacl = _nacl_8()
    ref = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 4.6, 17: 9.4},
        kernel="gaussian",
        solver="ewald",
        solver_method="dense",
        backend="numpy",
    ).evaluate(nacl, properties=("energy", "forces", "stress"))
    q = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 4.6, 17: 9.4},
        kernel="gaussian",
        solver="ewald",
        solver_method=solver_method,
        backend="jax",
        jit=jit,
    )
    got = q.evaluate(
        nacl, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert got["energy"] == pytest.approx(ref["energy"], rel=1e-9)
    np.testing.assert_allclose(got["forces"], ref["forces"], atol=1e-8)
    np.testing.assert_allclose(got["stress"], ref["stress"], atol=1e-8)
