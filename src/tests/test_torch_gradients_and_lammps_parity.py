"""Tests for Torch parameter gradients, model interfaces, and LAMMPS parity."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.calculator import Calculator

from arrayff import build_potential
from arrayff.core.backend import is_available
from arrayff.core.exceptions import ScopeError
from arrayff.data import resolve_potential
from arrayff.io import export_targets
from arrayff.models.composite import CompositePotential
from arrayff.models.emt import EMT
from arrayff.models.external.base import ExternalASEPotential
from arrayff.models.pairwise import LennardJones
from arrayff.models.snap import SNAP
from arrayff.models.tersoff import Tersoff
from arrayff.models.uf import UF3, design_matrix, ridge_fit
from arrayff.models.uf.fit import template as uf3_template
from arrayff.models.vashishta import Vashishta
from arrayff.neighbors.cache import NeighborCache

HAS_LAMMPS = shutil.which("lmp_serial") is not None


def _water_dimer() -> Atoms:
    w1 = molecule("H2O")
    w2 = molecule("H2O")
    w2.translate([2.9, 0.2, -0.1])
    atoms = w1 + w2
    atoms.set_cell([14.0, 14.0, 14.0])
    atoms.set_pbc(True)
    return atoms


def _fd_param_grad(loss_fn, param, index, eps: float = 1e-5) -> float:
    import torch

    with torch.no_grad():
        orig = float(param.data[index].item())
        param.data[index] = orig + eps
    lp = float(loss_fn().detach().item())
    with torch.no_grad():
        param.data[index] = orig - eps
    lm = float(loss_fn().detach().item())
    with torch.no_grad():
        param.data[index] = orig
    return (lp - lm) / (2.0 * eps)


def test_reaxff_torch_frozen_parameter_gradients_and_multi_z_map():
    pytest.importorskip("torch")
    from arrayff import TorchModel
    from arrayff.models.reaxff import ReaxFF
    from arrayff.models.reaxff._torch import ReaxFFTorch

    atoms = _water_dimer()
    mod = ReaxFFTorch("ffield.reax.cho", species=[1, 8])
    assert mod.charge_response == "frozen"

    # 1. Force loss gradient wrt atom chi/eta/gamma via both analytic & autodiff
    def _force_loss_ad():
        f = mod.forces_tensor(atoms, method="autodiff")
        return (f * f).sum()

    def _force_loss_an():
        f = mod.forces_tensor(atoms, method="analytic")
        return (f * f).sum()

    for label, fn in [
        ("autodiff", _force_loss_ad),
        ("analytic", _force_loss_an),
    ]:
        mod.zero_grad()
        loss = fn()
        loss.backward()
        atom_grad = mod.ffield_params["atom"].grad
        assert atom_grad is not None
        # Check chi (col 13), eta (col 14), gamma (col 15) on O (slot 1)
        from arrayff.models.reaxff._torch import _ATOM_TRAINED

        for name in ("chi", "eta", "gamma"):
            col = _ATOM_TRAINED.index(name)
            g_auto = float(atom_grad[1, col].detach().item())
            g_fd = _fd_param_grad(fn, mod.ffield_params["atom"], (1, col), 1e-5)
            assert abs(g_auto) > 1e-4, f"{label} zero grad on {name}"
            assert g_auto == pytest.approx(g_fd, rel=2e-3, abs=1e-4)

    # 2. TorchModel charges output carries parameter gradients
    tm = TorchModel("reaxff", ffield="ffield.reax.cho", species=[1, 8])
    tm.zero_grad()
    out = tm(atoms, forces=True, charges=True)
    assert out["charges"].requires_grad
    q_loss = (out["charges"] ** 2).sum()
    q_loss.backward()
    reax = tm.component("reaxff")
    assert reax.ffield_params["atom"].grad is not None
    assert float(reax.ffield_params["atom"].grad.abs().max().item()) > 1e-3

    # 3. Multi-Z mapped to same ReaxFF symbol (e.g. "Cu" -> Au alongside Cu)
    cu_au = Atoms("CuAu", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    emap = {"Cu": 79}
    ref = ReaxFF("CuCHO.ff", element_map=emap, backend="numpy")
    m_map = ReaxFFTorch("CuCHO.ff", species=[29, 79], element_map=emap)
    r_ref = ref.evaluate(cu_au, properties=("energy", "forces"))
    r_mod = m_map.evaluate(cu_au, properties=("energy", "forces"))
    assert r_mod["energy"] == pytest.approx(r_ref["energy"], abs=1e-11)
    np.testing.assert_allclose(r_mod["forces"], r_ref["forces"], atol=1e-11)


@pytest.mark.parametrize("solver_method", ["dense", "cg", "minres"])
def test_qeq_and_eem_torch_frozen_parameter_gradients(solver_method):
    pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import EEMTorch, QEqTorch

    atoms = _water_dimer()
    for cls, kw in [
        (
            QEqTorch,
            {
                "chi": {1: 4.5, 8: 8.5},
                "J": {1: 12.0, 8: 10.0},
                "kernel": "gaussian",
                "solver": "ewald",
                "ke": 14.399645,
                "pme_threshold": 512,
                "pme_grid_spacing": None,
            },
        ),
        (
            EEMTorch,
            {
                "chi": {1: 4.5, 8: 8.5},
                "eta": {1: 6.0, 8: 5.0},
                "kernel": "gaussian",
                "solver": "ewald",
                "pme_threshold": 512,
            },
        ),
    ]:
        mod = cls([1, 8], solver_method=solver_method, **kw)
        assert mod.charge_response == "frozen"

        def _f_loss(m=mod):
            f = m.forces_tensor(atoms, method="autodiff")
            return (f * f).sum()

        mod.zero_grad()
        loss = _f_loss()
        loss.backward()
        assert mod.chi_param.grad is not None
        assert mod.raw_hardness.grad is not None
        g_chi_ad = float(mod.chi_param.grad[1].detach().item())
        g_chi_fd = _fd_param_grad(_f_loss, mod.chi_param, (1,), eps=1e-5)
        assert abs(g_chi_ad) > 1e-4
        assert g_chi_ad == pytest.approx(g_chi_fd, rel=2e-3, abs=1e-4)

        g_h_ad = float(mod.raw_hardness.grad[1].detach().item())
        g_h_fd = _fd_param_grad(_f_loss, mod.raw_hardness, (1,), eps=1e-5)
        assert abs(g_h_ad) > 1e-4
        assert g_h_ad == pytest.approx(g_h_fd, rel=2e-3, abs=1e-4)

        # Ensure position forces still match analytic frozen forces
        f_ad = mod.forces_tensor(atoms, method="autodiff").detach().numpy()
        f_an = mod.forces_tensor(atoms, method="analytic").detach().numpy()
        np.testing.assert_allclose(f_ad, f_an, atol=1e-8)


def test_pqeq_torch_element_map_and_skip_implicit_in_eval(monkeypatch):
    torch = pytest.importorskip("torch")
    from arrayff import TorchModel
    from arrayff.models.electrostatics.pqeq import PQEq
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = molecule("H2O")
    emap = {8: 1, 1: 8}
    ref = PQEq(element_map=emap, backend="numpy")
    mod = PQEqTorch([1, 8], element_map=emap)
    r_ref = ref.evaluate(atoms, properties=("energy", "charges"))
    r_mod = mod.evaluate(atoms, properties=("energy", "charges"))
    assert r_mod["energy"] == pytest.approx(r_ref["energy"], abs=1e-11)
    np.testing.assert_allclose(r_mod["charges"], r_ref["charges"], atol=1e-10)

    # Verify _implicit_state is skipped in eval() and under TorchModel no_grad()
    calls = 0
    orig = PQEqTorch._implicit_state

    def counted(self, system, nbrs, params):
        nonlocal calls
        calls += 1
        return orig(self, system, nbrs, params)

    monkeypatch.setattr(PQEqTorch, "_implicit_state", counted)

    tm = TorchModel("pqeq", species=[1, 8])
    tm.eval()
    _ = tm(atoms, forces=True)
    assert calls == 0

    # Even if training=True, TorchModel under torch.no_grad() skips implicit!
    tm.train()
    with torch.no_grad():
        _ = tm(atoms, forces=True)
    assert calls == 0

    # In training mode with grad enabled, implicit runs
    _ = tm(atoms, forces=True)
    assert calls == 1


def test_vashishta_3b_only_when_2b_empty():
    # SiO.1990.vashishta has Si-O 3B r0 = 2.60 A; construct custom parameters
    # with rc < r < r0 so 2B has zero active pairs while 3B is active!
    from arrayff.io.vashishta import (
        VashishtaEntry,
        VashishtaParameters,
        read_vashishta,
    )

    base = read_vashishta(resolve_potential("SiO.1990.vashishta", "vashishta"))
    shrunk = {}
    for k, e in base.entries.items():
        # Set 2B rc = 1.2 < r = 1.65 < r0 = 2.6
        shrunk[k] = VashishtaEntry(**{**e.__dict__, "rc": 1.2})
    params = VashishtaParameters(entries=shrunk, elements=base.elements)
    model = Vashishta(params, backend="numpy")
    atoms = Atoms(
        "OSiO",
        positions=[[0.0, 0.0, 0.0], [1.65, 0.0, 0.0], [2.4, 1.45, 0.0]],
    )
    r_an = model.evaluate(atoms, properties=("energy", "forces"))
    r_fd = model.evaluate(
        atoms, properties=("forces",), method="finite-difference"
    )
    assert abs(r_an["energy"]) > 1e-3
    np.testing.assert_allclose(r_an["forces"], r_fd["forces"], atol=1e-6)
    if is_available("autograd"):
        r_ad = model.evaluate(
            atoms, properties=("energy", "forces"), method="autodiff"
        )
        assert r_an["energy"] == pytest.approx(r_ad["energy"], abs=1e-12)
        np.testing.assert_allclose(r_an["forces"], r_ad["forces"], atol=1e-11)


def test_emt_explicit_cutoff_invariant_to_skin():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    atoms.rattle(stdev=0.05, seed=3)
    m0 = EMT(cutoff=4.0, skin=0.0, backend="numpy")
    m1 = EMT(cutoff=4.0, skin=1.2, backend="numpy")
    r0 = m0.evaluate(atoms, properties=("energy", "forces", "stress"))
    r1 = m1.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert r0["energy"] == pytest.approx(r1["energy"], abs=1e-12)
    np.testing.assert_allclose(r0["forces"], r1["forces"], atol=1e-12)
    np.testing.assert_allclose(r0["stress"], r1["stress"], atol=1e-12)


def test_tersoff_torch_sparse_sicge_file():
    pytest.importorskip("torch")
    from arrayff.models.tersoff._torch import TersoffTorch

    emap = {"Si(D)": "Si"}
    ref = Tersoff("SiCGe.tersoff", element_map=emap, backend="numpy")
    mod = TersoffTorch("SiCGe.tersoff", element_map=emap)
    sic = bulk("SiC", "zincblende", a=4.36, cubic=True)
    sic.rattle(stdev=0.04, seed=2)

    r_ref = ref.evaluate(sic, properties=("energy", "forces"))
    r_mod = mod.evaluate(sic, properties=("energy", "forces"))
    assert r_mod["energy"] == pytest.approx(r_ref["energy"], abs=1e-11)
    np.testing.assert_allclose(r_mod["forces"], r_ref["forces"], atol=1e-11)

    # Export preserves the sparse 17-entry file
    exported = mod.as_parameters()
    assert len(exported.entries) == 17
    r_exp = mod.as_potential().evaluate(sic, properties=("energy", "forces"))
    assert r_exp["energy"] == pytest.approx(r_ref["energy"], abs=1e-11)

    # Undefined Ge-C combination still raises KeyError
    gec = Atoms("GeC", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    with pytest.raises(KeyError, match="Missing Tersoff entry"):
        mod.evaluate(gec)


def test_uf3_fit_with_torch_module_and_nonperiodic_stresses():
    pytest.importorskip("torch")
    from arrayff.models.uf._torch import UF3Torch

    params = uf3_template(
        ["Cu"],
        r_min=1.5,
        r_cut=4.0,
        n_intervals=4,
        r_cut_3b=3.2,
        n_intervals_3b=3,
    )
    mod = UF3Torch(params)
    c1 = Atoms("Cu3", positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 2.1, 0]])
    c2 = Atoms("Cu3", positions=[[0, 0, 0], [2.7, 0, 0], [1.3, 2.2, 0]])
    dm = design_matrix(mod, [c1, c2], forces=True, stress=True)
    assert dm.stress is None
    fitted = ridge_fit(
        mod,
        [c1, c2],
        energies=[-3.0, -2.8],
        forces=[np.zeros((3, 3)), np.zeros((3, 3))],
        stresses=[np.zeros((3, 3)), np.zeros((3, 3))],
    )
    assert isinstance(fitted, UF3Torch)
    assert np.isfinite(fitted.energy(c1))
    assert isinstance(fitted.as_potential(), UF3)


def test_external_ase_reset_and_nequip_inference():
    torch = pytest.importorskip("torch")
    from arrayff.models.external.nequip import NequIP, atoms_to_atomic_data

    # 1. ExternalASEPotential resets stale properties when geometry changes
    class _StaleCalc(Calculator):
        implemented_properties = ("energy", "forces")  # type: ignore[assignment]

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=()
        ):
            super().calculate(atoms, properties, system_changes)
            val = float(atoms.positions[0, 0])
            if "energy" in properties:
                self.results["energy"] = val
            if "forces" in properties:
                self.results["forces"] = np.full((len(atoms), 3), val)

    ext = ExternalASEPotential(_StaleCalc())
    a1 = Atoms("H2", positions=[[1.0, 0, 0], [2.0, 0, 0]])
    a2 = Atoms("H2", positions=[[5.0, 0, 0], [6.0, 0, 0]])
    r1 = ext.evaluate(a1, properties=("energy", "forces"))
    assert r1["forces"][0, 0] == pytest.approx(1.0)
    # Request only energy on moved structure -> must reset old forces!
    r2_e = ext.evaluate(a2, properties=("energy",))
    assert r2_e["energy"] == pytest.approx(5.0)
    # Subsequent forces request on a2 must recompute (5.0), not stale 1.0!
    r2_f = ext.evaluate(a2, properties=("forces",))
    assert r2_f["forces"][0, 0] == pytest.approx(5.0)

    # 2. NequIP: type_names inference, skin>0 filtering, ScopeError on energies
    class _ToyNequIP(torch.nn.Module):
        type_names = ("O", "H")
        r_max = 2.0

        def forward(self, data):
            pos = data["pos"]
            idx = data["edge_index"]
            diff = pos[idx[1]] - pos[idx[0]]
            e = (diff * diff).sum().reshape(1)
            return {"total_energy": e}

    nq = NequIP(_ToyNequIP(), skin=1.0)
    assert nq.type_map == {8: 0, 1: 1}
    # Pair distance 2.5 is within r_max + skin (3.0) but > r_max (2.0)
    far = Atoms("OH", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    data, _, _ = atoms_to_atomic_data(
        [far],
        r_max=2.0,
        type_map=nq.type_map,
        dtype=torch.float64,
        device=torch.device("cpu"),
        cache=NeighborCache(1.0),
    )
    assert data["edge_index"].shape[1] == 0
    with pytest.raises(ScopeError, match="energies"):
        nq.evaluate(far, properties=("energy", "energies"))


def test_registry_aliases_torch_model_and_pairwise_validation(tmp_path):
    pytest.importorskip("torch")
    from arrayff import TorchModel
    from arrayff.models.pairwise._torch import MorseTorch

    # Alias routing in build_potential, TorchModel, component(), export_targets
    pot = build_potential(
        "lj+dftd3",
        **{
            "lennard-jones": {"sigma": 3.0, "epsilon": 0.1, "cutoff": 8.0},
            "d3": {"functional": "pbe"},
        },
    )
    assert isinstance(pot, CompositePotential)
    assert pot.capabilities.batched is False

    with pytest.raises(TypeError, match="duplicate options"):
        build_potential(
            "lj+dftd3",
            d3={"functional": "pbe"},
            dftd3={"functional": "pbe"},
        )

    tm = TorchModel(
        "buck+coul",
        species=[1, 8],
        buckingham={
            "initial": {
                1: {"A": 100.0, "rho": 0.3, "C": 1.0},
                8: {"A": 200.0, "rho": 0.3, "C": 2.0},
            }
        },
        coulomb={"charges": {1: 0.4, 8: -0.8}},
    )
    assert tm.component("buckingham") is tm.component("buck")
    assert tm.component("coulomb") is tm.component("coul")

    targets = export_targets(
        tm,
        {
            "buckingham": tmp_path / "b.json",
            "coulomb": tmp_path / "c.json",
        },
    )
    assert len(targets) == 2
    with pytest.raises(ValueError, match="duplicate export targets"):
        export_targets(
            tm,
            {"buck": tmp_path / "a.json", "buckingham": tmp_path / "b.json"},
        )

    # np.bool_ flags in TorchModel.forward
    atoms = molecule("H2O")
    out = tm(
        atoms,
        forces=np.bool_(True),
        stress=np.bool_(False),
        charges=np.bool_(True),
    )
    assert "forces" in out and "charges" in out and "stress" not in out

    # TorchPotential.forces_tensor with isolated single atom (unused positions)
    lj_t = TorchModel("lj", species=[18]).component("lj")
    single = Atoms("Ar", positions=[[0.0, 0.0, 0.0]])
    f_single = lj_t.forces_tensor(single, method="autodiff")
    assert f_single.shape == (1, 3)
    assert float(f_single.abs().max().item()) == 0.0

    # PairwiseTorch rejects non-positive initial parameters
    with pytest.raises(ValueError, match="must be positive"):
        MorseTorch([29], initial={29: {"depth": -0.5, "a": 1.5, "r0": 2.5}})


@pytest.mark.parametrize(
    "method", ["analytic", "autodiff", "auto", "finite-difference"]
)
def test_evaluator_returns_only_requested_keys(method):
    if method == "autodiff":
        pytest.importorskip("autograd")
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    atoms.rattle(stdev=0.05, seed=5)
    model = LennardJones(sigma=3.4, epsilon=0.01, cutoff=8.0, backend="numpy")
    for props in [("forces",), ("stress",), ("forces", "stress")]:
        res = model.evaluate(atoms, properties=props, method=method)
        assert set(res.keys()) == set(props), (method, props, set(res.keys()))


@pytest.mark.skipif(not HAS_LAMMPS, reason="lmp_serial not found")
def test_tersoff_zbl_and_snap_rmin0_match_lammps():
    # 1. Tersoff/ZBL short range r=0.30 A matches lmp_serial to <1e-10
    p_zbl = resolve_potential("SiC.tersoff.zbl", "tersoff")
    sic = Atoms("SiC", positions=[[5.0, 5.0, 5.0], [5.3, 5.0, 5.0]])
    with tempfile.TemporaryDirectory() as tmp:
        inp = pathlib.Path(tmp) / "in.lmp"
        inp.write_text(
            f"units metal\natom_style atomic\nboundary f f f\n"
            f"region box block 0 20 0 20 0 20\ncreate_box 2 box\n"
            f"create_atoms 1 single 5.0 5.0 5.0\n"
            f"create_atoms 2 single 5.3 5.0 5.0\n"
            f"mass 1 28.0855\nmass 2 12.011\n"
            f"pair_style tersoff/zbl\npair_coeff * * {p_zbl} Si C\n"
            f"thermo_style custom step pe fmax\n"
            f"thermo_modify format float %.16g\nrun 0\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["lmp_serial", "-in", str(inp), "-log", "none"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = res.stdout.splitlines()
        idx = next(i for i, ln in enumerate(lines) if "PotEng" in ln)
        lmp_e, lmp_fmax = (float(x) for x in lines[idx + 1].split()[1:3])

    r_zbl = Tersoff("SiC.tersoff.zbl", backend="numpy").evaluate(
        sic, properties=("energy", "forces")
    )
    assert r_zbl["energy"] == pytest.approx(lmp_e, abs=1e-10)
    assert float(np.max(np.abs(r_zbl["forces"]))) == pytest.approx(
        lmp_fmax, abs=1e-9
    )

    # 2. SNAP r < rmin0 matches lmp_serial to <1e-10
    p_coeff = resolve_potential("Ta06A.snapcoeff", "snap")
    p_param = resolve_potential("Ta06A.snapparam", "snap")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        lines = [
            ln
            for ln in p_param.read_text(encoding="utf-8").splitlines()
            if not ln.strip().startswith("rmin0")
        ]
        lines.append("rmin0 1.5")
        sp = tmp_dir / "test.snapparam"
        sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        m_snap = SNAP(p_coeff, sp, backend="numpy")
        for r_val in (1.0, 1.49):
            dump_f = tmp_dir / f"d_{r_val}.txt"
            inp = tmp_dir / f"in_{r_val}.lmp"
            inp.write_text(
                f"units metal\natom_style atomic\nboundary f f f\n"
                f"region box block 0 20 0 20 0 20\ncreate_box 1 box\n"
                f"create_atoms 1 single 5.0 5.0 5.0\n"
                f"create_atoms 1 single {5.0 + r_val} 5.0 5.0\n"
                f"mass 1 180.9479\npair_style snap\n"
                f"pair_coeff * * {p_coeff} {sp} Ta\n"
                f"thermo_style custom step pe\n"
                f"thermo_modify format float %.16g\n"
                f"dump 1 all custom 1 {dump_f} id fx\n"
                f"dump_modify 1 sort id format float %.16g\nrun 0\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                ["lmp_serial", "-in", str(inp), "-log", "none"],
                capture_output=True,
                text=True,
                check=True,
            )
            out_lines = res.stdout.splitlines()
            idx = next(i for i, ln in enumerate(out_lines) if "PotEng" in ln)
            lmp_pe = float(out_lines[idx + 1].split()[1])
            lmp_fx = float(
                dump_f.read_text(encoding="utf-8").splitlines()[-2].split()[1]
            )
            at = Atoms(
                "Ta2", positions=[[5.0, 5.0, 5.0], [5.0 + r_val, 5.0, 5.0]]
            )
            ra = m_snap.evaluate(at, properties=("energy", "forces"))
            assert ra["energy"] == pytest.approx(lmp_pe, abs=1e-10)
            assert ra["forces"][0, 0] == pytest.approx(lmp_fx, abs=1e-10)
            if is_available("autograd"):
                rad = m_snap.evaluate(
                    at, properties=("energy", "forces"), method="autodiff"
                )
                np.testing.assert_allclose(
                    ra["forces"], rad["forces"], atol=1e-10
                )
