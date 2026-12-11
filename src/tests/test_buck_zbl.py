"""Tests for Buckingham and ZBL pair potentials."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.io import write

from arrayff import TorchModel, build_potential
from arrayff.io.export import export, read_parameters_json
from arrayff.models import Buckingham, ZBL
from arrayff.models.pairwise._torch import BuckinghamTorch, ZBLTorch

HAS_LMP = shutil.which("lmp_serial") is not None


def _fd_forces(pot, atoms: Atoms, h: float = 1e-5) -> np.ndarray:
    forces = np.zeros((len(atoms), 3))
    base = atoms.get_positions()
    for i in range(len(atoms)):
        for axis in range(3):
            for sign in (1.0, -1.0):
                trial = atoms.copy()
                pos = base.copy()
                pos[i, axis] += sign * h
                trial.set_positions(pos)
                e = float(pot.energy(trial))
                forces[i, axis] -= sign * e / (2.0 * h)
    return forces


def _fd_stress(pot, atoms: Atoms, h: float = 1e-5) -> np.ndarray:
    cell0 = atoms.get_cell().array.copy()
    pos0 = atoms.get_positions().copy()
    vol = abs(np.linalg.det(cell0))
    stress = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            vals = []
            for sign in (1.0, -1.0):
                eps = np.eye(3)
                if a == b:
                    eps[a, a] += sign * h
                else:
                    eps[a, b] += 0.5 * sign * h
                    eps[b, a] += 0.5 * sign * h
                trial = atoms.copy()
                trial.set_cell(cell0 @ eps.T, scale_atoms=False)
                trial.set_positions(pos0 @ eps.T)
                vals.append(float(pot.energy(trial)))
            s = (vals[0] - vals[1]) / (2.0 * h * vol)
            stress[a, b] = stress[b, a] = s
    return stress


def _run_lammps_pair(
    atoms: Atoms, pair_style: str, pair_coeffs: list[str], specorder: list[str]
) -> tuple[float, np.ndarray]:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        data_path = pathlib.Path(tmp) / "data.lmp"
        write(
            data_path,
            atoms,
            format="lammps-data",
            specorder=specorder,
            masses=True,
        )
        in_path = pathlib.Path(tmp) / "in.lmp"
        coeffs = "\n".join(pair_coeffs)
        in_path.write_text(
            f"""
units metal
atom_style atomic
boundary p p p
read_data data.lmp
pair_style {pair_style}
{coeffs}
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 dump.txt id fx fy fz
dump_modify d format float %.15g sort id
run 0
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["lmp_serial", "-in", str(in_path)],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
        pe = None
        lines = res.stdout.splitlines()
        for idx, line in enumerate(lines):
            if "Step" in line and "PotEng" in line:
                pe = float(lines[idx + 1].split()[1])
                break
        assert pe is not None
        dlines = (pathlib.Path(tmp) / "dump.txt").read_text().splitlines()
        start = dlines.index("ITEM: ATOMS id fx fy fz") + 1
        forces = np.array(
            [[float(x) for x in dlines[start + i].split()[1:4]]
             for i in range(len(atoms))]
        )
        return pe, forces


def _rattled_nacl() -> Atoms:
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    rng = np.random.default_rng(7)
    atoms.positions += rng.normal(scale=0.08, size=atoms.positions.shape)
    return atoms


def _dense_sic() -> Atoms:
    atoms = bulk("SiC", "zincblende", a=2.5, cubic=True)
    rng = np.random.default_rng(11)
    atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
    return atoms


def test_buckingham_forces_stress_fd() -> None:
    atoms = _rattled_nacl()
    pairs = {
        (11, 11): (424.0, 0.318, 1.05),
        (11, 17): (1250.0, 0.321, 7.0),
        (17, 17): (3480.0, 0.324, 72.5),
    }
    pot = Buckingham(pairs=pairs, cutoff=6.5, backend="numpy")
    res = pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert np.allclose(res["forces"], _fd_forces(pot, atoms), atol=1e-6)
    assert np.allclose(res["stress"], _fd_stress(pot, atoms), atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_buckingham_backends(backend: str) -> None:
    atoms = _rattled_nacl()
    kwargs = dict(
        A={11: 424.0, 17: 3480.0},
        rho={11: 0.318, 17: 0.324},
        C={11: 1.05, 17: 72.5},
        cutoff=6.0,
        shift=True,
    )
    ref = Buckingham(**kwargs, backend="numpy")
    pot = build_potential("buck", **kwargs, backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
def test_buckingham_matches_lammps() -> None:
    atoms = _rattled_nacl()
    pairs = {
        (11, 11): (424.0, 0.318, 1.05),
        (11, 17): (1250.0, 0.321, 7.0),
        (17, 17): (3480.0, 0.324, 72.5),
    }
    pot = Buckingham(pairs=pairs, cutoff=6.5, shift=False, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    e_lmp, f_lmp = _run_lammps_pair(
        atoms,
        "buck 6.5",
        [
            "pair_coeff 1 1 424.0 0.318 1.05",
            "pair_coeff 1 2 1250.0 0.321 7.0",
            "pair_coeff 2 2 3480.0 0.324 72.5",
        ],
        ["Na", "Cl"],
    )
    assert np.isclose(float(e), e_lmp, atol=1e-8, rtol=1e-8)
    assert np.allclose(f, f_lmp, atol=1e-8)


def test_buckingham_torch_gradients_and_export(tmp_path: pathlib.Path) -> None:
    atoms = _rattled_nacl()
    init = {
        11: {"A": 424.0, "rho": 0.318, "C": 1.05},
        17: {"A": 3480.0, "rho": 0.324, "C": 72.5},
    }
    mod = BuckinghamTorch([11, 17], initial=init, cutoff=6.0)
    out = mod.energy_tensor(atoms)
    out.backward()
    for name, param in mod.raw.items():
        assert param.grad is not None
        grad = param.grad.detach().clone()
        eps = 1e-6
        fd = torch.zeros_like(grad)
        for i in range(len(param)):
            with torch.no_grad():
                orig = float(param[i].item())
                param[i] = orig + eps
                ep = float(mod.energy_tensor(atoms).detach().item())
                param[i] = orig - eps
                em = float(mod.energy_tensor(atoms).detach().item())
                param[i] = orig
                fd[i] = (ep - em) / (2.0 * eps)
        assert torch.allclose(grad, fd, atol=1e-5, rtol=1e-4)

    out_file = tmp_path / "buck.json"
    export(mod, out_file)
    data = read_parameters_json(out_file)
    assert data["model"] == "buck"
    reloaded = Buckingham(
        A=data["A"], rho=data["rho"], C=data["C"], cutoff=data["cutoff"],
        backend="numpy",
    )
    assert np.isclose(
        float(reloaded.energy(atoms)),
        float(mod.energy_tensor(atoms).detach().item()),
        atol=1e-10,
    )


def test_zbl_forces_stress_fd() -> None:
    atoms = _dense_sic()
    pot = ZBL(inner=1.0, cutoff=2.2, backend="numpy")
    res = pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert np.allclose(res["forces"], _fd_forces(pot, atoms), atol=1e-5)
    assert np.allclose(res["stress"], _fd_stress(pot, atoms), atol=1e-5)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_zbl_backends(backend: str) -> None:
    atoms = _dense_sic()
    ref = ZBL(inner=1.0, cutoff=2.2, backend="numpy")
    pot = build_potential("zbl", inner=1.0, cutoff=2.2, backend=backend)
    e_ref, f_ref = ref.energy_and_forces(atoms)
    e, f = pot.energy_and_forces(atoms)
    tol = 1e-4 if backend == "jax" else 1e-10
    assert np.allclose(e, e_ref, atol=tol)
    assert np.allclose(f, f_ref, atol=tol)


@pytest.mark.skipif(not HAS_LMP, reason="lmp_serial not installed")
def test_zbl_matches_lammps() -> None:
    atoms = _dense_sic()
    pot = ZBL(inner=1.0, cutoff=2.2, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    e_lmp, f_lmp = _run_lammps_pair(
        atoms,
        "zbl 1.0 2.2",
        [
            "pair_coeff 1 1 14.0 14.0",
            "pair_coeff 1 2 14.0 6.0",
            "pair_coeff 2 2 6.0 6.0",
        ],
        ["Si", "C"],
    )
    assert np.isclose(float(e), e_lmp, atol=1e-8, rtol=1e-8)
    assert np.allclose(f, f_lmp, atol=1e-8)


def test_zbl_torch_gradients_and_composite(tmp_path: pathlib.Path) -> None:
    atoms = _dense_sic()
    mod = ZBLTorch([6, 14], inner=1.0, cutoff=2.2)
    e = mod.energy_tensor(atoms)
    e.backward()
    assert mod.raw_z.grad is not None
    grad = mod.raw_z.grad.detach().clone()
    eps = 1e-6
    fd = torch.zeros_like(grad)
    for i in range(len(mod.raw_z)):
        with torch.no_grad():
            orig = float(mod.raw_z[i].item())
            mod.raw_z[i] = orig + eps
            ep = float(mod.energy_tensor(atoms).detach().item())
            mod.raw_z[i] = orig - eps
            em = float(mod.energy_tensor(atoms).detach().item())
            mod.raw_z[i] = orig
            fd[i] = (ep - em) / (2.0 * eps)
    assert torch.allclose(grad, fd, atol=1e-5, rtol=1e-4)

    out_file = tmp_path / "zbl.json"
    export(mod, out_file)
    data = read_parameters_json(out_file)
    assert data["model"] == "zbl"

    # Composite lj+zbl through TorchModel
    comp = TorchModel(
        "lj+zbl",
        species=[6, 14],
        zbl={"inner": 1.0, "cutoff": 2.2},
    )
    out = comp([atoms])
    assert out["energy"].shape == (1,)
    assert out["forces"].shape == (len(atoms), 3)
