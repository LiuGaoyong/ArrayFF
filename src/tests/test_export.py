"""``arrayff.io.export``: every format writes a file that reads back."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.data import data_dir, resolve_potential
from arrayff.io.export import export, read_parameters_json

torch = pytest.importorskip("torch")

TESTS = pathlib.Path(__file__).parent
FFIELD = resolve_potential("ffield.reax.cho", "reaxff")
NBMO = TESTS / "data" / "uf3" / "NbMo_test.uf3"
MEAM_DIR = data_dir("meam")


def _nudge(module) -> None:
    """Move every trainable parameter so the export is not the input."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        # nn.Module.parameters explicitly: UF3 shadows it with an attribute.
        for parameter in torch.nn.Module.parameters(module):
            if parameter.requires_grad:
                noise = torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
                parameter.add_(1e-3 * noise * parameter.abs().clamp(min=1.0))


def _water() -> Atoms:
    atoms = Atoms(
        "OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]
    )
    atoms.rattle(0.02, seed=3)
    return atoms


def test_reaxff_export(tmp_path):
    from arrayff.models.reaxff import ReaxFF
    from arrayff.models.reaxff._torch import ReaxFFTorch

    module = ReaxFFTorch(FFIELD, [1, 6, 8])
    _nudge(module)
    (path,) = export(module, tmp_path / "trained.ffield")
    atoms = _water()
    atoms.cell = [20.0] * 3
    atoms.pbc = True
    assert ReaxFF(path).energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


def test_meam_export(tmp_path):
    if not (MEAM_DIR / "library.meam").exists():
        pytest.skip("MEAM library is not installed")
    from arrayff.models.meam.meam import MEAM
    from arrayff.models.meam._torch import MEAMTorch

    module = MEAMTorch(
        str(MEAM_DIR / "library.meam"), str(MEAM_DIR / "Cu.meam"), ("Cu",)
    )
    _nudge(module)
    library, params = export(module, tmp_path / "trained.meam")
    assert params.name == "trained.params.meam"
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=4)
    exported = MEAM(str(library), str(params), ("Cu",))
    assert exported.energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


@pytest.mark.parametrize("suffix", [".uf3", ".json"])
def test_uf3_export(tmp_path, suffix):
    from arrayff.models.uf._torch import UF3Torch
    from arrayff.models.uf.uf3 import UF3

    module = UF3Torch(NBMO)
    _nudge(module)
    (path,) = export(module, tmp_path / f"trained{suffix}")
    atoms = bulk("Nb", "bcc", a=3.3, cubic=True).repeat(2)
    atoms.numbers[::2] = 42
    atoms.rattle(0.05, seed=5)
    assert UF3(path).energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


def test_lj_export(tmp_path):
    from arrayff.models.pairwise._torch import LJTorch
    from arrayff.models.pairwise.lj import LennardJones

    module = LJTorch([18])
    _nudge(module)
    (path,) = export(module, tmp_path / "lj.json")
    data = read_parameters_json(path)
    assert data["model"] == "lj" and data["form"] == "kim"
    # One element: the per element cutoff is the global one.
    rebuilt = LennardJones(
        sigma=data["sigma"],
        epsilon=data["epsilon"],
        cutoff=data["cutoff"][18],
        shift=data["shift"],
    )
    atoms = bulk("Ar", "fcc", a=5.3).repeat(2)
    atoms.rattle(0.05, seed=6)
    assert rebuilt.energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


def test_morse_export(tmp_path):
    from arrayff.models.pairwise._torch import MorseTorch
    from arrayff.models.pairwise.morse import Morse

    module = MorseTorch(
        [29], {29: {"r0": 2.5, "depth": 0.3, "a": 1.4}}, cutoff=6.0
    )
    _nudge(module)
    (path,) = export(module, tmp_path / "morse.json")
    data = read_parameters_json(path)
    rebuilt = Morse(
        r0=data["r0"], depth=data["depth"], a=data["a"], cutoff=data["cutoff"]
    )
    atoms = bulk("Cu", "fcc", a=3.6).repeat(2)
    atoms.rattle(0.05, seed=7)
    assert rebuilt.energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


def test_lj93_export(tmp_path):
    from arrayff.models.pairwise._torch import LJ93Torch
    from arrayff.models.pairwise.lj93 import LennardJones93

    module = LJ93Torch([29], {29: {"r0": 2.5, "depth": 0.3}}, cutoff=6.0)
    _nudge(module)
    (path,) = export(module, tmp_path / "lj93.json")
    data = read_parameters_json(path)
    assert data["model"] == "lj93"
    rebuilt = LennardJones93(
        r0=data["r0"], depth=data["depth"], cutoff=data["cutoff"]
    )
    atoms = bulk("Cu", "fcc", a=3.6).repeat(2)
    atoms.rattle(0.05, seed=8)
    assert rebuilt.energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


@pytest.mark.parametrize("kind", ["qeq", "eem"])
def test_charge_model_export(tmp_path, kind):
    from arrayff.models.electrostatics import EEM, QEq
    from arrayff.models.electrostatics._torch import EEMTorch, QEqTorch

    chi, hardness = {1: 4.5, 8: 8.5}, {1: 12.0, 8: 10.0}
    cls, plain, key = {
        "qeq": (QEqTorch, QEq, "J"),
        "eem": (EEMTorch, EEM, "eta"),
    }[kind]
    module = cls([1, 8], chi, hardness)
    _nudge(module)
    (path,) = export(module, tmp_path / f"{kind}.json")
    data = read_parameters_json(path)
    rebuilt = plain(
        data["chi"], data[key], data["shielding"], data["q_total"]
    )
    atoms = _water()
    np.testing.assert_allclose(
        rebuilt.charges(atoms), module.charges(atoms), atol=1e-12
    )


def test_pqeq_export(tmp_path):
    from arrayff.models.electrostatics._torch import PQEqTorch
    from arrayff.models.electrostatics.pqeq import PQEq

    params = dict(
        chi={1: 4.5, 8: 8.5},
        J={1: 12.0, 8: 10.0},
        radius={1: 0.35, 8: 0.30},
        spring={1: 300.0, 8: 400.0},
        charge={1: 1.0, 8: 6.0},
    )
    module = PQEqTorch([1, 8], **params, solver_method="dense")
    _nudge(module)
    (path,) = export(module, tmp_path / "pqeq.json")
    data = read_parameters_json(path)
    rebuilt = PQEq(
        chi=data["chi"],
        J=data["J"],
        radius=data["radius"],
        spring=data["K_s"],
        charge=data["Z"],
        lam=data["lam"],
        q_total=data["q_total"],
        solver_method="dense",
    )
    atoms = _water()
    assert rebuilt.energy(atoms) == pytest.approx(
        module.energy(atoms), rel=1e-12
    )


def test_unknown_suffix_and_composite(tmp_path):
    from arrayff.interfaces.torch import TorchModel

    with pytest.raises(ValueError, match="unknown export format"):
        export(TorchModel("lj", species=[18]), tmp_path / "x.txt")
    both = TorchModel(
        "lj+qeq",
        species=[1, 8],
        qeq={"chi": {1: 4.5, 8: 8.5}, "J": {1: 12.0, 8: 10.0}},
    )
    with pytest.raises(ValueError, match="exactly one trainable"):
        export(both, tmp_path / "x.json")
    (path,) = export(TorchModel("lj", species=[18]), tmp_path / "lj.json")
    assert read_parameters_json(path)["model"] == "lj"
