"""TorchModel: trainable sums of potentials built from a spec."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ase import Atoms  # noqa: E402
from ase.build import bulk  # noqa: E402

from arrayff.engine.evaluator import Capabilities  # noqa: E402
from arrayff.interfaces.torch import TorchModel  # noqa: E402
from arrayff.models import EMT, LennardJones  # noqa: E402
from arrayff.models.electrostatics import QEq  # noqa: E402

CHI = {8: 8.5, 1: 4.5}
J = {8: 10.0, 1: 12.0}


def _water(shift=0.0):
    return Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.96 + shift, 0, 0], [-0.24, 0.93, shift]],
    )


def _ar():
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=1)
    return atoms


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _float(tensor):
    return float(tensor.detach().reshape(-1)[0])


def test_single_component_matches_potential():
    atoms = _ar()
    out = TorchModel("lj", species=[18])(atoms)
    energy, forces = LennardJones().energy_and_forces(atoms)
    assert out["energy"].shape == (1,)
    assert _float(out["energy"]) == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(_numpy(out["forces"]), forces, atol=1e-12)


def test_composite_matches_numpy_composite():
    atoms = _water()
    model = TorchModel("lj+qeq", species=[8, 1], qeq={"chi": CHI, "J": J})
    out = model(atoms)
    reference = LennardJones() + QEq(chi=CHI, J=J)
    energy, forces = reference.energy_and_forces(atoms)
    assert _float(out["energy"]) == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(_numpy(out["forces"]), forces, atol=1e-10)


def test_batch_concatenates_structures():
    structures = [_water(), _water(0.05)]
    model = TorchModel("lj+qeq", species=[8, 1], qeq={"chi": CHI, "J": J})
    out = model(structures)
    assert out["energy"].shape == (2,)
    assert out["forces"].shape == (6, 3)
    for index, atoms in enumerate(structures):
        single = model(atoms)
        assert _float(out["energy"][index]) == pytest.approx(
            _float(single["energy"]), rel=1e-12
        )
        np.testing.assert_allclose(
            _numpy(out["forces"][3 * index : 3 * index + 3]),
            _numpy(single["forces"]),
            atol=1e-12,
        )


def test_force_matching_trains_every_component():
    model = TorchModel("lj+qeq", species=[8, 1], qeq={"chi": CHI, "J": J})
    model.train()
    out = model([_water(), _water(0.05)])
    loss = (out["forces"] ** 2).sum() + out["energy"].sum() ** 2
    loss.backward()
    qeq = model.component("qeq")
    lj = model.component("lj")
    assert float(qeq.chi_param.grad.abs().sum()) > 0.0
    assert float(qeq.raw_hardness.grad.abs().sum()) > 0.0
    assert float(lj.raw_sigma.grad.abs().sum()) > 0.0


def test_frozen_components_have_no_parameters():
    model = TorchModel(
        "lj+qeq",
        species=[8, 1],
        qeq={"chi": CHI, "J": J},
        frozen=["qeq"],
    )
    assert isinstance(model.component("qeq"), QEq)
    assert "qeq" not in model.trainable
    names = {name for name, _ in model.named_parameters()}
    assert names and all(name.startswith("trainable.lj.") for name in names)


def test_autodiff_component_uses_the_shared_positions_leaf():
    atoms = _ar()
    model = TorchModel("lj", species=[18])
    reference = model(atoms)["forces"]
    model.component("lj").capabilities = Capabilities()
    out = model(atoms)
    np.testing.assert_allclose(
        _numpy(out["forces"]), _numpy(reference), atol=1e-12
    )
    assert out["energy"].requires_grad


def test_stress_matches_potential():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.02, seed=2)
    out = TorchModel("emt")(atoms, stress=True)
    np.testing.assert_allclose(
        _numpy(out["stress"][0]), EMT().stress(atoms), atol=1e-10
    )


def test_charges_and_calculator_export():
    atoms = _water()
    model = TorchModel("lj+qeq", species=[8, 1], qeq={"chi": CHI, "J": J})
    out = model(atoms, charges=True)
    np.testing.assert_allclose(
        _numpy(out["charges"]), QEq(chi=CHI, J=J).charges(atoms), atol=1e-12
    )
    atoms.calc = model.to_calculator()
    assert atoms.get_potential_energy() == pytest.approx(
        _float(out["energy"]), rel=1e-12
    )


def test_pairwise_module_exports_trained_parameters():
    atoms = _ar()
    model = TorchModel(
        "morse",
        species=[18],
        morse={"initial": {18: {"r0": 3.8, "depth": 0.01, "a": 1.5}}},
    )
    with torch.no_grad():
        model.component("morse").raw["depth"] += 0.1
    energy = _float(model(atoms, forces=False)["energy"])
    exported = model.to_potential()
    assert exported.energy(atoms) == pytest.approx(energy, rel=1e-12)


def test_eem_module_is_registered():
    model = TorchModel("eem", species=[8, 1], eem={"chi": CHI, "eta": J})
    assert model(_water(), charges=True)["charges"].shape == (3,)


def test_model_follows_dtype():
    model = TorchModel("lj+qeq", species=[8, 1], qeq={"chi": CHI, "J": J})
    model.to(torch.float32)
    out = model(_water())
    assert out["energy"].dtype == torch.float32
    assert out["forces"].dtype == torch.float32


def test_unknown_frozen_component():
    with pytest.raises(ValueError, match="frozen"):
        TorchModel("lj", species=[18], frozen=["qeq"])


def test_torch_model_no_grad_and_isolated_atoms_autodiff():
    """Regressions: TorchModel works under torch.no_grad() even with autodiff
    forces/stress, and isolated / skin-only structures work on PyTorch
    autodiff and keep parameter gradients without RuntimeError.
    """
    from ase import Atoms

    from arrayff.models.emt import EMT
    from arrayff.models.sw import StillingerWeber
    from arrayff.models.tersoff import Tersoff

    # 1. TorchModel under torch.no_grad() on an autodiff component.
    model = TorchModel(
        "morse",
        species=[18],
        morse={"initial": {18: {"r0": 3.8, "depth": 0.01, "a": 1.5}}},
        method="autodiff",
    )
    ar = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    with torch.no_grad():
        out = model(ar, forces=True, stress=True)
    assert out["forces"].shape == (2, 3)
    assert out["stress"].shape == (1, 3, 3)
    assert not out["forces"].requires_grad

    # 2. Isolated single atom (0 edges) & skin-only dimer on PyTorch autodiff.
    iso_cu = Atoms("Cu", positions=[[5.0, 5.0, 5.0]], cell=[20.0] * 3, pbc=True)
    emt = EMT(backend="torch", jit=False)
    res_emt = emt.evaluate(
        iso_cu, properties=("energy", "forces", "stress"), method="autodiff"
    )
    np.testing.assert_allclose(res_emt["forces"], 0.0)
    np.testing.assert_allclose(res_emt["stress"], 0.0)

    # Skin-only Si dimer (distance inside cutoff + skin, outside cutoff) on SW
    # and Tersoff must succeed with method="autodiff" and return 0 forces.
    far_si = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [3.95, 0.0, 0.0]],
        cell=[20.0] * 3,
        pbc=True,
    )
    for pot in (
        StillingerWeber("Si.sw", skin=0.5, backend="torch", jit=False),
        Tersoff("Si.tersoff", skin=1.5, backend="torch", jit=False),
    ):
        res = pot.evaluate(
            far_si,
            properties=("energy", "forces", "stress"),
            method="autodiff",
        )
        assert res["energy"] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(res["forces"], 0.0, atol=1e-12)
        np.testing.assert_allclose(res["stress"], 0.0, atol=1e-12)
