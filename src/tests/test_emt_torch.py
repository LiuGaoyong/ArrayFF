"""Trainable EMT, multi-component export and ``TorchModel(compile=True)``."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase.build import bulk

from arrayff.models.emt.emt import EMT, EMT_PARAMETERS

torch = pytest.importorskip("torch")


def _alloy():
    atoms = bulk("Cu", "fcc", a=3.7, cubic=True).repeat((2, 2, 1))
    atoms.numbers[::3] = 79  # Au
    atoms.rattle(0.05, seed=11)
    return atoms


def _custom_table():
    table = dict(EMT_PARAMETERS)
    table["Cu"] = (-3.40, 2.70, 2.30, 1.70, 2.70, 1.95, 0.0095)
    table["Au"] = (-3.75, 3.02, 2.40, 1.66, 2.85, 2.20, 0.0071)
    return table


# -- custom parameter table ----------------------------------------------------
@pytest.mark.parametrize("asap_cutoff", [False, True])
def test_custom_parameters_match_ase_with_patched_table(
    monkeypatch, asap_cutoff
):
    import ase.calculators.emt as ase_emt

    table = _custom_table()
    monkeypatch.setattr(ase_emt, "parameters", table)
    atoms = _alloy()
    atoms.calc = ase_emt.EMT(asap_cutoff=asap_cutoff)
    model = EMT(parameters=table, asap_cutoff=asap_cutoff)
    result = model.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert result["energy"] == pytest.approx(
        atoms.get_potential_energy(), abs=1e-11
    )
    np.testing.assert_allclose(result["forces"], atoms.get_forces(), atol=1e-11)
    np.testing.assert_allclose(
        result["stress"], atoms.get_stress(voigt=False), atol=1e-11
    )


def test_parameter_rows_by_number_or_name():
    names = ("E0", "s0", "V0", "eta2", "kappa", "lambda", "n0")
    by_name = {29: dict(zip(names, EMT_PARAMETERS["Cu"], strict=True))}
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    # One element table: the cutoff follows its s0 (as in ASE with a
    # one-element module table), so compare with that table.
    assert EMT(parameters=by_name).energy(atoms) == pytest.approx(
        EMT(parameters={"Cu": EMT_PARAMETERS["Cu"]}).energy(atoms), rel=1e-14
    )
    with pytest.raises(ValueError, match="7 values"):
        EMT(parameters={"Cu": (1.0, 2.0)})
    with pytest.raises(NotImplementedError, match="Au"):
        EMT(parameters={"Cu": EMT_PARAMETERS["Cu"]}).energy(_alloy())


# -- EMTTorch ------------------------------------------------------------------
def test_emt_torch_starts_at_the_table_and_copies_it():
    from arrayff.models.emt._torch import EMTTorch

    table = _custom_table()
    module = EMTTorch(species=[29, 79], parameters=table)
    atoms = _alloy()
    assert module.energy(atoms) == pytest.approx(
        EMT(parameters=table).energy(atoms), rel=1e-12
    )
    with torch.no_grad():
        module.raw["V0"].add_(0.1)
    assert table["Cu"] == _custom_table()["Cu"]
    assert len(list(module.parameters())) == 7


def test_emt_torch_loads_state_dict_without_parameters():
    """Checkpoints from before EMTTorch had parameters still load."""
    from arrayff.models.emt._torch import EMTTorch

    module = EMTTorch(species=[29, 79])
    state = {
        k: v for k, v in module.state_dict().items() if not k.startswith("raw")
    }
    before = {k: v.detach().clone() for k, v in module.raw.items()}
    module.load_state_dict(state)
    for name, value in module.raw.items():
        assert np.array_equal(value.detach().numpy(), before[name].numpy())


def test_emt_torch_parameter_gradients_match_finite_differences():
    from arrayff.models.emt._torch import EMTTorch

    module = EMTTorch(species=[29, 79])
    atoms = _alloy()

    def loss():
        system, nbrs, params = module._context(atoms)
        out = module.analytic(system, nbrs, params, ("energy", "forces"))
        return out["energy"].sum() + 0.3 * (out["forces"] ** 2).sum()

    value = loss()
    grads = torch.autograd.grad(value, list(module.raw.values()))
    step = 1e-6
    for (name, raw), grad in zip(module.raw.items(), grads, strict=True):
        for index in range(raw.numel()):
            with torch.no_grad():
                raw[index] += step
                up = float(loss().detach())
                raw[index] -= 2 * step
                down = float(loss().detach())
                raw[index] += step
            numeric = (up - down) / (2 * step)
            assert float(grad[index]) == pytest.approx(
                numeric, rel=1e-6, abs=1e-8
            ), (name, index)


def test_emt_json_export_round_trip(tmp_path):
    from arrayff.io.export import export, read_emt_json
    from arrayff.models.emt._torch import EMTTorch

    module = EMTTorch(species=[29, 79], asap_cutoff=True)
    with torch.no_grad():
        for raw in module.raw.values():
            raw.add_(0.01)
    (path,) = export(module, tmp_path / "emt.json")
    rebuilt = EMT(**read_emt_json(path))
    atoms = _alloy()
    reference = module.as_potential().evaluate(
        atoms, properties=("energy", "forces")
    )
    result = rebuilt.evaluate(atoms, properties=("energy", "forces"))
    assert result["energy"] == pytest.approx(module.energy(atoms), rel=1e-12)
    assert result["energy"] == pytest.approx(reference["energy"], rel=1e-14)
    np.testing.assert_allclose(
        result["forces"], reference["forces"], atol=1e-12
    )
    # A plain EMT exports its table too.
    (plain,) = export(EMT(), tmp_path / "plain.json")
    assert EMT(**read_emt_json(plain)).energy(atoms) == pytest.approx(
        EMT().energy(atoms), rel=1e-14
    )


# -- multi-component export ----------------------------------------------------
def _two_trainable():
    from arrayff.interfaces.torch import TorchModel

    model = TorchModel("emt+lj", species=[29, 79])
    with torch.no_grad():
        model.component("emt").raw["V0"].add_(0.02)
        model.component("lj").raw_epsilon.add_(0.05)
    return model


def _check_read_back(model, emt_path, lj_path):
    from arrayff.io.export import read_emt_json, read_parameters_json
    from arrayff.models.pairwise.lj import LennardJones

    atoms = _alloy()
    emt = EMT(**read_emt_json(emt_path))
    assert emt.energy(atoms) == pytest.approx(
        model.component("emt").energy(atoms), rel=1e-12
    )
    data = read_parameters_json(lj_path)
    assert data["epsilon"][29] == pytest.approx(
        float(torch.exp(model.component("lj").raw_epsilon.detach())[0]),
        rel=1e-14,
    )
    assert isinstance(
        LennardJones(sigma=data["sigma"], epsilon=data["epsilon"], cutoff=6.0),
        LennardJones,
    )


def test_export_to_directory_writes_one_file_per_component(tmp_path):
    from arrayff.io.export import export

    model = _two_trainable()
    written = export(model, tmp_path / "out")
    assert written == [
        tmp_path / "out" / "emt.json",
        tmp_path / "out" / "lj.json",
    ]
    _check_read_back(model, *written)


def test_export_to_dictionary(tmp_path):
    from arrayff.io.export import export

    model = _two_trainable()
    targets = {"lj": tmp_path / "a" / "lj.json", "emt": tmp_path / "e.json"}
    written = export(model, targets)
    assert written == [targets["lj"], targets["emt"]]
    _check_read_back(model, targets["emt"], targets["lj"])
    with pytest.raises(ValueError, match="not components"):
        export(model, {"meam": tmp_path / "x.library"})
    with pytest.raises(ValueError, match="exactly one trainable"):
        export(model, tmp_path / "both.json")


def test_directory_suffixes():
    from arrayff.io.export import default_suffix

    class ReaxFFTorch: ...

    class MEAMTorch: ...

    class UF3Torch: ...

    assert default_suffix(ReaxFFTorch()) == ".ffield"
    assert default_suffix(MEAMTorch()) == ".library"
    assert default_suffix(UF3Torch()) == ".uf3"
    assert default_suffix(object()) == ".json"


# -- torch.compile -------------------------------------------------------------
def test_compile_falls_back_with_a_warning(monkeypatch):
    from arrayff.interfaces.torch import TorchCompileWarning, TorchModel

    def broken(fn, **options):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(torch, "compile", broken)
    atoms = _alloy()
    eager = TorchModel("emt")(atoms)
    model = TorchModel("emt", compile=True)
    with pytest.warns(TorchCompileWarning, match="EMTTorch.analytic"):
        out = model(atoms)
    torch.testing.assert_close(out["forces"], eager["forces"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model(atoms)  # the fallback is remembered: no second warning


def test_compile_runtime_failure_falls_back(monkeypatch):
    from arrayff.interfaces.torch import TorchCompileWarning, TorchModel

    def failing(fn, **options):
        def run(*args):
            raise RuntimeError("backend crashed")

        return run

    monkeypatch.setattr(torch, "compile", failing)
    model = TorchModel("emt", compile={"mode": "default"})
    assert model.compile_options == {"dynamic": True, "mode": "default"}
    model(_alloy())  # the first call of each kernel runs eagerly
    with pytest.warns(TorchCompileWarning, match="backend crashed"):
        out = model(_alloy())
    eager = TorchModel("emt")(_alloy())
    torch.testing.assert_close(out["energy"], eager["energy"])


@pytest.mark.slow
def test_compile_smoke_matches_eager():
    """A real ``torch.compile`` (about 30 s on first use)."""
    from arrayff.interfaces.torch import TorchModel

    atoms = _alloy()
    eager = TorchModel("emt")(atoms)
    model = TorchModel("emt", compile=True)
    with warnings.catch_warnings():
        # Dynamo may log recompilation notes as warnings; only the result
        # and the absence of a fallback matter here.
        warnings.simplefilter("ignore")
        out = model(atoms)
        again = model(atoms)
    key = (id(model.component("emt")), "analytic")
    assert model._kernels[key] is not model.component("emt").analytic
    torch.testing.assert_close(out["energy"], eager["energy"])
    torch.testing.assert_close(out["forces"], eager["forces"])
    torch.testing.assert_close(again["forces"], eager["forces"])
