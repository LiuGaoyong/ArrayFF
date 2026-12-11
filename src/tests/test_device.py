"""dtype/device placement for the torch and JAX backends."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from arrayff.models.electrostatics import QEq
from arrayff.models import EMT, LennardJones, Morse
from arrayff.core.dispatch import do, to_backend

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("name", ["ones", "zeros", "eye"])
def test_creation_follows_like_dtype_and_device(name):
    """``do`` must keep autoray's dtype/device injection from ``like``."""
    shape = 3 if name == "eye" else (3,)
    like = torch.zeros(2, dtype=torch.float64)
    assert do(name, shape, like=like).dtype == torch.float64
    if torch.backends.mps.is_available():
        on_mps = torch.zeros(2, device="mps")
        assert do(name, shape, like=on_mps).device.type == "mps"


def _cu():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.02, seed=1)
    return atoms


def _salt():
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    atoms.rattle(0.05, seed=2)
    return atoms


CASES = {
    "lj": (_cu, lambda **kw: LennardJones(**kw)),
    "emt": (_cu, lambda **kw: EMT(**kw)),
    "morse": (_cu, lambda **kw: Morse(r0=2.5, depth=0.3, cutoff=6.0, **kw)),
    "qeq": (
        _salt,
        lambda **kw: QEq(
            chi={11: 2.8, 17: 8.3},
            J={11: 6.0, 17: 9.4},
            kernel="gaussian",
            **kw,
        ),
    ),
}

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["analytic", "autodiff"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_float32_matches_float64(name, method, device):
    make_atoms, make = CASES[name]
    atoms = make_atoms()
    props = ("energy", "forces", "stress")
    reference = make().evaluate(atoms, properties=props, method=method)
    result = make(
        backend="torch", dtype=torch.float32, device=device
    ).evaluate(atoms, properties=props, method=method)
    scale = max(1.0, abs(reference["energy"]))
    assert abs(result["energy"] - reference["energy"]) / scale < 5e-4
    np.testing.assert_allclose(result["forces"], reference["forces"], atol=5e-4)
    np.testing.assert_allclose(result["stress"], reference["stress"], atol=5e-5)


def test_parameters_follow_dtype():
    calc = LennardJones(backend="torch", dtype=torch.float32)
    params = calc.element_parameters(np.array([29]))
    assert params.values["r0"].dtype == torch.float32
    assert params.cutoff.dtype == torch.float32


def test_integer_arrays_keep_their_dtype():
    index = to_backend(np.arange(3), "torch", dtype=torch.float32)
    assert index.dtype == torch.int64
    values = to_backend(np.ones(3), "torch", dtype=torch.float32)
    assert values.dtype == torch.float32


def test_numpy_backend_rejects_devices():
    with pytest.raises(ValueError, match="CPU"):
        EMT(backend="numpy", device="cuda")


@pytest.mark.parametrize("device", DEVICES)
def test_torch_modules_follow_module_to(device):
    from arrayff.models import EMTTorch, LJTorch, MorseTorch

    ar = bulk("Ar", "fcc", a=5.26, cubic=True)
    cu = _cu()
    morse_init = {29: {"r0": 2.5, "depth": 0.3, "a": 1.5}}
    cases = [
        (LJTorch(species=[18]), ar),
        (EMTTorch(), cu),
        (MorseTorch(species=[29], initial=morse_init, cutoff=6.0), cu),
    ]
    for module, atoms in cases:
        reference = module(atoms).item()
        module.to(device=device, dtype=torch.float32)
        energy = module(atoms)
        assert energy.device.type == torch.device(device).type
        assert energy.dtype == torch.float32
        assert energy.item() == pytest.approx(reference, abs=5e-4)
        if any(p.requires_grad for p in module.parameters()):
            energy.backward()
        # Two steps: torch 2.14 zeroes MPS tensors on a combined
        # device+dtype conversion to the CPU.
        module.to("cpu").to(torch.float64)
        assert module(atoms).item() == pytest.approx(
            reference, rel=1e-6, abs=1e-6
        )


def test_composite_rejects_mixed_devices():
    if len(DEVICES) < 2:
        pytest.skip("needs a second torch device")
    first = LennardJones(backend="torch", device="cpu")
    second = QEq(chi=4.5, J=12.0, backend="torch", device=DEVICES[1])
    with pytest.raises(TypeError, match="device"):
        _ = first + second
