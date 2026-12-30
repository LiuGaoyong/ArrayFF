"""Tests for external potentials and the NequIP adapter (ASE + Torch)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT as AseEMT

from arrayff.core.exceptions import MissingBackendError
from arrayff.core.optional import is_available
from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models import LennardJones
from arrayff.models.external import ExternalASEPotential, NequIP, NequIPTorch
from arrayff.models.registry import build_potential

torch = pytest.importorskip("torch")


class _StubNequIPNet(torch.nn.Module):
    """Minimal differentiable ``AtomicDataDict`` module (harmonic pair sum).

    Implements the exact NequIP input/output contract without requiring the
    optional ``nequip`` package, so unit tests verify energy, forces, stress,
    batching, composites and parameter gradients deterministically.
    """

    def __init__(self, r_max: float = 4.5, r0: float = 2.4, k: float = 0.5):
        super().__init__()
        self.r_max = float(r_max)
        self.log_k = torch.nn.Parameter(
            torch.tensor(np.log(k), dtype=torch.float64)
        )
        self.r0 = torch.nn.Parameter(torch.tensor(r0, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pos = data["pos"]
        edge_index = data["edge_index"]
        edge_shift = data["edge_cell_shift"]
        cell = data["cell"]
        batch = data["batch"]
        n_graphs = int(cell.shape[0])

        senders, receivers = edge_index[0], edge_index[1]
        edge_batch = batch[senders]
        shift_vec = torch.einsum("ei,eij->ej", edge_shift, cell[edge_batch])
        vec = pos[receivers] - pos[senders] + shift_vec
        r = torch.linalg.norm(vec, dim=-1)
        inside = (r > 0.0) & (r < self.r_max)
        r_safe = torch.where(inside, r, torch.full_like(r, self.r_max))
        smooth = torch.clamp(1.0 - r_safe / self.r_max, min=0.0) ** 3
        k = torch.exp(self.log_k)
        pair_e = torch.where(
            inside,
            0.25 * k * (r_safe - self.r0) ** 2 * smooth,
            torch.zeros_like(r),
        )

        atomic_e = torch.full(
            (pos.shape[0],), 0.0, dtype=pos.dtype, device=pos.device
        )
        atomic_e = atomic_e.scatter_add(0, senders, pair_e) + self.bias
        total_e = torch.zeros(
            n_graphs, dtype=pos.dtype, device=pos.device
        ).scatter_add(0, batch, atomic_e)
        return {"atomic_energy": atomic_e, "total_energy": total_e}


def _si_crystal(seed: int = 0) -> Atoms:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.rattle(0.08, seed=seed)
    return atoms


def test_nequip_forces_and_stress_match_finite_differences():
    atoms = _si_crystal(seed=1)
    pot = NequIP(_StubNequIPNet(), r_max=4.5, species=[14])
    res = pot.evaluate(
        atoms, properties=("energy", "forces", "stress", "energies")
    )
    assert res["energy"] == pytest.approx(
        float(np.sum(res["energies"])), rel=1e-12
    )

    # Finite-difference forces
    step = 1e-5
    forces = res["forces"]
    fd_forces = np.zeros_like(forces)
    for i in range(2):
        for axis in range(3):
            moved = atoms.copy()
            moved.positions[i, axis] += step
            e_plus = pot.energy(moved)
            moved.positions[i, axis] -= 2 * step
            e_minus = pot.energy(moved)
            fd_forces[i, axis] = -(e_plus - e_minus) / (2 * step)
    np.testing.assert_allclose(forces[:2], fd_forces[:2], atol=1e-6)

    # Finite-difference stress
    stress = res["stress"]
    eps = 1e-5
    vol = atoms.get_volume()
    fd_stress = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            strain = np.zeros((3, 3))
            strain[i, j] += 0.5 * eps
            strain[j, i] += 0.5 * eps
            plus = atoms.copy()
            plus.set_cell(
                atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True
            )
            minus = atoms.copy()
            minus.set_cell(
                atoms.cell.array @ (np.eye(3) - strain), scale_atoms=True
            )
            fd_stress[i, j] = (pot.energy(plus) - pot.energy(minus)) / (
                2 * eps * vol
            )
    np.testing.assert_allclose(stress, fd_stress, atol=1e-5)


def test_nequip_ase_calculator_and_registry():
    atoms = _si_crystal(seed=2)
    net = _StubNequIPNet()
    pot = build_potential("nequip", model=net, r_max=4.5, species=[14])
    ref = pot.evaluate(atoms, properties=("energy", "forces", "stress"))

    atoms.calc = ArrayFFCalculator("nequip", model=net, r_max=4.5, species=[14])
    assert atoms.get_potential_energy() == pytest.approx(
        ref["energy"], rel=1e-12
    )
    np.testing.assert_allclose(atoms.get_forces(), ref["forces"], atol=1e-10)
    assert atoms.get_stress().shape == (6,)


def test_nequip_torch_model_and_composite_gradients():
    from arrayff.interfaces.torch import TorchModel

    frames = [_si_crystal(seed=3), _si_crystal(seed=4)]
    model = TorchModel(
        "nequip+qeq",
        species=[14],
        nequip={"model": _StubNequIPNet(), "r_max": 4.5},
        qeq={"chi": {14: 4.5}, "J": {14: 6.0}, "kernel": "gaussian"},
    )
    model.cache_structures(len(frames))
    out = model(frames, forces=True, stress=True)
    assert out["energy"].shape == (2,)
    assert out["forces"].shape == (sum(len(a) for a in frames), 3)
    assert out["stress"].shape == (2, 3, 3)

    loss = out["energy"].sum() + (out["forces"] ** 2).mean()
    loss.backward()
    nequip_comp = model.component("nequip")
    assert isinstance(nequip_comp, NequIPTorch)
    for param in nequip_comp.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    # Check ASE export from TorchModel
    calc = model.to_calculator()
    probe = frames[0].copy()
    probe.calc = calc
    assert np.isfinite(probe.get_potential_energy())


def test_nequip_missing_package_raises_clear_error():
    if is_available("nequip"):
        pytest.skip("nequip is installed in this environment")
    with pytest.raises(MissingBackendError, match="nequip"):
        NequIP({"r_max": 4.0, "chemical_symbols": ["Si"]})


def test_external_ase_potential_and_composite():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu.rattle(0.05, seed=5)
    ext = ExternalASEPotential(AseEMT())
    e_ext, f_ext = ext.energy_and_forces(cu)

    ref = cu.copy()
    ref.calc = AseEMT()
    assert e_ext == pytest.approx(ref.get_potential_energy(), rel=1e-12)
    np.testing.assert_allclose(f_ext, ref.get_forces(), atol=1e-10)

    lj = LennardJones(sigma=2.3, epsilon=0.05, cutoff=5.0)
    combo = ext + lj
    assert combo.energy(cu) == pytest.approx(e_ext + lj.energy(cu), rel=1e-12)


@pytest.mark.slow
def test_real_nequip_gnn_inference_and_training(tmp_path):
    pytest.importorskip("nequip")
    import io

    from ase.io import write

    from arrayff.cli.config import build_config
    from arrayff.train import model_from_checkpoint, train

    atoms = _si_crystal(seed=10)
    cfg_dict = {
        "r_max": 4.5,
        "num_layers": 2,
        "l_max": 1,
        "num_features": 8,
        "type_names": ["Si"],
        "seed": 0,
    }
    pot = NequIP(cfg_dict, species=[14])
    res = pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert np.isfinite(res["energy"])
    assert res["forces"].shape == (len(atoms), 3)
    assert res["stress"].shape == (3, 3)

    # Finite-difference check on forces
    step = 1e-5
    moved = atoms.copy()
    moved.positions[0, 0] += step
    e_plus = pot.energy(moved)
    moved.positions[0, 0] -= 2 * step
    e_minus = pot.energy(moved)
    fd_f00 = -(e_plus - e_minus) / (2 * step)
    assert res["forces"][0, 0] == pytest.approx(fd_f00, abs=1e-5)

    # End-to-end training + fine-tuning via ArrayFF Trainer
    ref = LennardJones(sigma=2.1, epsilon=0.4, cutoff=4.5, shift=True)
    frames = []
    for s in range(4):
        a = _si_crystal(seed=20 + s)
        out = ref.evaluate(a, properties=("energy", "forces"))
        a.info["energy"] = float(out["energy"])
        a.arrays["forces"] = np.asarray(out["forces"], dtype=float)
        frames.append(a)
    xyz = tmp_path / "si.extxyz"
    write(str(xyz), frames, format="extxyz")

    cfg = build_config(
        flags={
            "model.spec": "nequip",
            "model.species": [14],
            "model.nequip": {"r_max": 4.5, "model": cfg_dict},
            "data.train": str(xyz),
            "data.energy_shift": "auto",
            "train.epochs": 2,
            "train.batch_size": 2,
            "train.lr": 1e-2,
            "train.ema_decay": 0.9,
            "output.dir": str(tmp_path / "run_nequip"),
        }
    )
    summary = train(cfg, stream=io.StringIO())
    assert summary["epoch"] == 2
    best_ckpt = tmp_path / "run_nequip" / "best.pt"
    assert best_ckpt.is_file()

    # Reload via model_from_checkpoint and run ASE calculator
    loaded, _ = model_from_checkpoint(best_ckpt)
    probe = frames[0].copy()
    probe.calc = loaded.to_calculator()
    assert np.isfinite(probe.get_potential_energy())
    assert probe.get_forces().shape == (len(probe), 3)


def test_nequip_matches_official_ase_calculator():
    pytest.importorskip("nequip")
    from nequip.data.transforms import (
        ChemicalSpeciesToAtomTypeMapper,
        NeighborListTransform,
    )
    from nequip.integrations.ase import NequIPCalculator

    cfg_dict = {
        "r_max": 4.5,
        "num_layers": 2,
        "l_max": 1,
        "num_features": 8,
        "type_names": ["Si"],
        "seed": 0,
    }
    pot = NequIP(cfg_dict, species=[14])
    pot._module.eval()
    calc = NequIPCalculator(
        model=pot._module,
        device="cpu",
        transforms=[
            ChemicalSpeciesToAtomTypeMapper(["Si"]),
            NeighborListTransform(r_max=4.5),
        ],
    )
    for seed in (1, 2, 3):
        atoms = _si_crystal(seed=seed)
        e_aff, f_aff = pot.energy_and_forces(atoms)
        ref = atoms.copy()
        ref.calc = calc
        assert float(e_aff) == pytest.approx(
            float(ref.get_potential_energy()), abs=1e-10
        )
        np.testing.assert_allclose(f_aff, ref.get_forces(), atol=1e-10)


def test_nequip_force_output_stress_fallback_and_eval_metrics():
    """ForceOutput-like NequIP modules lacking built-in stress still compute
    stress cleanly via strain displacement, and evaluate_model keeps grad
    enabled when evaluating external forward_batch components with energy-only
    loss weights.
    """
    torch = pytest.importorskip("torch")
    from arrayff.interfaces.torch import TorchModel
    from arrayff.models.external.nequip import (
        EDGE_CELL_SHIFT_KEY,
        EDGE_INDEX_KEY,
        FORCE_KEY,
        NequIP,
        POSITIONS_KEY,
        TOTAL_ENERGY_KEY,
    )
    from arrayff.train.data import Reference
    from arrayff.train.metrics import evaluate_model

    class ForceOutput(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.type_names = ["Si"]
            self.scale = torch.nn.Parameter(torch.tensor(0.05))

        def forward(self, data: dict) -> dict:
            pos = data[POSITIONS_KEY]
            if not pos.requires_grad:
                pos = pos.requires_grad_(True)
            edge = data[EDGE_INDEX_KEY]
            shift = data[EDGE_CELL_SHIFT_KEY]
            cell = data["cell"][data["batch"][edge[0]]]
            vec = (
                pos[edge[1]]
                - pos[edge[0]]
                + torch.einsum("ei,eij->ej", shift, cell)
            )
            r2 = (vec * vec).sum(dim=-1)
            e = self.scale * 0.5 * r2.sum()
            (g_pos,) = torch.autograd.grad(
                e,
                pos,
                create_graph=self.training,
                retain_graph=self.training,
            )
            return {TOTAL_ENERGY_KEY: e.reshape(1, 1), FORCE_KEY: -g_pos}

    atoms = _si_crystal(seed=9)
    # Test eval() mode where real NequIP sets retain_graph=self.training.
    mod_eval = ForceOutput().eval()
    pot = NequIP(mod_eval, r_max=3.0, species=[14])
    res = pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    assert not mod_eval.training  # training flag strictly restored
    assert np.isfinite(res["energy"])
    assert res["forces"].shape == (len(atoms), 3)
    assert res["stress"].shape == (3, 3)
    assert np.all(np.isfinite(res["stress"]))
    stress_fd = pot.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(res["stress"], stress_fd, atol=1e-5)

    # evaluate_model with energy-only AND with stress loss in eval() mode!
    tm = TorchModel(
        "nequip", species=[14], nequip={"model": ForceOutput(), "r_max": 3.0}
    )
    ref = Reference(
        atoms=atoms,
        energy=float(res["energy"]),
        forces=res["forces"],
        stress=res["stress"],
    )
    metrics = evaluate_model(
        tm, [ref], {"energy": 1.0, "forces": 0.0, "stress": 0.0}, batch_size=1
    )
    assert metrics["energy_mae"] == pytest.approx(0.0, abs=1e-10)
    metrics_s = evaluate_model(
        tm, [ref], {"energy": 1.0, "forces": 1.0, "stress": 1.0}, batch_size=1
    )
    assert metrics_s["stress_mae"] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.slow
def test_nequip_oam_auto_download_zip_metadata_and_inference(monkeypatch):
    pytest.importorskip("nequip")
    import warnings

    from arrayff.data.remote import fetch_potential
    from arrayff.models.external.nequip import _read_package_metadata

    monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)
    try:
        zip_path = fetch_potential(
            "NequIP-OAM-S-0.1", kind="nequip", retries=2, progress=False
        )
    except OSError as exc:
        pytest.skip(f"NequIP-OAM-S-0.1 download unavailable: {exc}")

    meta = _read_package_metadata(zip_path)
    assert "atom_types" in meta
    assert meta["atom_types"][0] == "H"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pot = NequIP("NequIP-OAM-S-0.1", download=True)
    assert pot.r_max == pytest.approx(4.5, rel=1e-4)
    assert 29 in pot.type_map and 8 in pot.type_map
    assert pot._torch_dtype == torch.float32
    # PyTorch 2.14 emits a torch.jit.script deprecation warning from inside
    # nequip's package loader; still guard against any other FutureWarning
    # (such as torch.load weights_only changes).
    future_warns = [
        w
        for w in caught
        if issubclass(w.category, FutureWarning)
        and "torch.jit.script" not in str(w.message)
    ]
    assert not future_warns
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    res = pot.evaluate(cu, properties=("energy", "forces"))
    assert np.isfinite(res["energy"])
    assert res["forces"].shape == (4, 3)


def test_nequip_type_map_priority_and_single_registration() -> None:
    from typing import Any

    torch = pytest.importorskip("torch")
    from arrayff.models.external.nequip import (
        ATOM_TYPE_KEY,
        BATCH_KEY,
        TOTAL_ENERGY_KEY,
    )

    class _StubNequIP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.type_names = ["O", "H"]
            self.r_max = 4.0
            self.w = torch.nn.Parameter(torch.tensor([10.0, 1.0]))

        def forward(self, data: dict[str, Any]) -> dict[str, Any]:
            e_atom = self.w[data[ATOM_TYPE_KEY]]
            n_g = int(data[BATCH_KEY].max().item()) + 1
            e = torch.zeros(n_g, dtype=e_atom.dtype).scatter_add(
                0, data[BATCH_KEY], e_atom
            )
            return {TOTAL_ENERGY_KEY: e}

    # Dataset species=[1, 8] must NOT overwrite pretrained ["O", "H"] map.
    nq = NequIP(_StubNequIP(), species=[1, 8])
    assert nq.type_map == {8: 0, 1: 1}
    nq_override = NequIP(_StubNequIP(), type_names=["H", "O"])
    assert nq_override.type_map == {1: 0, 8: 1}

    nq_t = NequIPTorch(_StubNequIP(), species=[1, 8])
    assert nq_t.type_map == {8: 0, 1: 1}
    assert list(nq_t.state_dict().keys()) == ["net.w"]
    # Backward compatibility with pre-0.4.3 checkpoints storing _module.* keys.
    dt = nq_t.net.w.dtype
    w_val = torch.tensor([3.0, 2.0], dtype=dt)
    nq_t.load_state_dict(
        {"net.w": w_val, "_module.w": torch.tensor([9.0, 9.0], dtype=dt)}
    )
    torch.testing.assert_close(nq_t.net.w, w_val)
    nq_t.load_state_dict({"_module.w": torch.tensor([4.0, 5.0], dtype=dt)})
    torch.testing.assert_close(
        nq_t.net.w, torch.tensor([4.0, 5.0], dtype=dt)
    )
