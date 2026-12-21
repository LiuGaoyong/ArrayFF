"""Tests for ``arrayff.train``, TOML/YAML/JSON CLI configs and fine-tuning."""

from __future__ import annotations

import io
import json
import pathlib

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write

from arrayff.cli import main
from arrayff.cli.config import ConfigError, build_config
from arrayff.io.eam_setfl import read_setfl
from arrayff.io.export import export
from arrayff.models import EAM, LennardJones

torch = pytest.importorskip("torch")

from arrayff.models.eam._torch import EAMTorch  # noqa: E402
from arrayff.models.reaxff._torch import ReaxFFTorch  # noqa: E402
from arrayff.models.uf._torch import UF2Torch, UF3Torch  # noqa: E402
from arrayff.train import (  # noqa: E402
    ExponentialMovingAverage,
    LossCoeffScheduler,
    Trainer,
    train,
)


def _si_dataset(
    path: pathlib.Path, n_frames: int = 8, seed: int = 0
) -> pathlib.Path:
    base = bulk("Si", "diamond", a=5.43, cubic=True)
    ref = LennardJones(sigma=2.1, epsilon=0.4, cutoff=5.0, shift=True)
    rng = np.random.default_rng(seed)
    frames: list[Atoms] = []
    for _ in range(n_frames):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
        res = ref.evaluate(atoms, properties=("energy", "forces", "stress"))
        atoms.info["energy"] = float(res["energy"])
        atoms.info["stress"] = np.asarray(res["stress"], dtype=float)
        atoms.arrays["forces"] = np.asarray(res["forces"], dtype=float)
        frames.append(atoms)
    write(str(path), frames, format="extxyz")
    return path


def test_config_supports_toml_yaml_and_json(tmp_path):
    data = tmp_path / "train.extxyz"
    data.write_text("")

    toml_file = tmp_path / "cfg.toml"
    toml_file.write_text(
        f'[model]\nspec = "lj"\n[data]\ntrain = "{data}"\n'
        '[loss]\ntype = "huber"\nhuber_delta = 0.05\n'
        '[train]\noptimizer = "adamw"\nema_decay = 0.99\n'
        'scheduler = "plateau"\n'
    )
    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text(
        f"model:\n  spec: lj\ndata:\n  train: {data}\n"
        "loss:\n  type: huber\n  huber_delta: 0.05\n"
        "train:\n  optimizer: adamw\n  ema_decay: 0.99\n  scheduler: plateau\n"
    )
    json_file = tmp_path / "cfg.json"
    json_file.write_text(
        json.dumps(
            {
                "model": {"spec": "lj"},
                "data": {"train": str(data)},
                "loss": {"type": "huber", "huber_delta": 0.05},
                "train": {
                    "optimizer": "adamw",
                    "ema_decay": 0.99,
                    "scheduler": "plateau",
                },
            }
        )
    )

    c_toml = build_config(toml_file)
    c_yaml = build_config(yaml_file)
    c_json = build_config(json_file)
    assert c_toml == c_yaml == c_json

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not\n- a\n- mapping\n")
    with pytest.raises(ConfigError, match="mapping"):
        build_config(bad_yaml)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]")
    with pytest.raises(ConfigError, match="object"):
        build_config(bad_json)


def test_ema_and_loss_coeff_scheduler():
    lin = torch.nn.Linear(2, 1, bias=False).double()
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema = ExponentialMovingAverage(lin, decay=0.9, use_num_updates=False)
    with torch.no_grad():
        lin.weight.fill_(2.0)
    ema.update(lin)
    assert torch.allclose(
        ema.shadow["weight"], torch.full((1, 2), 1.1, dtype=torch.float64)
    )
    with ema.average_parameters(lin):
        assert torch.allclose(
            lin.weight, torch.full((1, 2), 1.1, dtype=torch.float64)
        )
    assert torch.allclose(
        lin.weight, torch.full((1, 2), 2.0, dtype=torch.float64)
    )

    sched = LossCoeffScheduler(
        {"energy": 1.0, "forces": 10.0, "stress": 0.0},
        [{"epoch": 5, "energy": 5.0, "forces": 2.0}],
    )
    assert sched.weights_for(1)["energy"] == 1.0
    assert sched.weights_for(5) == {"energy": 5.0, "forces": 2.0, "stress": 0.0}


def test_trainer_ema_scheduler_huber_grad_clip_and_finetune(tmp_path):
    train_xyz = _si_dataset(tmp_path / "train.extxyz", n_frames=6, seed=1)
    valid_xyz = _si_dataset(tmp_path / "valid.extxyz", n_frames=3, seed=2)

    cfg_yaml = tmp_path / "train.yaml"
    cfg_yaml.write_text(
        f"""
model:
  spec: lj
  species: [14]
data:
  train: {train_xyz}
  valid: {valid_xyz}
loss:
  type: huber
  huber_delta: 0.05
  energy: 1.0
  forces: 10.0
  schedule:
    - epoch: 3
      energy: 2.0
train:
  optimizer: adamw
  lr: 5.0e-3
  weight_decay: 1.0e-4
  epochs: 4
  batch_size: 3
  ema_decay: 0.95
  scheduler: cosine
  grad_clip: 5.0
  monitor: forces_rmse
output:
  dir: {tmp_path / "run_scratch"}
"""
    )
    cfg = build_config(cfg_yaml)
    summary = train(cfg, stream=io.StringIO())
    assert summary["epoch"] == 4
    best_ckpt = tmp_path / "run_scratch" / "best.pt"
    assert best_ckpt.is_file()

    # Fine-tune via --init-from using JSON config via CLI
    ft_json = tmp_path / "finetune.json"
    ft_json.write_text(
        json.dumps(
            {
                "model": {"spec": "lj", "species": [14]},
                "data": {"train": str(train_xyz), "valid": str(valid_xyz)},
                "loss": {"type": "mae", "energy": 1.0, "forces": 5.0},
                "train": {
                    "optimizer": "adam",
                    "lr": 1e-3,
                    "epochs": 2,
                    "batch_size": 3,
                    "scheduler": "plateau",
                    "scheduler_patience": 1,
                },
                "output": {"dir": str(tmp_path / "run_ft")},
            }
        )
    )
    rc = main(["train", str(ft_json), "--init-from", str(best_ckpt)])
    assert rc == 0
    assert (tmp_path / "run_ft" / "best.pt").is_file()


def test_eam_torch_trainable_scratch_finetune_and_export(tmp_path):
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(0.05, seed=0)

    # From scratch
    eam_scratch = EAMTorch(species=[14], cutoff=5.0, nr=40, nrho=40, drho=0.05)
    e = eam_scratch.energy_tensor(si)
    e.backward()
    assert eam_scratch.embedded_param.grad is not None
    assert eam_scratch.density_param.grad is not None
    assert eam_scratch.rphi_param.grad is not None

    # Export to .eam.alloy and reload
    (exported,) = export(eam_scratch, tmp_path / "si_trained.eam.alloy")
    table = read_setfl(exported)
    assert table.elements == (14,)
    assert EAM(exported).energy(si) == pytest.approx(
        float(e.detach()), rel=1e-8
    )

    # Fine-tune from bundled file with element_map
    eam_ft = EAMTorch("Cu_zhou.eam.alloy", element_map={"Cu": "Si"})
    e_ft = eam_ft.energy_tensor(si)
    e_ft.backward()
    assert eam_ft.rphi_param.grad is not None


def test_uf2_uf3_and_reaxff_from_scratch_initialization():
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.rattle(0.05, seed=7)

    uf2 = UF2Torch(species=[14], r_min=1.0, r_cut=5.0, n_intervals=8)
    e2 = uf2.energy_tensor(si)
    e2.backward()
    assert uf2.pair_param.grad is not None

    uf3 = UF3Torch(
        species=[14],
        r_min=1.0,
        r_cut=5.0,
        n_intervals=8,
        r_cut_3b=3.8,
        n_intervals_3b=4,
    )
    e3 = uf3.energy_tensor(si)
    e3.backward()
    assert uf3.pair_param.grad is not None
    assert uf3.triple_param.grad is not None

    reax = ReaxFFTorch(species=[14], charges="none")
    er = reax.energy_tensor(si)
    er.backward()
    assert reax.ffield_params["bond"].grad is not None


def test_trainer_with_external_nequip_model(tmp_path):
    from arrayff.interfaces.torch import TorchModel
    from tests.test_external_nequip import _StubNequIPNet

    train_xyz = _si_dataset(tmp_path / "train.extxyz", n_frames=4, seed=9)
    cfg = build_config(
        flags={
            "model.spec": "nequip",
            "data.train": str(train_xyz),
            "train.epochs": 3,
            "train.batch_size": 2,
            "train.lr": 1e-2,
            "train.ema_decay": 0.9,
            "output.dir": str(tmp_path / "run_nequip"),
        }
    )
    model = TorchModel(
        "nequip",
        species=[14],
        nequip={"model": _StubNequIPNet(), "r_max": 4.5},
    )
    summary = Trainer(cfg, model=model, stream=io.StringIO()).fit()
    assert summary["epoch"] == 3
    assert np.isfinite(summary["best"])


def test_auto_energy_shift_removes_dft_offset(tmp_path):
    from arrayff.train import (
        evaluate_model,
        fit_energy_shifts,
        load_structures,
        model_from_checkpoint,
    )

    # Create a dataset with a large -130 eV/atom DFT-like reference offset.
    base = bulk("Si", "diamond", a=5.43, cubic=True)
    ref_pot = LennardJones(sigma=2.1, epsilon=0.4, cutoff=5.0, shift=True)
    rng = np.random.default_rng(11)
    offset = -130.0
    frames: list[Atoms] = []
    for _ in range(6):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        res = ref_pot.evaluate(atoms, properties=("energy", "forces"))
        atoms.info["energy"] = float(res["energy"]) + offset * len(atoms)
        atoms.arrays["forces"] = np.asarray(res["forces"], dtype=float)
        frames.append(atoms)
    xyz = tmp_path / "si_offset.extxyz"
    write(str(xyz), frames, format="extxyz")

    cfg = build_config(
        flags={
            "model.spec": "uf2",
            "data.train": str(xyz),
            "data.energy_shift": "auto",
            "train.epochs": 10,
            "train.lr": 1e-2,
            "train.batch_size": 3,
            "output.dir": str(tmp_path / "run_shift"),
        }
    )
    refs = load_structures(xyz, cfg["data"])
    shifts = fit_energy_shifts(refs)
    assert shifts[14] == pytest.approx(offset, abs=3.0)

    train(cfg, stream=io.StringIO())
    model, ckpt = model_from_checkpoint(tmp_path / "run_shift" / "best.pt")
    assert 14 in ckpt["energy_shift"]
    metrics = evaluate_model(model, refs, cfg["loss"], batch_size=3)
    assert metrics["energy_mae"] < 0.5

    # Calculator preserves the absolute energy including the shift
    sample = frames[0].copy()
    sample.calc = model.to_calculator()
    assert sample.get_potential_energy() == pytest.approx(
        float(model([sample], forces=False)["energy"].detach().item()),
        rel=1e-10,
    )
