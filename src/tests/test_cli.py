"""``arrayff`` CLI: config merging, training, resuming, eval and export."""

from __future__ import annotations

import csv
import io
import json
import pathlib

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from arrayff.cli import main
from arrayff.cli.config import ConfigError, build_config, parse_value
from arrayff.data import resolve_potential

torch = pytest.importorskip("torch")

REAXFF = resolve_potential("ffield.reax.cho", "reaxff")


# -- configuration ------------------------------------------------------------
def test_parse_value_reads_toml_scalars_and_lists():
    assert parse_value("3") == 3
    assert parse_value("1e-3") == pytest.approx(1e-3)
    assert parse_value("true") is True
    assert parse_value("[1, 8]") == [1, 8]
    assert parse_value("run/out") == "run/out"


def test_config_file_flags_and_overrides_merge(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[model]\nspec = 'lj'\nspecies = [18]\n"
        "[data]\ntrain = 'train.xyz'\n"
        "[train]\nepochs = 7\nlr = 0.1\n"
    )
    config = build_config(
        path,
        flags={"train.epochs": 9, "train.batch_size": None},
        overrides=["train.lr=0.5", "loss.stress=2", "output.dir=out"],
    )
    assert config["train"]["epochs"] == 9  # flag beats file
    assert config["train"]["lr"] == 0.5  # --set beats file
    assert config["train"]["batch_size"] == 8  # None flag keeps default
    assert config["loss"]["stress"] == 2
    assert config["output"]["dir"] == "out"
    assert config["model"]["species"] == [18]


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["train.optimizer=sgd"], "optimizer"),
        (["train.epochs=0"], "epochs"),
        (["train.colour=1"], "unknown keys"),
        (["loss.energy=0", "loss.forces=0"], "positive"),
        (["data.valid_fraction=0.2", "data.valid=v.xyz"], "not both"),
        (["epochs=3"], "section.key"),
    ],
)
def test_config_rejects_inconsistent_values(overrides, message):
    flags = {"model.spec": "lj", "data.train": "t.xyz"}
    with pytest.raises(ConfigError, match=message):
        build_config(flags=flags, overrides=overrides)


def test_config_requires_spec_and_data():
    with pytest.raises(ConfigError, match="model.spec"):
        build_config(flags={"data.train": "t.xyz"})
    with pytest.raises(ConfigError, match="data.train"):
        build_config(flags={"model.spec": "lj"})


# -- data ---------------------------------------------------------------------
def _dataset(path: pathlib.Path, model, count: int = 6, seed: int = 0):
    """Rattled cells labelled by ``model``, stored as extxyz."""
    rng = np.random.default_rng(seed)
    frames = []
    for index in range(count):
        atoms = bulk("Cu", "fcc", a=3.6 + 0.02 * index, cubic=True)
        atoms = atoms.repeat((2, 1, 1))
        atoms.rattle(0.05, seed=int(rng.integers(1000)))
        result = model.evaluate(
            atoms, properties=("energy", "forces", "stress")
        )
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=result["energy"],
            forces=result["forces"],
            stress=result["stress"],
        )
        frames.append(atoms)
    write(path, frames, format="extxyz")
    return path


def _log(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _run(argv, capsys) -> str:
    status = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    assert status == 0, err
    return out


# -- training -----------------------------------------------------------------
def test_lj_training_lowers_loss_resumes_and_exports(tmp_path, capsys):
    from arrayff.io.export import read_parameters_json
    from arrayff.models.pairwise.lj import LennardJones

    # References from a KIM LJ with epsilon/sigma moved by +20 % / -1 %.
    # lr=2e-3 decreases the validation loss every epoch here (larger
    # steps oscillate: the sigma gradient is steep).
    from arrayff.models.pairwise.lj import KIM_LJ_PARAMETERS

    cutoff, epsilon, sigma = KIM_LJ_PARAMETERS[29]
    target = LennardJones(
        sigma={29: 0.99 * sigma}, epsilon={29: 1.2 * epsilon}, cutoff=cutoff,
        shift=True,
    )
    data = _dataset(tmp_path / "train.xyz", target)
    out = tmp_path / "run"
    common = [
        "--spec", "lj", "--data", data, "--out", out, "--lr", "2e-3",
        "--set", "loss.stress=1", "--set", "data.valid_fraction=0.34",
    ]  # fmt: skip
    _run(["train", *common, "--epochs", "4"], capsys)
    rows = _log(out / "log.csv")
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3, 4]
    losses = [float(r["valid_loss"]) for r in rows]
    assert losses == sorted(losses, reverse=True)
    assert {"valid_energy_mae", "valid_forces_rmse", "valid_stress_mae"} <= set(
        rows[0]
    )
    assert (out / "best.pt").exists() and (out / "last.pt").exists()

    _run(
        ["train", *common, "--epochs", "10", "--resume", out / "last.pt",
         "--export", "lj.json"],
        capsys,
    )  # fmt: skip
    rows = _log(out / "log.csv")
    assert [int(r["epoch"]) for r in rows] == list(range(1, 11))
    assert float(rows[-1]["valid_loss"]) < losses[-1]
    trained = read_parameters_json(out / "lj.json")
    assert trained["epsilon"][29] > epsilon  # moved towards the target


def test_resumed_run_matches_uninterrupted_run(tmp_path, capsys):
    from arrayff.models.pairwise.lj import LennardJones

    target = LennardJones(sigma={29: 2.2}, epsilon={29: 0.5}, cutoff=6.0)
    data = _dataset(tmp_path / "train.xyz", target)
    # batch_size=2 gives several shuffled batches per epoch, so resuming
    # must restore the shuffle state, not only the parameters.
    base = [
        "--spec", "lj", "--data", data, "--lr", "0.01",
        "--set", "train.batch_size=2",
    ]  # fmt: skip
    _run(["train", *base, "--epochs", "4", "--out", tmp_path / "a"], capsys)
    _run(["train", *base, "--epochs", "2", "--out", tmp_path / "b"], capsys)
    _run(
        ["train", *base, "--epochs", "4", "--out", tmp_path / "b",
         "--resume", tmp_path / "b" / "last.pt"],
        capsys,
    )  # fmt: skip
    once = _log(tmp_path / "a" / "log.csv")
    twice = _log(tmp_path / "b" / "log.csv")
    assert len(once) == len(twice) == 4
    for left, right in zip(once, twice, strict=True):
        assert float(left["train_loss"]) == pytest.approx(
            float(right["train_loss"]), rel=1e-10
        )


def test_emt_training_and_export(tmp_path, capsys):
    """``--spec emt`` trains the EMT table and exports it as JSON."""
    from arrayff.io.export import read_emt_json
    from arrayff.models.emt.emt import EMT, EMT_PARAMETERS

    # References from EMT with E0 of Cu moved by 2 %.
    table = dict(EMT_PARAMETERS)
    table["Cu"] = (1.02 * table["Cu"][0],) + table["Cu"][1:]
    data = _dataset(tmp_path / "train.xyz", EMT(parameters=table))
    out = tmp_path / "run"
    _run(
        ["train", "--spec", "emt", "--data", data, "--out", out,
         "--epochs", "3", "--lr", "3e-5", "--export", "emt.json"],
        capsys,
    )  # fmt: skip
    rows = _log(out / "log.csv")
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    # 1e-4 and above overshoot here (the loss rises in epoch 2); 3e-5
    # decreases monotonically.
    losses = [float(r["train_eval_loss"]) for r in rows]
    assert losses == sorted(losses, reverse=True)
    rebuilt = EMT(**read_emt_json(out / "emt.json"))
    from arrayff.train import model_from_checkpoint

    model, _ = model_from_checkpoint(out / "best.pt")
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    assert rebuilt.energy(atoms) == pytest.approx(
        float(model(atoms, forces=False)["energy"].sum().detach()), rel=1e-12
    )


def _lj_morse_config(tmp_path, export: str) -> pathlib.Path:
    from arrayff.models.pairwise.lj import LennardJones

    data = _dataset(
        tmp_path / "train.xyz",
        LennardJones(sigma={29: 2.2}, epsilon={29: 0.5}, cutoff=6.0),
    )
    config = tmp_path / "config.toml"
    config.write_text(
        "\n".join(
            [
                "[model]",
                "spec = 'lj+morse'",
                "[model.morse]",
                "initial = {29 = {r0 = 2.5, depth = 0.3, a = 1.4}}",
                "cutoff = 6.0",
                "[data]",
                f"train = '{data}'",
                "[train]",
                "epochs = 2",
                "[output]",
                f"dir = '{tmp_path / 'run'}'",
                export,
            ]
        )
    )
    return config


def test_single_file_export_of_two_components_fails_before_training(
    tmp_path, capsys
):
    config = _lj_morse_config(tmp_path, "export = 'params.json'")
    status = main(["train", str(config)])
    _, err = capsys.readouterr()
    assert status == 2
    assert "exactly one trainable component" in err
    assert "directory" in err
    assert not (tmp_path / "run" / "log.csv").exists()


@pytest.mark.parametrize(
    "export, files",
    [
        ("export = 'params/'", ["params/lj.json", "params/morse.json"]),
        (
            "export = {lj = 'a.json', morse = 'b.json'}",
            ["a.json", "b.json"],
        ),
    ],
)
def test_two_trainable_components_export_to_directory_or_table(
    tmp_path, capsys, export, files
):
    from arrayff.train import model_from_checkpoint
    from arrayff.io.export import read_parameters_json

    config = _lj_morse_config(tmp_path, export)
    _run(["train", config], capsys)
    run = tmp_path / "run"
    lj, morse = (read_parameters_json(run / name) for name in files)
    assert lj["model"] == "lj" and morse["model"] == "morse"
    model, _ = model_from_checkpoint(run / "best.pt")
    raw = model.component("morse").raw["depth"].detach()
    trained = float(torch.exp(raw)[0])
    assert morse["depth"][29] == pytest.approx(trained, rel=1e-12)

    # ``arrayff export`` takes the same forms.
    again = tmp_path / "again"
    printed = _run(
        ["export", run / "best.pt", "--out", f"lj={again / 'x.json'}",
         "--out", f"morse={again / 'y.json'}"],
        capsys,
    )  # fmt: skip
    assert printed.split() == [str(again / "x.json"), str(again / "y.json")]
    assert read_parameters_json(again / "y.json") == morse
    _run(["export", run / "best.pt", "--out", tmp_path / "dir"], capsys)
    assert read_parameters_json(tmp_path / "dir" / "lj.json") == lj


def test_morse_config_file_lbfgs_eval_and_export(tmp_path, capsys):
    from arrayff.io.export import read_parameters_json
    from arrayff.models.pairwise.morse import Morse

    target = Morse(r0=2.55, depth=0.35, a=1.3, cutoff=6.0)
    data = _dataset(tmp_path / "train.xyz", target)
    test = _dataset(tmp_path / "test.xyz", target, count=3, seed=5)
    config = tmp_path / "config.toml"
    config.write_text(
        "\n".join(
            [
                "[model]",
                "spec = 'morse'",
                "[model.morse]",
                "initial = {29 = {r0 = 2.5, depth = 0.3, a = 1.4}}",
                "cutoff = 6.0",
                "[data]",
                f"train = '{data}'",
                "[train]",
                "optimizer = 'lbfgs'",
                "lr = 0.5",
                "epochs = 3",
                "batch_size = 6",
                "[output]",
                f"dir = '{tmp_path / 'run'}'",
                "export = 'morse.json'",
            ]
        )
    )
    _run(["train", config], capsys)
    rows = _log(tmp_path / "run" / "log.csv")
    assert float(rows[-1]["train_eval_loss"]) < float(
        rows[0]["train_eval_loss"]
    )

    metrics_path = tmp_path / "metrics.json"
    printed = _run(
        ["eval", tmp_path / "run" / "best.pt", "--data", test,
         "--json", metrics_path],
        capsys,
    )  # fmt: skip
    metrics = json.loads(metrics_path.read_text())
    assert metrics == json.loads(printed)
    assert {"loss", "energy_mae", "forces_rmse"} <= set(metrics)

    exported = tmp_path / "again.json"
    _run(
        ["export", tmp_path / "run" / "best.pt", "--out", exported], capsys
    )
    again = read_parameters_json(exported)
    first = read_parameters_json(tmp_path / "run" / "morse.json")
    assert again == first
    rebuilt = Morse(
        r0=again["r0"], depth=again["depth"], a=again["a"], cutoff=6.0
    )
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    from arrayff.train import model_from_checkpoint

    model, _ = model_from_checkpoint(tmp_path / "run" / "best.pt")
    assert rebuilt.energy(atoms) == pytest.approx(
        float(model(atoms, forces=False)["energy"].sum().detach()), rel=1e-12
    )


@pytest.mark.parametrize("implicit", [None, True, False])
def test_pqeq_force_training_prints_the_gradient_note(tmp_path, implicit):
    from arrayff.cli.config import build_config
    from arrayff.train import train

    from arrayff.models.electrostatics.pqeq import PQEq
    from ase import Atoms

    params = dict(
        chi={1: 4.5, 8: 8.5},
        J={1: 12.0, 8: 10.0},
        radius={1: 0.35, 8: 0.30},
        spring={1: 300.0, 8: 400.0},
        charge={1: 1.0, 8: 6.0},
    )
    reference = PQEq(**params, solver_method="dense")
    frames = []
    for distance in (0.94, 0.96, 0.98):
        atoms = Atoms("OH", positions=[[0, 0, 0], [distance, 0, 0]])
        result = reference.evaluate(atoms, properties=("energy", "forces"))
        atoms.calc = SinglePointCalculator(
            atoms, energy=result["energy"], forces=result["forces"]
        )
        frames.append(atoms)
    write(tmp_path / "oh.xyz", frames, format="extxyz")
    options: dict = {**params, "solver_method": "dense"}
    if implicit is not None:
        options["implicit"] = implicit
    config = build_config(
        flags={
            "model.spec": "pqeq",
            "model.pqeq": options,
            "data.train": str(tmp_path / "oh.xyz"),
            "train.epochs": 1,
            "output.dir": str(tmp_path / "run"),
        }
    )
    stream = io.StringIO()
    train(config, stream=stream)
    # The note only appears when the implicit response is switched off.
    noted = "PQEq force gradients" in stream.getvalue()
    assert noted is (implicit is False)


def test_missing_torch_is_reported(monkeypatch, capsys):
    import arrayff.cli as cli

    monkeypatch.setattr(cli, "is_available", lambda name: False)
    status = main(["export", "x.pt", "--out", "y.json"])
    _, err = capsys.readouterr()
    assert status == 2
    assert "arrayff[torch]" in err


def test_parse_value_null_and_export_out_validation(tmp_path, capsys):
    from arrayff.cli.config import build_config, parse_value

    assert parse_value("null") is None
    assert parse_value("None") is None
    # --set train.scheduler=none / null must normalize back to "none".
    cfg = build_config(
        flags={"model.spec": "lj", "data.train": str(tmp_path / "a.xyz")},
        overrides=["train.scheduler=none"],
    )
    assert cfg["train"]["scheduler"] == "none"

    # Leading space before '=' in --out must be rejected cleanly.
    status = main(["export", str(tmp_path / "m.pt"), "--out", " =out.json"])
    _, err = capsys.readouterr()
    assert status == 2
    assert err


@pytest.mark.slow
def test_reaxff_training_and_ffield_export(tmp_path, capsys):
    from ase import Atoms

    from arrayff.models.reaxff import ReaxFF

    reference = ReaxFF(REAXFF, charges="none")
    frames = []
    for seed in range(3):
        atoms = Atoms(
            "OH2",
            positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
            cell=[15.0] * 3,
            pbc=True,
        )
        atoms.rattle(0.03, seed=seed)
        result = reference.evaluate(atoms, properties=("energy", "forces"))
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=result["energy"] * 1.01,
            forces=result["forces"] * 1.01,
        )
        frames.append(atoms)
    write(tmp_path / "water.xyz", frames, format="extxyz")
    config = tmp_path / "config.toml"
    config.write_text(
        "\n".join(
            [
                "[model]",
                "spec = 'reaxff'",
                "species = [1, 8]",
                "[model.reaxff]",
                f"ffield = '{REAXFF}'",
                "charges = 'none'",
                "trainable = ['atom', 'bond']",
                "[data]",
                f"train = '{tmp_path / 'water.xyz'}'",
                "[train]",
                "epochs = 3",
                # 1e-4 overshoots (loss rises); 3e-5 decreases monotonically.
                "lr = 3e-5",
                "[output]",
                f"dir = '{tmp_path / 'run'}'",
                "export = 'trained.ffield'",
            ]
        )
    )
    _run(["train", config], capsys)
    rows = _log(tmp_path / "run" / "log.csv")
    assert float(rows[-1]["train_eval_loss"]) < float(
        rows[0]["train_eval_loss"]
    )
    exported = ReaxFF(tmp_path / "run" / "trained.ffield", charges="none")
    from arrayff.train import model_from_checkpoint

    model, _ = model_from_checkpoint(tmp_path / "run" / "best.pt")
    component = model.component("reaxff")
    assert exported.energy(frames[0]) == pytest.approx(
        component.energy(frames[0]), rel=1e-12
    )


def test_cli_fetch_list_info_gate_and_mock_download(
    tmp_path, monkeypatch, capsys
):
    import hashlib
    import http.server
    import threading

    from arrayff.data import remote as remote_mod

    monkeypatch.setenv("ARRAYFF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)

    out_list = _run(["fetch", "--list", "--kind", "nequip", "--json"], capsys)
    parsed = json.loads(out_list)
    assert len(parsed) == 8
    assert any(row["name"] == "NequIP-OAM-S-0.2" for row in parsed)

    out_info = _run(
        ["fetch", "--info", "NequIP-OAM-S", "--version", "0.1", "--json"],
        capsys,
    )
    info = json.loads(out_info)
    assert info["name"] == "NequIP-OAM-S-0.1"

    # Non-commercial gate returns non-zero without --accept-noncommercial
    rc = main(["fetch", "DPA4-Nano-OMat24", "--no-progress"])
    _, err = capsys.readouterr()
    assert rc != 0
    assert "non-commercial" in err.lower() or "accept-noncommercial" in err

    # Local mock HTTP server download via `arrayff fetch`
    payload = b"cli-fetch-test-bytes" * 10
    sha256 = hashlib.sha256(payload).hexdigest()

    class _H(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            del fmt, a

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        entry = remote_mod.RemotePotential(
            name="MockFetch-1.0",
            kind="nequip",
            filename="MockFetch-1.0.nequip.zip",
            urls=(f"http://127.0.0.1:{srv.server_address[1]}/ok",),
            version="1.0",
            family="MockFetch",
            sha256=sha256,
            size_bytes=len(payload),
        )
        monkeypatch.setattr(
            remote_mod,
            "REMOTE_POTENTIALS",
            (*remote_mod.REMOTE_POTENTIALS, entry),
        )
        out_dl = _run(
            ["fetch", "MockFetch-1.0", "--mirror", "cn", "--no-progress"],
            capsys,
        )
        assert "MockFetch-1.0" in out_dl
        cached = tmp_path / "cache" / "nequip" / "MockFetch-1.0.nequip.zip"
        assert cached.read_bytes() == payload
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_config_weight_key_override(tmp_path) -> None:
    data_file = tmp_path / "train.xyz"
    data_file.write_text("", encoding="utf-8")
    cfg = build_config(
        flags={"model.spec": "lj", "data.train": str(data_file)},
        overrides=["data.weight_key=sample_weight"],
    )
    assert cfg["data"]["weight_key"] == "sample_weight"
