"""Configuration of ``arrayff train``: defaults, TOML/YAML/JSON file, overrides.

Precedence, lowest first: :data:`DEFAULTS`, the configuration file (``.toml``,
``.yaml`` / ``.yml`` or ``.json``), the dedicated command-line flags
(``--spec``, ``--epochs``, ...), then ``--set a.b=v``.  Paths are used as
given (relative to the working directory).
"""

from __future__ import annotations

import copy
import json
import pathlib
import tomllib
from typing import Any

from arrayff.core.exceptions import ArrayFFError
from arrayff.core.optional import require

__all__ = ["DEFAULTS", "ConfigError", "build_config", "parse_value"]


class ConfigError(ArrayFFError, ValueError):
    """The training configuration is incomplete or inconsistent."""


#: Every section and key ``arrayff train`` reads.
DEFAULTS: dict[str, Any] = {
    "model": {"spec": None, "species": None, "frozen": [], "init_from": None},
    "data": {
        "train": None,
        "valid": None,
        "valid_fraction": 0.0,
        "energy_key": "energy",
        "forces_key": "forces",
        "stress_key": "stress",
        "weight_key": "weight",
        "energy_shift": None,
    },
    "loss": {
        "energy": 1.0,
        "forces": 10.0,
        "stress": 0.0,
        "type": "mse",
        "huber_delta": 0.01,
        "per_atom_energy": True,
        "schedule": [],
    },
    "train": {
        "optimizer": "adam",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs": 100,
        "batch_size": 8,
        "patience": 20,
        "seed": 0,
        "device": "cpu",
        "dtype": "float64",
        "lbfgs_max_iter": 20,
        "grad_clip": None,
        "ema_decay": 0.0,
        "ema_use_num_updates": True,
        "scheduler": "none",
        "scheduler_factor": 0.5,
        "scheduler_patience": 10,
        "scheduler_step_size": 50,
        "min_lr": 1e-6,
        "monitor": "loss",
        "min_delta": 0.0,
        "early_stopping_lr": None,
    },
    "output": {"dir": "run", "export": None},
}

_OPTIMIZERS = ("adam", "adamw", "lbfgs")
_DTYPES = ("float64", "float32")
_LOSS_TYPES = ("mse", "mae", "huber")
_SCHEDULERS = ("none", "plateau", "cosine", "step")
_MONITORS = (
    "loss",
    "energy_mae",
    "energy_rmse",
    "forces_mae",
    "forces_rmse",
    "stress_mae",
    "stress_rmse",
)


def parse_value(text: str) -> Any:
    """A TOML value (``3``, ``1e-3``, ``true``, ``[1, 8]``, ``null``) or str."""
    if text.lower() in ("null", "none"):
        return None
    try:
        return tomllib.loads(f"value = {text}")["value"]
    except tomllib.TOMLDecodeError:
        return text


def _load_config_file(path: str | pathlib.Path) -> dict[str, Any]:
    """Load a TOML, YAML or JSON configuration file as a dictionary."""
    file_path = pathlib.Path(path)
    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        yaml = require("yaml", extra="yaml")
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: {exc}") from None
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ConfigError(
                f"{path}: YAML root must be a mapping, got "
                f"{type(loaded).__name__}"
            )
        return loaded

    if suffix == ".json":
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from None
        if not isinstance(loaded, dict):
            raise ConfigError(
                f"{path}: JSON root must be an object, got "
                f"{type(loaded).__name__}"
            )
        return loaded

    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from None


def _merge(base: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _assign(config: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    if len(keys) < 2 or not all(keys):
        raise ConfigError(f"--set needs section.key=value, got {dotted!r}")
    node = config
    for key in keys[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ConfigError(f"{dotted!r}: {key!r} is not a table")
        node = child
    node[keys[-1]] = value


def build_config(
    path: str | pathlib.Path | None = None,
    *,
    flags: dict[str, Any] | None = None,
    overrides: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Merge defaults, the config file, ``flags`` and ``--set`` overrides.

    Supports ``.toml``, ``.yaml`` / ``.yml`` and ``.json`` configuration files.
    ``flags`` maps dotted keys (``"train.epochs"``) to values; ``None``
    values are skipped.
    """
    config = copy.deepcopy(DEFAULTS)
    if path is not None:
        _merge(config, _load_config_file(path))
    for dotted, value in (flags or {}).items():
        if value is not None:
            _assign(config, dotted, value)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"--set needs section.key=value, got {item!r}")
        dotted, text = item.split("=", 1)
        _assign(config, dotted.strip(), parse_value(text.strip()))
    _validate(config)
    return config


def _validate(config: dict[str, Any]) -> None:
    unknown = sorted(set(config) - set(DEFAULTS))
    if unknown:
        raise ConfigError(f"unknown config sections {unknown}")
    for section in ("data", "loss", "train", "output"):
        extra = sorted(set(config[section]) - set(DEFAULTS[section]))
        if extra:
            raise ConfigError(f"unknown keys in [{section}]: {extra}")
    if not config["model"].get("spec"):
        raise ConfigError("model.spec is required (e.g. --spec lj)")
    if not config["data"].get("train"):
        raise ConfigError("data.train is required (e.g. --data train.xyz)")

    train = config["train"]
    if train["optimizer"] not in _OPTIMIZERS:
        raise ConfigError(
            f"train.optimizer must be one of {_OPTIMIZERS}, got "
            f"{train['optimizer']!r}"
        )
    if train["dtype"] not in _DTYPES:
        raise ConfigError(
            f"train.dtype must be one of {_DTYPES}, got {train['dtype']!r}"
        )
    if float(train["lr"]) <= 0.0:
        raise ConfigError("train.lr must be positive")
    if float(train["min_lr"]) < 0.0:
        raise ConfigError("train.min_lr must be non-negative")
    for key in (
        "epochs",
        "batch_size",
        "patience",
        "lbfgs_max_iter",
        "scheduler_patience",
        "scheduler_step_size",
    ):
        if int(train[key]) < 1:
            raise ConfigError(f"train.{key} must be at least 1")
    if float(train["weight_decay"]) < 0.0:
        raise ConfigError("train.weight_decay must be non-negative")
    if train["grad_clip"] is not None and float(train["grad_clip"]) <= 0.0:
        raise ConfigError("train.grad_clip must be positive")
    ema_decay = float(train["ema_decay"])
    if not 0.0 <= ema_decay < 1.0:
        raise ConfigError("train.ema_decay must be in [0, 1)")
    if train["scheduler"] is None:
        train["scheduler"] = "none"
    if train["scheduler"] not in _SCHEDULERS:
        raise ConfigError(
            f"train.scheduler must be one of {_SCHEDULERS}, got "
            f"{train['scheduler']!r}"
        )
    if not 0.0 < float(train["scheduler_factor"]) < 1.0:
        raise ConfigError("train.scheduler_factor must be in (0, 1)")
    if train["monitor"] not in _MONITORS:
        raise ConfigError(
            f"train.monitor must be one of {_MONITORS}, got "
            f"{train['monitor']!r}"
        )
    if float(train["min_delta"]) < 0.0:
        raise ConfigError("train.min_delta must be non-negative")
    if (
        train["early_stopping_lr"] is not None
        and float(train["early_stopping_lr"]) < 0.0
    ):
        raise ConfigError("train.early_stopping_lr must be non-negative")

    fraction = float(config["data"]["valid_fraction"])
    if not 0.0 <= fraction < 1.0:
        raise ConfigError("data.valid_fraction must be in [0, 1)")
    if fraction and config["data"]["valid"]:
        raise ConfigError("set data.valid or data.valid_fraction, not both")
    shift = config["data"].get("energy_shift")
    if shift is not None and shift != "auto" and not isinstance(shift, dict):
        raise ConfigError(
            "data.energy_shift must be 'auto', a {element: value} mapping, "
            f"or null, got {shift!r}"
        )

    loss = config["loss"]
    if loss["type"] not in _LOSS_TYPES:
        raise ConfigError(
            f"loss.type must be one of {_LOSS_TYPES}, got {loss['type']!r}"
        )
    delta = loss["huber_delta"]
    if isinstance(delta, dict):
        if any(float(v) <= 0.0 for v in delta.values()):
            raise ConfigError("loss.huber_delta values must be positive")
    elif float(delta) <= 0.0:
        raise ConfigError("loss.huber_delta must be positive")
    if any(float(loss[k]) < 0.0 for k in ("energy", "forces", "stress")):
        raise ConfigError("loss weights must be non-negative")
    if not any(float(loss[k]) > 0.0 for k in ("energy", "forces", "stress")):
        raise ConfigError("at least one loss weight must be positive")
    _schedule_keys = {"epoch", "energy", "forces", "stress"}
    for entry in loss["schedule"]:
        if not isinstance(entry, dict) or "epoch" not in entry:
            raise ConfigError(
                "each loss.schedule entry must be a table with an 'epoch' key"
            )
        extra = sorted(set(entry) - _schedule_keys)
        if extra:
            raise ConfigError(f"unknown keys in loss.schedule entry: {extra}")
        if int(entry["epoch"]) < 1:
            raise ConfigError("loss.schedule epoch must be at least 1")
        for key in ("energy", "forces", "stress"):
            if key in entry and float(entry[key]) < 0.0:
                raise ConfigError(
                    f"loss.schedule {key} weight must be non-negative"
                )
