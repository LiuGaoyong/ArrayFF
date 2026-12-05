"""Configuration of ``arrayff train``: defaults, TOML file, overrides.

Precedence, lowest first: :data:`DEFAULTS`, the TOML file, the dedicated
command-line flags (``--spec``, ``--epochs``, ...), then ``--set a.b=v``.
Paths are used as given (relative to the working directory).
"""

from __future__ import annotations

import copy
import pathlib
import tomllib
from typing import Any

from arrayff.core.exceptions import ArrayFFError

__all__ = ["DEFAULTS", "ConfigError", "build_config", "parse_value"]


class ConfigError(ArrayFFError, ValueError):
    """The training configuration is incomplete or inconsistent."""


#: Every section and key ``arrayff train`` reads.
DEFAULTS: dict[str, Any] = {
    "model": {"spec": None, "species": None, "frozen": []},
    "data": {
        "train": None,
        "valid": None,
        "valid_fraction": 0.0,
        "energy_key": "energy",
        "forces_key": "forces",
        "stress_key": "stress",
    },
    "loss": {"energy": 1.0, "forces": 10.0, "stress": 0.0},
    "train": {
        "optimizer": "adam",
        "lr": 1e-3,
        "epochs": 100,
        "batch_size": 8,
        "patience": 20,
        "seed": 0,
        "device": "cpu",
        "lbfgs_max_iter": 20,
    },
    "output": {"dir": "run", "export": None},
}

_OPTIMIZERS = ("adam", "lbfgs")


def parse_value(text: str) -> Any:
    """A TOML value (``3``, ``1e-3``, ``true``, ``[1, 8]``) or a string."""
    try:
        return tomllib.loads(f"value = {text}")["value"]
    except tomllib.TOMLDecodeError:
        return text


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
    """Merge defaults, the TOML file, ``flags`` and ``--set`` overrides.

    ``flags`` maps dotted keys (``"train.epochs"``) to values; ``None``
    values are skipped.
    """
    config = copy.deepcopy(DEFAULTS)
    if path is not None:
        text = pathlib.Path(path).read_text()
        try:
            _merge(config, tomllib.loads(text))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from None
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
    for key in ("epochs", "batch_size", "patience", "lbfgs_max_iter"):
        if int(train[key]) < 1:
            raise ConfigError(f"train.{key} must be at least 1")
    fraction = float(config["data"]["valid_fraction"])
    if not 0.0 <= fraction < 1.0:
        raise ConfigError("data.valid_fraction must be in [0, 1)")
    if fraction and config["data"]["valid"]:
        raise ConfigError("set data.valid or data.valid_fraction, not both")
    weights = config["loss"]
    if any(float(weights[k]) < 0.0 for k in ("energy", "forces", "stress")):
        raise ConfigError("loss weights must be non-negative")
    if not any(float(weights[k]) > 0.0 for k in ("energy", "forces", "stress")):
        raise ConfigError("at least one loss weight must be positive")
