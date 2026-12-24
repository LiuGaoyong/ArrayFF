"""Training engine for ArrayFF force fields (inspired by NequIP).

Supports:

* training from scratch and fine-tuning from an existing checkpoint
  (``init_from``) or pre-existing parameter file, as well as full state
  resumption (``resume``);
* ``adam``, ``adamw`` (with ``weight_decay``) and ``lbfgs`` optimisers;
* learning-rate schedulers (``plateau`` / ``ReduceLROnPlateau``, ``cosine`` /
  ``CosineAnnealingLR``, ``step`` / ``StepLR``);
* Exponential Moving Average (EMA) of model weights;
* gradient norm clipping (``grad_clip``);
* MSE, MAE and Huber losses with optional dynamic loss-coefficient scheduling;
* configurable monitored metric, ``min_delta``, patience and
  ``early_stopping_lr``.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

from arrayff.train.data import (
    Reference,
    fit_energy_shifts,
    load_structures,
    normalize_energy_shift,
    split_structures,
)
from arrayff.train.ema import ExponentialMovingAverage
from arrayff.train.losses import (
    LossCoeffScheduler,
    compute_loss,
    compute_residuals,
)
from arrayff.train.metrics import evaluate_model, predict_batch

__all__ = [
    "CHECKPOINT_VERSION",
    "Trainer",
    "build_model",
    "load_checkpoint",
    "model_from_checkpoint",
    "save_checkpoint",
    "train",
]

#: Current checkpoint schema version (v1 checkpoints remain loadable).
CHECKPOINT_VERSION = 2
_COMPATIBLE_VERSIONS = (1, 2)


# -- model helpers ------------------------------------------------------------
def _species(config: dict[str, Any], structures: list[Reference]) -> list[int]:
    species = config["model"].get("species")
    if species:
        return sorted(int(z) for z in species)
    numbers = {int(z) for ref in structures for z in ref.atoms.numbers}
    return sorted(numbers)


def _int_keys(value: Any) -> Any:
    """Turn digit string keys into ints (TOML/JSON table keys are strings)."""
    if isinstance(value, dict):
        return {
            (int(k) if isinstance(k, str) and k.isdigit() else k): _int_keys(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_int_keys(v) for v in value]
    return value


def _model_options(config: dict[str, Any]) -> dict[str, Any]:
    """Component options: every ``[model.<name>]`` table and extra keys."""
    reserved = {"spec", "species", "frozen", "init_from"}
    return {
        k: _int_keys(v) for k, v in config["model"].items() if k not in reserved
    }


def _resolve_dtype(name: Any) -> Any:
    import torch

    if isinstance(name, torch.dtype):
        return name
    mapping = {"float64": torch.float64, "float32": torch.float32}
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(
            f"train.dtype must be one of {tuple(mapping)}, got {name!r}"
        )
    return mapping[key]


def build_model(config: dict[str, Any], species: list[int]) -> Any:
    from arrayff.interfaces.torch import TorchModel

    dtype = _resolve_dtype(config["train"].get("dtype", "float64"))
    model = TorchModel(
        config["model"]["spec"],
        species=species,
        frozen=tuple(config["model"].get("frozen") or ()),
        dtype=dtype,
        **_model_options(config),
    )
    return model.to(config["train"]["device"])


def _uses_pqeq(config: dict[str, Any]) -> bool:
    """Whether config trains PQEq with ``implicit = false``."""
    from arrayff.models.registry import parse_spec

    names = parse_spec(config["model"]["spec"])
    frozen = set(config["model"].get("frozen") or ())
    if "pqeq" not in names or "pqeq" in frozen:
        return False
    options = config["model"].get("pqeq") or {}
    return not bool(options.get("implicit", True))


def _export_target(
    value: Any, output: pathlib.Path
) -> str | dict[str, pathlib.Path] | None:
    def resolve(path: Any) -> pathlib.Path:
        p = pathlib.Path(str(path))
        return p if p.is_absolute() else output / p

    if not value:
        return None
    if isinstance(value, dict):
        return {str(name): resolve(path) for name, path in value.items()}
    text = str(value)
    resolved = str(resolve(text))
    if text.endswith(("/", "\\")):
        resolved += "/"
    return resolved


# -- checkpoints --------------------------------------------------------------
def save_checkpoint(
    path: pathlib.Path,
    model: Any,
    optimizer: Any,
    config: dict[str, Any],
    species: list[int],
    epoch: int,
    best: float,
    stale: int,
    *,
    rng: random.Random | None = None,
    scheduler: Any = None,
    ema: ExponentialMovingAverage | None = None,
    use_ema_weights: bool = False,
) -> None:
    import torch

    ctx = (
        ema.average_parameters(model)
        if use_ema_weights and ema is not None
        else nullcontext()
    )
    with ctx:
        model_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
    shifts = getattr(model, "energy_shift", None) or {}
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "config": config,
            "species": species,
            "model": model_state,
            "energy_shift": dict(shifts),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "ema": None if ema is None else ema.state_dict(),
            "epoch": epoch,
            "best": best,
            "stale": stale,
            "rng": None if rng is None else list(rng.getstate()),
        },
        path,
    )


def _rng_state(state: list[Any]) -> tuple[Any, ...]:
    version, internal, gauss = state
    return (int(version), tuple(int(x) for x in internal), gauss)


def load_checkpoint(path: str | pathlib.Path) -> dict[str, Any]:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("version") not in _COMPATIBLE_VERSIONS:
        raise ValueError(f"{path}: not an arrayff checkpoint")
    return checkpoint


def model_from_checkpoint(
    path: str | pathlib.Path,
    *,
    device: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Return the model stored in ``path`` and its checkpoint dictionary."""
    checkpoint = load_checkpoint(path)
    config = checkpoint["config"]
    if device is not None:
        config = {**config, "train": {**config["train"], "device": device}}
    model = build_model(config, checkpoint["species"])
    model.load_state_dict(checkpoint["model"])
    shifts = checkpoint.get("energy_shift")
    if shifts and hasattr(model, "set_energy_shift"):
        model.set_energy_shift(shifts)
    return model, checkpoint


# -- optimiser & scheduler ----------------------------------------------------
def _build_optimizer(model: Any, train_cfg: dict[str, Any]) -> Any:
    import torch

    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        names = list(getattr(model, "trainable", {}).keys())
        raise ValueError(
            "the model has no trainable parameters "
            f"(trainable components: {names or 'none'}); check model.spec "
            "and model.frozen"
        )
    name = str(train_cfg["optimizer"]).lower()
    lr = float(train_cfg["lr"])
    wd = float(train_cfg.get("weight_decay", 0.0))
    if name == "lbfgs":
        return torch.optim.LBFGS(
            parameters,
            lr=lr,
            max_iter=int(train_cfg["lbfgs_max_iter"]),
            line_search_fn="strong_wolfe",
        )
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=wd)
    return torch.optim.Adam(parameters, lr=lr, weight_decay=wd)


def _build_scheduler(optimizer: Any, train_cfg: dict[str, Any]) -> Any:
    import torch

    kind = str(train_cfg.get("scheduler", "none")).lower()
    if kind == "none":
        return None
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(train_cfg.get("scheduler_factor", 0.5)),
            patience=int(train_cfg.get("scheduler_patience", 10)),
            min_lr=min_lr,
        )
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(train_cfg["epochs"])),
            eta_min=min_lr,
        )
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(train_cfg.get("scheduler_step_size", 50)),
            gamma=float(train_cfg.get("scheduler_factor", 0.5)),
        )
    raise ValueError(f"unknown scheduler {kind!r}")


def _current_lr(optimizer: Any) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _batches(
    structures: list[Reference], size: int, rng: random.Random | None
) -> list[list[Reference]]:
    order = list(range(len(structures)))
    if rng is not None:
        rng.shuffle(order)
    return [
        [structures[i] for i in order[start : start + size]]
        for start in range(0, len(order), size)
    ]


def _log(message: str, stream: Any) -> None:
    print(message, file=stream, flush=True)


class Trainer:
    """Configurable trainer for :class:`~arrayff.interfaces.torch.TorchModel`.

    Parameters
    ----------
    config:
        Merged configuration dictionary (see ``arrayff.cli.config``).
    model:
        Optional pre-built :class:`TorchModel` (built from ``config`` when
        omitted).
    stream:
        Text stream for progress logs (defaults to ``sys.stdout``).
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        model: Any = None,
        train_structures: Sequence[Reference] | None = None,
        valid_structures: Sequence[Reference] | None = None,
        stream: Any = None,
    ) -> None:
        import sys

        self.config = config
        self._explicit_model = model
        self._train_structures = (
            None if train_structures is None else list(train_structures)
        )
        self._valid_structures = (
            None if valid_structures is None else list(valid_structures)
        )
        self.stream = sys.stdout if stream is None else stream

    def _step(
        self,
        model: Any,
        optimizer: Any,
        batch: Sequence[Reference],
        loss_cfg: dict[str, Any],
        weights: dict[str, float],
        *,
        lbfgs: bool,
        grad_clip: float | None,
        ema: ExponentialMovingAverage | None,
    ) -> float:
        import torch

        device = model._placement.device
        per_atom = bool(loss_cfg.get("per_atom_energy", True))
        trainable = (
            [p for p in model.parameters() if p.requires_grad]
            if grad_clip is not None
            else ()
        )

        def closure() -> Any:
            optimizer.zero_grad()
            out = predict_batch(model, batch, weights)
            residuals = compute_residuals(
                out, batch, device, per_atom_energy=per_atom
            )
            loss = compute_loss(residuals, loss_cfg, weights=weights)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            return loss

        model.train()
        if lbfgs:
            value = float(optimizer.step(closure).detach())
        else:
            loss = closure()
            optimizer.step()
            value = float(loss.detach())
        if ema is not None:
            ema.update(model)
        return value

    def fit(
        self,
        *,
        resume: str | pathlib.Path | None = None,
        init_from: str | pathlib.Path | None = None,
    ) -> dict[str, Any]:
        """Run training and return a summary dictionary."""
        import torch

        config = self.config
        data, loss_cfg, options = (
            config["data"],
            config["loss"],
            config["train"],
        )
        seed = int(options["seed"])
        torch.manual_seed(seed)
        rng = random.Random(seed)

        if self._train_structures is not None:
            structures = list(self._train_structures)
            if self._valid_structures is not None:
                train_set = structures
                valid_set = list(self._valid_structures)
            elif data.get("valid"):
                train_set = structures
                valid_set = load_structures(data["valid"], data)
            else:
                train_set, valid_set = split_structures(
                    structures, float(data.get("valid_fraction", 0.0)), seed
                )
        else:
            structures = load_structures(data["train"], data)
            if self._valid_structures is not None:
                train_set = structures
                valid_set = list(self._valid_structures)
            elif data.get("valid"):
                train_set = structures
                valid_set = load_structures(data["valid"], data)
            else:
                train_set, valid_set = split_structures(
                    structures, float(data["valid_fraction"]), seed
                )
        species = _species(config, train_set + valid_set)
        model = (
            self._explicit_model.to(options["device"])
            if self._explicit_model is not None
            else build_model(config, species)
        )

        output = pathlib.Path(config["output"]["dir"])
        target = _export_target(config["output"].get("export"), output)
        if target is not None:
            from arrayff.io.export import export_targets

            export_targets(model, target)

        model.cache_structures(len(train_set) + len(valid_set))

        init_ckpt = init_from or config["model"].get("init_from")
        if init_ckpt is not None and resume is not None:
            raise ValueError("cannot use both resume and init_from together")
        if init_ckpt is not None:
            ckpt = load_checkpoint(init_ckpt)
            model.load_state_dict(ckpt["model"])
            if ckpt.get("energy_shift") and hasattr(model, "set_energy_shift"):
                model.set_energy_shift(ckpt["energy_shift"])
            _log(
                f"initialised weights from {init_ckpt} for fine-tuning",
                self.stream,
            )

        shift_cfg = data.get("energy_shift")
        if resume is None and shift_cfg and hasattr(model, "set_energy_shift"):
            if shift_cfg == "auto":
                shifts = fit_energy_shifts(train_set)
                model.set_energy_shift(shifts)
                _log(f"energy_shift (auto): {shifts}", self.stream)
            elif isinstance(shift_cfg, dict):
                shifts = normalize_energy_shift(shift_cfg)
                model.set_energy_shift(shifts)
                _log(f"energy_shift: {shifts}", self.stream)

        optimizer = _build_optimizer(model, options)
        scheduler = _build_scheduler(optimizer, options)
        lbfgs = str(options["optimizer"]).lower() == "lbfgs"
        grad_clip_raw = options.get("grad_clip")
        grad_clip = None if grad_clip_raw is None else float(grad_clip_raw)
        ema_decay = float(options.get("ema_decay", 0.0))
        ema = (
            ExponentialMovingAverage(
                model,
                ema_decay,
                use_num_updates=bool(options.get("ema_use_num_updates", True)),
            )
            if ema_decay > 0.0
            else None
        )
        coeff_scheduler = LossCoeffScheduler(
            loss_cfg, loss_cfg.get("schedule") or ()
        )

        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(config, indent=1))
        start, best, stale = 0, math.inf, 0
        if resume is not None:
            checkpoint = load_checkpoint(resume)
            model.load_state_dict(checkpoint["model"])
            if checkpoint.get("energy_shift") and hasattr(
                model, "set_energy_shift"
            ):
                model.set_energy_shift(checkpoint["energy_shift"])
            if checkpoint.get("optimizer") is not None:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if (
                scheduler is not None
                and checkpoint.get("scheduler") is not None
            ):
                scheduler.load_state_dict(checkpoint["scheduler"])
            if ema is not None and checkpoint.get("ema") is not None:
                ema.load_state_dict(checkpoint["ema"])
            start = int(checkpoint["epoch"])
            best = float(checkpoint["best"])
            stale = int(checkpoint["stale"])
            state = checkpoint.get("rng")
            if state is not None:
                rng.setstate(_rng_state(state))
            else:
                rng = random.Random(seed + start)
            _log(f"resumed from {resume} at epoch {start}", self.stream)

        if _uses_pqeq(config) and float(loss_cfg["forces"]) > 0.0:
            _log(
                "note: PQEq force gradients with respect to the parameters "
                "are zero with implicit = false (the forces depend on them "
                "only through the relaxed charges and shells)",
                self.stream,
            )
        _log(
            f"{len(train_set)} training, {len(valid_set)} validation "
            f"structures; species {species}",
            self.stream,
        )

        log_path = output / "log.csv"
        columns: list[str] | None = None
        if resume is not None and log_path.exists():
            with log_path.open() as handle:
                columns = next(csv.reader(handle), None)

        epochs = int(options["epochs"])
        patience = int(options["patience"])
        monitor = str(options.get("monitor", "loss"))
        min_delta = float(options.get("min_delta", 0.0))
        early_lr_raw = options.get("early_stopping_lr")
        early_lr = None if early_lr_raw is None else float(early_lr_raw)
        sched_kind = str(options.get("scheduler", "none")).lower()

        stopped = False
        epoch = start
        prev_weights: dict[str, float] | None = (
            coeff_scheduler.weights_for(start) if start > 0 else None
        )
        eval_set = valid_set or train_set
        prefix = "valid" if valid_set else "train_eval"
        scheduled_cols: list[str] = []
        for qty, attr in (
            ("energy", "energy"),
            ("forces", "forces"),
            ("stress", "stress"),
        ):
            has_ref = any(getattr(ref, attr) is not None for ref in eval_set)
            if not has_ref:
                continue
            ever_active = float(coeff_scheduler.base.get(qty, 0.0)) > 0.0 or (
                any(
                    float(stage.get(qty, 0.0)) > 0.0
                    for stage in coeff_scheduler.milestones
                )
            )
            if ever_active:
                scheduled_cols.extend(
                    [f"{prefix}_{qty}_mae", f"{prefix}_{qty}_rmse"]
                )

        for epoch in range(start + 1, epochs + 1):
            weights = coeff_scheduler.weights_for(epoch)
            if (
                monitor == "loss"
                and prev_weights is not None
                and weights != prev_weights
            ):
                best = math.inf
                stale = 0
            prev_weights = weights
            losses = [
                self._step(
                    model,
                    optimizer,
                    batch,
                    loss_cfg,
                    weights,
                    lbfgs=lbfgs,
                    grad_clip=grad_clip,
                    ema=ema,
                )
                * len(batch)
                for batch in _batches(
                    train_set, int(options["batch_size"]), rng
                )
            ]
            row: dict[str, Any] = {
                "epoch": epoch,
                "lr": _current_lr(optimizer),
                "train_loss": sum(losses) / len(train_set),
            }
            monitored = evaluate_model(
                model,
                valid_set or train_set,
                loss_cfg,
                int(options["batch_size"]),
                weights=weights,
                ema=ema,
            )
            prefix = "valid" if valid_set else "train_eval"
            row.update({f"{prefix}_{k}": v for k, v in monitored.items()})
            if monitor not in monitored:
                raise KeyError(
                    f"train.monitor={monitor!r} not in evaluated metrics "
                    f"{sorted(monitored)}"
                )
            score = monitored[monitor]
            if scheduler is not None:
                if sched_kind == "plateau":
                    scheduler.step(score)
                else:
                    scheduler.step()

            if score < best - min_delta:
                best, stale = score, 0
                save_checkpoint(
                    output / "best.pt",
                    model,
                    optimizer,
                    config,
                    species,
                    epoch,
                    best,
                    stale,
                    rng=rng,
                    scheduler=scheduler,
                    ema=ema,
                    use_ema_weights=ema is not None,
                )
            else:
                stale += 1
            save_checkpoint(
                output / "last.pt",
                model,
                optimizer,
                config,
                species,
                epoch,
                best,
                stale,
                rng=rng,
                scheduler=scheduler,
                ema=ema,
                use_ema_weights=False,
            )
            if columns is None:
                columns = list(row)
                for extra_col in scheduled_cols:
                    if extra_col not in columns:
                        columns.append(extra_col)
                with log_path.open("w", newline="") as handle:
                    csv.writer(handle).writerow(columns)
            with log_path.open("a", newline="") as handle:
                csv.writer(handle).writerow([row.get(c, "") for c in columns])
            _log(
                " ".join(
                    f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in row.items()
                ),
                self.stream,
            )
            if stale >= patience:
                _log(
                    f"early stop: no improvement for {patience} epochs",
                    self.stream,
                )
                stopped = True
                break
            if early_lr is not None and _current_lr(optimizer) <= early_lr:
                _log(
                    f"early stop: lr {_current_lr(optimizer):.3e} <= "
                    f"{early_lr:.3e}",
                    self.stream,
                )
                stopped = True
                break

        summary: dict[str, Any] = {
            "epoch": epoch,
            "best": best,
            "stopped_early": stopped,
            "checkpoints": [str(output / "best.pt"), str(output / "last.pt")],
            "exported": [],
        }
        if target is not None and (output / "best.pt").exists():
            from arrayff.io.export import export

            best_model, _ = model_from_checkpoint(output / "best.pt")
            summary["exported"] = [str(p) for p in export(best_model, target)]
            _log(f"exported {', '.join(summary['exported'])}", self.stream)
        return summary


def train(
    config: dict[str, Any],
    *,
    resume: str | pathlib.Path | None = None,
    init_from: str | pathlib.Path | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Run the training described by ``config``; returns a summary."""
    return Trainer(config, stream=stream).fit(
        resume=resume, init_from=init_from
    )
