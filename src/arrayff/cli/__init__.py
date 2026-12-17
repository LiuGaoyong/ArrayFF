"""``arrayff`` command line: ``train``, ``eval`` and ``export``.

::

    arrayff train config.toml --set train.epochs=200 --set train.lr=1e-3
    arrayff train --spec lj --data train.extxyz --epochs 50
    arrayff eval  run/best.pt --data test.extxyz
    arrayff export run/best.pt --out trained.json

PyTorch is imported only when a command runs; without it the commands
raise :class:`~arrayff.core.exceptions.MissingBackendError`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from arrayff.core.exceptions import ArrayFFError, MissingBackendError
from arrayff.core.optional import is_available

__all__ = ["main"]


def _require_torch() -> None:
    if not is_available("torch"):
        raise MissingBackendError(
            "arrayff train/eval/export need PyTorch; install it with "
            "`pip install arrayff[torch]`"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arrayff", description="Train and export arrayff force fields."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="fit a model to reference data")
    train.add_argument(
        "config", nargs="?", help="TOML, YAML or JSON configuration file"
    )
    train.add_argument("--spec", help="model spec, e.g. lj or reaxff+qeq")
    train.add_argument("--species", help="atomic numbers, e.g. 1,6,8")
    train.add_argument("--data", help="training structures (ase.io.read)")
    train.add_argument("--valid", help="validation structures")
    train.add_argument(
        "--energy-shift",
        help="per-species reference energy offset ('auto' or omit)",
    )
    train.add_argument("--epochs", type=int)
    train.add_argument("--lr", type=float)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--optimizer", choices=("adam", "adamw", "lbfgs"))
    train.add_argument("--loss-type", choices=("mse", "mae", "huber"))
    train.add_argument("--ema-decay", type=float)
    train.add_argument(
        "--scheduler", choices=("none", "plateau", "cosine", "step")
    )
    train.add_argument("--grad-clip", type=float)
    train.add_argument("--device")
    train.add_argument("--dtype", choices=("float64", "float32"))
    train.add_argument("--out", help="output directory (default: run)")
    train.add_argument(
        "--export",
        help="file or directory written from best.pt at the end",
    )
    train.add_argument(
        "--init-from",
        help="checkpoint whose weights initialise fine-tuning",
    )
    train.add_argument("--resume", help="checkpoint to continue from")
    train.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any field, e.g. --set loss.forces=5",
    )

    evaluate = commands.add_parser("eval", help="metrics of a checkpoint")
    evaluate.add_argument("checkpoint")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--batch-size", type=int)
    evaluate.add_argument("--device")
    evaluate.add_argument("--json", help="also write the metrics to this file")

    export = commands.add_parser("export", help="write trained parameters")
    export.add_argument("checkpoint")
    export.add_argument("--device")
    export.add_argument(
        "--out",
        required=True,
        action="append",
        help=(
            "file (.ffield, .meam, .uf3 or .json), directory (one file per "
            "trainable component), or COMPONENT=FILE (repeatable)"
        ),
    )
    return parser


def _export_path(values: list[str]) -> Any:
    """``--out`` values as one path or a ``{component: file}`` dict."""
    pairs = [v.partition("=") for v in values]
    if len(values) == 1 and not pairs[0][1]:
        return values[0]
    if not all(sep and name and path for name, sep, path in pairs):
        raise ValueError(
            f"several --out values must all be COMPONENT=FILE, got {values}"
        )
    return {name.strip(): path for name, _, path in pairs}


def _species(text: str | None) -> list[int] | None:
    if text is None:
        return None
    return [int(part) for part in text.replace(" ", "").split(",") if part]


def _train(args: argparse.Namespace) -> int:
    from arrayff.cli.config import build_config
    from arrayff.train import train

    flags: dict[str, Any] = {
        "model.spec": args.spec,
        "model.species": _species(args.species),
        "model.init_from": args.init_from,
        "data.train": args.data,
        "data.valid": args.valid,
        "data.energy_shift": args.energy_shift,
        "loss.type": args.loss_type,
        "train.epochs": args.epochs,
        "train.lr": args.lr,
        "train.batch_size": args.batch_size,
        "train.optimizer": args.optimizer,
        "train.ema_decay": args.ema_decay,
        "train.scheduler": args.scheduler,
        "train.grad_clip": args.grad_clip,
        "train.device": args.device,
        "train.dtype": args.dtype,
        "output.dir": args.out,
        "output.export": args.export,
    }
    config = build_config(args.config, flags=flags, overrides=args.set)
    summary = train(config, resume=args.resume)
    print(json.dumps(summary, indent=1))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from arrayff.train import (
        evaluate_model,
        load_structures,
        model_from_checkpoint,
    )

    model, checkpoint = model_from_checkpoint(
        args.checkpoint, device=args.device
    )
    config = checkpoint["config"]
    structures = load_structures(args.data, config["data"])
    size = (
        int(config["train"]["batch_size"])
        if args.batch_size is None
        else int(args.batch_size)
    )
    if size < 1:
        raise ValueError("batch_size must be at least 1")
    metrics = evaluate_model(model, structures, config["loss"], size)
    text = json.dumps(metrics, indent=1)
    print(text)
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(text + "\n")
    return 0


def _export(args: argparse.Namespace) -> int:
    from arrayff.io.export import export
    from arrayff.train import model_from_checkpoint

    model, _ = model_from_checkpoint(args.checkpoint, device=args.device)
    for path in export(model, _export_path(args.out)):
        print(path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit status."""
    args = _parser().parse_args(argv)
    commands = {"train": _train, "eval": _evaluate, "export": _export}
    try:
        _require_torch()
        return commands[args.command](args)
    except (
        ArrayFFError,
        ValueError,
        TypeError,
        KeyError,
        FileNotFoundError,
    ) as exc:
        print(f"arrayff {args.command}: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
