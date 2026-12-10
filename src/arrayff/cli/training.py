"""Backwards-compatible entry points for :mod:`arrayff.train`."""

from __future__ import annotations

from arrayff.train.data import Reference, load_structures
from arrayff.train.metrics import evaluate_model
from arrayff.train.trainer import (
    CHECKPOINT_VERSION,
    Trainer,
    build_model,
    load_checkpoint,
    model_from_checkpoint,
    save_checkpoint,
    train,
)

__all__ = [
    "CHECKPOINT_VERSION",
    "Reference",
    "Trainer",
    "build_model",
    "evaluate_model",
    "load_checkpoint",
    "load_structures",
    "model_from_checkpoint",
    "save_checkpoint",
    "train",
]
