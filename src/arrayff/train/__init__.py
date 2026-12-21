"""Training engine for ArrayFF force fields."""

from __future__ import annotations

from arrayff.train.data import (
    Reference,
    fit_energy_shifts,
    load_structures,
    normalize_energy_shift,
    split_structures,
)
from arrayff.train.ema import ExponentialMovingAverage
from arrayff.train.losses import (
    LOSS_TYPES,
    LossCoeffScheduler,
    compute_loss,
    compute_residuals,
)
from arrayff.train.metrics import evaluate_model, predict_batch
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
    "LOSS_TYPES",
    "ExponentialMovingAverage",
    "LossCoeffScheduler",
    "Reference",
    "Trainer",
    "build_model",
    "compute_loss",
    "compute_residuals",
    "evaluate_model",
    "fit_energy_shifts",
    "load_checkpoint",
    "load_structures",
    "model_from_checkpoint",
    "normalize_energy_shift",
    "predict_batch",
    "save_checkpoint",
    "split_structures",
    "train",
]
