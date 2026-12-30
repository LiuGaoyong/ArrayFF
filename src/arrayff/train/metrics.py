"""Evaluation metrics (loss, MAE, RMSE) for ArrayFF training."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

import numpy as np

from arrayff.train.data import Reference
from arrayff.train.ema import ExponentialMovingAverage
from arrayff.train.losses import compute_loss, compute_residuals

__all__ = ["evaluate_model", "predict_batch"]


def predict_batch(
    model: Any, batch: Sequence[Reference], weights: Mapping[str, float]
) -> dict[str, Any]:
    want_forces = float(weights.get("forces", 0.0)) > 0.0
    want_stress = float(weights.get("stress", 0.0)) > 0.0 and any(
        ref.stress is not None for ref in batch
    )
    if not want_stress:
        return model(
            [ref.atoms for ref in batch], forces=want_forces, stress=False
        )
    periodic_idx = [
        i
        for i, ref in enumerate(batch)
        if ref.atoms.cell.rank == 3 and bool(ref.atoms.pbc.any())
    ]
    if len(periodic_idx) == len(batch):
        return model(
            [ref.atoms for ref in batch], forces=want_forces, stress=True
        )
    out = model([ref.atoms for ref in batch], forces=want_forces, stress=False)
    stress_idx = [i for i in periodic_idx if batch[i].stress is not None]
    if stress_idx:
        s_out = model(
            [batch[i].atoms for i in stress_idx], forces=False, stress=True
        )
        out = dict(out)
        out["stress"] = s_out["stress"]
        out["stress_indices"] = stress_idx
    return out


def evaluate_model(
    model: Any,
    structures: list[Reference],
    loss_cfg: Mapping[str, Any],
    batch_size: int,
    *,
    weights: Mapping[str, float] | None = None,
    ema: ExponentialMovingAverage | None = None,
) -> dict[str, float]:
    """Return loss and MAE/RMSE of every quantity with a reference."""
    import torch

    active_weights = weights if weights is not None else loss_cfg
    per_atom = bool(loss_cfg.get("per_atom_energy", True))
    device = model._placement.device
    model.eval()
    collected: dict[str, list[np.ndarray]] = {}
    loss_total, count = 0.0, 0
    want_f = float(active_weights.get("forces", 0.0)) > 0.0
    want_s = float(active_weights.get("stress", 0.0)) > 0.0
    has_external_batch = any(
        hasattr(c, "forward_batch") for c in model.components
    )
    needs_grad = has_external_batch or (
        (want_f or want_s)
        and not all(
            model._analytic(c, want_f, want_s) for c in model.components
        )
    )
    grad_ctx = torch.enable_grad if needs_grad else torch.no_grad
    ctx = ema.average_parameters(model) if ema is not None else nullcontext()
    with ctx:
        for start in range(0, len(structures), batch_size):
            batch = structures[start : start + batch_size]
            with grad_ctx():
                out = predict_batch(model, batch, active_weights)
            residuals = compute_residuals(
                out, batch, device, per_atom_energy=per_atom
            )
            try:
                loss = float(
                    compute_loss(
                        residuals, loss_cfg, weights=active_weights
                    ).detach()
                )
            except ValueError:
                loss = None
            if loss is not None:
                loss_total += loss * len(batch)
                count += len(batch)
            for name, values in residuals.items():
                if name == "_weights":
                    continue
                collected.setdefault(name, []).append(
                    values.detach().cpu().numpy()
                )
    metrics: dict[str, float] = {
        "loss": loss_total / count if count > 0 else math.nan
    }
    for name in ("energy", "forces", "stress"):
        if name not in collected:
            continue
        values = np.concatenate(collected[name])
        metrics[f"{name}_mae"] = float(np.mean(np.abs(values)))
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(values**2)))
    return metrics
