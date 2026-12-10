"""Loss functions and dynamic loss-coefficient scheduling.

Inspired by NequIP's ``EnergyForceLoss``, ``HuberLoss`` and
``LossCoeffScheduler``: supports MSE, MAE and Huber error functions,
per-atom or total energy normalisation, and epoch-based loss-weight schedules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "LOSS_TYPES",
    "LossCoeffScheduler",
    "compute_loss",
    "compute_residuals",
]

LOSS_TYPES = ("mse", "mae", "huber")


def _delta_for(huber_delta: float | Mapping[str, float], name: str) -> float:
    if isinstance(huber_delta, Mapping):
        return float(huber_delta.get(name, huber_delta.get("default", 0.01)))
    return float(huber_delta)


def _error_mean(
    residual: Any,
    loss_type: str,
    delta: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    if loss_type == "mse":
        return (residual**2).mean()
    if loss_type == "mae":
        return residual.abs().mean()
    if loss_type == "huber":
        zeros = torch.zeros_like(residual)
        return F.huber_loss(residual, zeros, delta=delta, reduction="mean")
    raise ValueError(
        f"loss.type must be one of {LOSS_TYPES}, got {loss_type!r}"
    )


def compute_residuals(
    out: dict[str, Any],
    batch: Sequence[Any],
    device: Any,
    *,
    per_atom_energy: bool = True,
) -> dict[str, Any]:
    """Per-quantity residuals (torch) of ``batch``; empty keys are omitted."""
    import torch

    residual: dict[str, list[Any]] = {"energy": [], "forces": [], "stress": []}
    start = 0
    for index, ref in enumerate(batch):
        count = len(ref.atoms)
        if ref.energy is not None:
            diff = out["energy"][index] - ref.energy
            value = diff / count if per_atom_energy else diff
            residual["energy"].append(value.reshape(1))
        if ref.forces is not None and "forces" in out:
            predicted = out["forces"][start : start + count].reshape(-1)
            residual["forces"].append(predicted - ref.tensor("forces", device))
        if ref.stress is not None and "stress" in out:
            predicted = out["stress"][index].reshape(-1)
            residual["stress"].append(predicted - ref.tensor("stress", device))
        start += count
    return {name: torch.cat(parts) for name, parts in residual.items() if parts}


def compute_loss(
    residuals: dict[str, Any],
    loss_cfg: Mapping[str, Any],
    *,
    weights: Mapping[str, float] | None = None,
) -> Any:
    """Weighted sum of per-quantity losses (MSE / MAE / Huber)."""
    active_weights = weights if weights is not None else loss_cfg
    loss_type = str(loss_cfg.get("type", "mse")).lower()
    huber_delta = loss_cfg.get("huber_delta", 0.01)
    total = None
    for name, values in residuals.items():
        weight = float(active_weights.get(name, 0.0))
        if weight <= 0.0:
            continue
        term = weight * _error_mean(
            values, loss_type, _delta_for(huber_delta, name)
        )
        total = term if total is None else total + term
    if total is None:
        raise ValueError(
            "no reference data matches a positive loss weight; check the "
            "data keys and [loss]"
        )
    return total


class LossCoeffScheduler:
    """Piecewise-constant epoch schedule for energy/forces/stress weights.

    Each schedule entry is a dict such as
    ``{"epoch": 50, "energy": 10.0, "forces": 1.0}``; entries take effect
    when ``epoch >= entry["epoch"]`` in ascending epoch order.
    """

    def __init__(
        self,
        base_weights: Mapping[str, float],
        schedule: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.base = {
            k: float(base_weights.get(k, 0.0))
            for k in ("energy", "forces", "stress")
        }
        self.milestones = sorted(
            (dict(entry) for entry in schedule),
            key=lambda item: int(item["epoch"]),
        )

    def weights_for(self, epoch: int) -> dict[str, float]:
        weights = dict(self.base)
        for entry in self.milestones:
            if epoch >= int(entry["epoch"]):
                for key in ("energy", "forces", "stress"):
                    if key in entry:
                        weights[key] = float(entry[key])
        return weights
