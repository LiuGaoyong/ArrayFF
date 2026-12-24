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
    sample_weights: Any = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    if loss_type == "mse":
        elem = residual**2
    elif loss_type == "mae":
        elem = residual.abs()
    elif loss_type == "huber":
        zeros = torch.zeros_like(residual)
        elem = F.huber_loss(residual, zeros, delta=delta, reduction="none")
    else:
        raise ValueError(
            f"loss.type must be one of {LOSS_TYPES}, got {loss_type!r}"
        )
    if sample_weights is None:
        return elem.mean()
    denom = sample_weights.sum()
    return (elem * sample_weights).sum() / torch.clamp(denom, min=1e-12)


def compute_residuals(
    out: dict[str, Any],
    batch: Sequence[Any],
    device: Any,
    *,
    per_atom_energy: bool = True,
) -> dict[str, Any]:
    """Per-quantity residuals (torch) of ``batch``; empty keys are omitted."""
    import torch

    dtype = out["energy"].dtype
    has_weights = any(
        float(getattr(ref, "weight", 1.0)) != 1.0 for ref in batch
    )
    result: dict[str, Any] = {}
    sample_weights: dict[str, Any] = {}
    if all(ref.energy is not None for ref in batch):
        targets = torch.tensor(
            [float(ref.energy) for ref in batch], dtype=dtype, device=device
        )
        diff = out["energy"] - targets
        if per_atom_energy:
            counts = torch.tensor(
                [len(ref.atoms) for ref in batch], dtype=dtype, device=device
            )
            diff = diff / counts
        result["energy"] = diff
        if has_weights:
            sample_weights["energy"] = torch.tensor(
                [float(getattr(ref, "weight", 1.0)) for ref in batch],
                dtype=dtype,
                device=device,
            )
    else:
        e_parts = [
            (
                (out["energy"][i] - ref.energy) / len(ref.atoms)
                if per_atom_energy
                else out["energy"][i] - ref.energy
            ).reshape(1)
            for i, ref in enumerate(batch)
            if ref.energy is not None
        ]
        if e_parts:
            result["energy"] = torch.cat(e_parts)
            if has_weights:
                sample_weights["energy"] = torch.tensor(
                    [
                        float(getattr(ref, "weight", 1.0))
                        for ref in batch
                        if ref.energy is not None
                    ],
                    dtype=dtype,
                    device=device,
                )

    if "forces" in out:
        if all(ref.forces is not None for ref in batch):
            ref_f = torch.cat(
                [ref.tensor("forces", device, dtype=dtype) for ref in batch]
            )
            result["forces"] = out["forces"].reshape(-1) - ref_f
            if has_weights:
                sample_weights["forces"] = torch.cat(
                    [
                        torch.full(
                            (len(ref.atoms) * 3,),
                            float(getattr(ref, "weight", 1.0)),
                            dtype=dtype,
                            device=device,
                        )
                        for ref in batch
                    ]
                )
        else:
            f_parts = []
            fw_parts = []
            start = 0
            for ref in batch:
                count = len(ref.atoms)
                if ref.forces is not None:
                    pred = out["forces"][start : start + count].reshape(-1)
                    f_parts.append(
                        pred - ref.tensor("forces", device, dtype=dtype)
                    )
                    if has_weights:
                        fw_parts.append(
                            torch.full(
                                (count * 3,),
                                float(getattr(ref, "weight", 1.0)),
                                dtype=dtype,
                                device=device,
                            )
                        )
                start += count
            if f_parts:
                result["forces"] = torch.cat(f_parts)
                if has_weights:
                    sample_weights["forces"] = torch.cat(fw_parts)

    if "stress" in out:
        indices = out.get("stress_indices")
        if indices is None:
            if all(ref.stress is not None for ref in batch):
                ref_s = torch.cat(
                    [
                        ref.tensor("stress", device, dtype=dtype)
                        for ref in batch
                    ]
                )
                result["stress"] = out["stress"].reshape(-1) - ref_s
                if has_weights:
                    sample_weights["stress"] = torch.cat(
                        [
                            torch.full(
                                (9,),
                                float(getattr(ref, "weight", 1.0)),
                                dtype=dtype,
                                device=device,
                            )
                            for ref in batch
                        ]
                    )
            else:
                s_parts = []
                sw_parts = []
                for i, ref in enumerate(batch):
                    if ref.stress is not None:
                        s_parts.append(
                            out["stress"][i].reshape(-1)
                            - ref.tensor("stress", device, dtype=dtype)
                        )
                        if has_weights:
                            sw_parts.append(
                                torch.full(
                                    (9,),
                                    float(getattr(ref, "weight", 1.0)),
                                    dtype=dtype,
                                    device=device,
                                )
                            )
                if s_parts:
                    result["stress"] = torch.cat(s_parts)
                    if has_weights:
                        sample_weights["stress"] = torch.cat(sw_parts)
        else:
            s_parts = []
            sw_parts = []
            for k, i in enumerate(indices):
                if batch[i].stress is not None:
                    s_parts.append(
                        out["stress"][k].reshape(-1)
                        - batch[i].tensor("stress", device, dtype=dtype)
                    )
                    if has_weights:
                        sw_parts.append(
                            torch.full(
                                (9,),
                                float(getattr(batch[i], "weight", 1.0)),
                                dtype=dtype,
                                device=device,
                            )
                        )
            if s_parts:
                result["stress"] = torch.cat(s_parts)
                if has_weights:
                    sample_weights["stress"] = torch.cat(sw_parts)

    if sample_weights:
        result["_weights"] = sample_weights
    return result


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
    sample_weights = residuals.get("_weights") or {}
    total = None
    for name, values in residuals.items():
        if name == "_weights":
            continue
        weight = float(active_weights.get(name, 0.0))
        if weight <= 0.0:
            continue
        term = weight * _error_mean(
            values,
            loss_type,
            _delta_for(huber_delta, name),
            sample_weights=sample_weights.get(name),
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
