"""Exponential Moving Average (EMA) of trainable model weights.

Follows the NequIP ``EMALightningModule`` convention: a shadow copy of every
trainable parameter is updated after each optimiser step with optional
warm-start effective decay ``min(decay, (1 + n) / (10 + n))``, and applied via
:meth:`average_parameters` during validation, best-checkpoint saving and export.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["ExponentialMovingAverage"]


class ExponentialMovingAverage:
    """Shadow-weight exponential moving average for a ``torch.nn.Module``."""

    def __init__(
        self,
        model: Any,
        decay: float,
        *,
        use_num_updates: bool = True,
    ) -> None:
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), got {decay!r}")
        self.decay = float(decay)
        self.use_num_updates = bool(use_num_updates)
        self.num_updates = 0
        self.shadow: dict[str, Any] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _effective_decay(self) -> float:
        if not self.use_num_updates:
            return self.decay
        return min(
            self.decay,
            (1.0 + self.num_updates) / (10.0 + self.num_updates),
        )

    def update(self, model: Any) -> None:
        """Update shadow weights from ``model``'s current parameters."""
        import torch

        self.num_updates += 1
        decay = self._effective_decay()
        one_minus = 1.0 - decay
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                shadow = self.shadow.get(name)
                if shadow is None:
                    self.shadow[name] = param.detach().clone()
                else:
                    if (
                        shadow.device != param.device
                        or shadow.dtype != param.dtype
                    ):
                        shadow = shadow.to(
                            device=param.device, dtype=param.dtype
                        )
                        self.shadow[name] = shadow
                    shadow.mul_(decay).add_(param.detach(), alpha=one_minus)

    @contextmanager
    def average_parameters(self, model: Any) -> Iterator[None]:
        """Temporarily swap ``model`` parameters with the EMA shadow weights."""
        import torch

        backup: dict[str, Any] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    shadow = self.shadow[name]
                    if (
                        shadow.device != param.device
                        or shadow.dtype != param.dtype
                    ):
                        shadow = shadow.to(
                            device=param.device, dtype=param.dtype
                        )
                        self.shadow[name] = shadow
                    param.copy_(shadow)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "use_num_updates": self.use_num_updates,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.use_num_updates = bool(state.get("use_num_updates", True))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = {
            name: tensor.detach().clone()
            for name, tensor in state["shadow"].items()
        }
