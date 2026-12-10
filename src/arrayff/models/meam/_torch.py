"""Trainable torch module for MEAM.

The kernel runs on the torch backend and reads every continuous parameter
from ``element_parameters``, so energies and autodiff forces are
differentiable in them.  The reference density ``rho_ref`` is rebuilt from
the parameters inside the kernel, so it follows them during training.
"""

from __future__ import annotations

import dataclasses as dc
import math
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.meam_library import MEAMElement, MEAMFile
from arrayff.models._torch import TorchPotential
from arrayff.models.meam.meam import _CMAX, _CMIN, MEAM

__all__ = ["MEAMTorch", "TRAINABLE"]

#: Parameter groups :class:`MEAMTorch` can train.
TRAINABLE = (
    "alpha",
    "beta",
    "t",
    "esub",
    "asub",
    "re",
    "rozero",
    "cmin",
    "cmax",
)
#: Groups that must stay positive; they are stored as logarithms.
_POSITIVE = ("alpha", "esub", "asub", "re", "rozero")


def _nearest_factor(lattice: str) -> float:
    """``re / alat`` of the reference lattice."""
    if lattice == "fcc":
        return 1.0 / math.sqrt(2.0)
    if lattice == "bcc":
        return math.sqrt(3.0) / 2.0
    raise NotImplementedError(f"MEAM lattice {lattice!r} is not implemented")


class MEAMTorch(MEAM, TorchPotential):
    """MEAM as an ``nn.Module`` with trainable library parameters.

    Parameters
    ----------
    library, meam, elements:
        As for :class:`~arrayff.models.meam.MEAM`.
    trainable:
        Parameter groups to train, a subset of :data:`TRAINABLE`: per
        element ``alpha``, ``beta`` (4), ``t`` (``t1..t3``), ``esub``,
        ``asub``, ``re`` and ``rozero``; the screening bounds ``cmin`` and
        ``cmax`` per element triple.  The others are registered too but do
        not require gradients.  ``ibar``, ``Z`` and the reference lattice
        stay fixed.
    """

    def __init__(
        self,
        library: str | pathlib.Path,
        meam: str | pathlib.Path | None = None,
        elements: tuple[str, ...] | list[str] = ("Cu",),
        *,
        trainable: tuple[str, ...] | list[str] = TRAINABLE,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        unknown = sorted(set(trainable) - set(TRAINABLE))
        if unknown:
            raise ValueError(
                f"unknown MEAM parameter groups {unknown}; choose from "
                f"{TRAINABLE}"
            )
        nn.Module.__init__(self)
        MEAM.__init__(
            self,
            library,
            meam,
            elements,
            backend="torch",
            dtype=dtype,
            element_map=element_map,
        )
        self.trainable_groups = tuple(trainable)
        if {"cmin", "cmax"} & set(self.trainable_groups):
            # Trained bounds move the ellipse: prune on ``rc`` alone.
            self._prune_ellipse = False
        found = [self.library[name] for name in self.element_names]
        size = len(found)
        values: dict[str, np.ndarray] = {
            "alpha": np.array([e.alpha for e in found]),
            "beta": np.array([e.beta for e in found], dtype=float),
            "t": np.array([e.t[1:] for e in found], dtype=float),
            "esub": np.array([e.esub for e in found]),
            "asub": np.array([e.asub for e in found]),
            "re": np.array(
                [e.alat * _nearest_factor(e.lattice) for e in found]
            ),
            "rozero": np.array([e.rozero for e in found]),
        }
        cmin = np.full((size, size, size), _CMIN)
        cmax = np.full((size, size, size), _CMAX)
        for (lo, hi, c), value in self.file.cmin.items():
            cmin[lo, hi, c] = value
        for (lo, hi, c), value in self.file.cmax.items():
            cmax[lo, hi, c] = value
        if np.any(cmax <= cmin):
            raise ValueError("MEAM Cmax must exceed Cmin")
        values["cmin"] = cmin
        # Stored as log(Cmax - Cmin): Cmax - Cmin divides in the screening
        # switch, so training must not let the bounds meet or cross.
        values["cmax"] = cmax
        self.raw = nn.ParameterDict()
        for name, value in values.items():
            if name in _POSITIVE:
                if np.any(value <= 0.0):
                    raise ValueError(f"MEAM {name} must be positive")
                value = np.log(value)
            elif name == "cmax":
                value = np.log(cmax - cmin)
            self.raw[name] = nn.Parameter(
                torch.as_tensor(value, dtype=dtype),
                requires_grad=name in self.trainable_groups,
            )
        self.register_buffer(
            "_t0",
            torch.as_tensor([e.t[0] for e in found], dtype=dtype),
            persistent=False,
        )
        self._init_placement(dtype, device)

    # -- parameters ------------------------------------------------------------
    def _value(self, name: str) -> torch.Tensor:
        raw = self.raw[name]
        if name == "cmax":
            return self.raw["cmin"] + torch.exp(raw)
        return torch.exp(raw) if name in _POSITIVE else raw

    def _t(self) -> torch.Tensor:
        t1, t2, t3 = self._value("t").unbind(-1)
        if int(self.file.augt1):
            t1 = t1 + 0.6 * t3
        return torch.stack([self._t0.to(t1), t1, t2, t3], dim=-1)

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        params = dict(MEAM.element_parameters(self, elements))
        slots = [self._slot_of(int(z)) for z in elements]
        index = torch.as_tensor(slots, device=self._placement.device)
        for name in ("alpha", "beta", "esub", "asub", "re", "rozero"):
            params[name] = self._value(name)[index]
        params["t"] = self._t()[index]
        a = index[:, None, None]
        b = index[None, :, None]
        c = index[None, None, :]
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        params["cmin"] = self._value("cmin")[lo, hi, c]
        params["cmax"] = self._value("cmax")[lo, hi, c]
        return params

    # -- export ----------------------------------------------------------------
    def as_parameters(self) -> tuple[dict[str, MEAMElement], MEAMFile]:
        """The current values as ``(library elements, parameter file)``.

        The library holds only the module's elements; ``alat`` is
        recovered from ``re`` through the reference lattice.
        """
        values = {
            name: self._value(name).detach().cpu().numpy()
            for name in ("alpha", "beta", "t", "esub", "asub", "re", "rozero")
        }
        library: dict[str, MEAMElement] = {}
        for slot, name in enumerate(self.element_names):
            element = self.library[name]
            t = values["t"][slot]
            library[name] = dc.replace(
                element,
                alpha=float(values["alpha"][slot]),
                beta=tuple(float(v) for v in values["beta"][slot]),  # type: ignore[arg-type]
                alat=float(values["re"][slot])
                / _nearest_factor(element.lattice),
                esub=float(values["esub"][slot]),
                asub=float(values["asub"][slot]),
                t=(element.t[0], float(t[0]), float(t[1]), float(t[2])),
                rozero=float(values["rozero"][slot]),
            )
        size = len(self.element_names)
        cmin = self._value("cmin").detach().cpu().numpy()
        cmax = self._value("cmax").detach().cpu().numpy()
        file = dc.replace(self.file, cmin=dict(), cmax=dict())
        for lo in range(size):
            for hi in range(lo, size):
                for c in range(size):
                    file.cmin[(lo, hi, c)] = float(cmin[lo, hi, c])
                    file.cmax[(lo, hi, c)] = float(cmax[lo, hi, c])
        return library, file
