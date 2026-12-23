"""Trainable torch module for MEAM.

The kernel runs on the torch backend and reads every continuous parameter
from ``element_parameters``, so energies and autodiff forces are
differentiable in them.  The reference density ``rho_ref`` is rebuilt from
the parameters inside the kernel, so it follows them during training.
"""

from __future__ import annotations

import dataclasses as dc
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.io.meam_library import MEAMElement, MEAMFile
from arrayff.models._torch import TorchPotential
from arrayff.models.meam._reference import _lattice_spec
from arrayff.models.meam.meam import _CMAX, _CMIN, MEAM, _nearest_factor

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


def _screen_2nn_torch(
    cref: float, nscr: int, cmin: torch.Tensor, cmax: torch.Tensor
) -> torch.Tensor:
    """Differentiable reference-crystal 2NN screening factor ``S_2nn``."""
    if nscr <= 0:
        return cmin * 0.0
    x = torch.clamp((cref - cmin) / (cmax - cmin), 0.0, 1.0)
    tail = 1.0 - x
    inner = 1.0 - tail * tail * tail * tail
    s = inner * inner
    return s**nscr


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

    _t0: torch.Tensor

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
            "alpha": np.array(
                [
                    float(
                        self._lookup_pair(self.file.alpha_pair, s, s, e.alpha)
                    )
                    for s, e in enumerate(found)
                ]
            ),
            "beta": np.array([e.beta for e in found], dtype=float),
            "t": np.array([e.t[1:] for e in found], dtype=float),
            "esub": np.array(
                [
                    float(self._lookup_pair(self.file.ec, s, s, e.esub))
                    for s, e in enumerate(found)
                ]
            ),
            "asub": np.array([e.asub for e in found]),
            "re": np.array(
                [
                    float(
                        self._lookup_pair(
                            self.file.re,
                            s,
                            s,
                            e.alat * _nearest_factor(e.lattice),
                        )
                    )
                    for s, e in enumerate(found)
                ]
            ),
            "rozero": np.array(
                [
                    float(self.file.rho0.get(s, e.rozero))
                    for s, e in enumerate(found)
                ]
            ),
        }
        cmin = np.full((size, size, size), _CMIN)
        cmax = np.full((size, size, size), _CMAX)
        for (lo, hi, c), value in self.file.cmin.items():
            a, b = (lo, hi) if lo <= hi else (hi, lo)
            if 0 <= a < size and 0 <= b < size and 0 <= c < size:
                cmin[a, b, c] = value
                cmin[b, a, c] = value
        for (lo, hi, c), value in self.file.cmax.items():
            a, b = (lo, hi) if lo <= hi else (hi, lo)
            if 0 <= a < size and 0 <= b < size and 0 <= c < size:
                cmax[a, b, c] = value
                cmax[b, a, c] = value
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
        size = len(slots)
        index = torch.as_tensor(slots, device=self._placement.device)
        for name in ("alpha", "beta", "esub", "asub", "re", "rozero"):
            params[name] = self._value(name)[index]
        params["t"] = self._t()[index]
        a = index[:, None, None]
        b = index[None, :, None]
        c = index[None, None, :]
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        cmin_t = self._value("cmin")[lo, hi, c]
        cmax_t = self._value("cmax")[lo, hi, c]
        params["cmin"] = cmin_t
        params["cmax"] = cmax_t
        over = cmax_t > 2.0
        safe_den = torch.where(
            over, 4.0 * (cmax_t - 1.0), torch.ones_like(cmax_t)
        )
        params["ebound"] = torch.where(
            over, cmax_t * cmax_t / safe_den, torch.ones_like(cmax_t)
        )
        found = [self.library[self.element_names[s]] for s in slots]
        specs = [_lattice_spec(e.lattice) for e in found]
        if params["has_nn2"]:
            s2nn_list: list[torch.Tensor] = []
            for i in range(size):
                if int(self._lookup_pair(self.file.nn2, slots[i], slots[i], 0)):
                    s2nn_list.append(
                        _screen_2nn_torch(
                            specs[i].cref,
                            specs[i].nscr,
                            cmin_t[i, i, i],
                            cmax_t[i, i, i],
                        )
                    )
                else:
                    s2nn_list.append(cmin_t[i, i, i] * 0.0)
            s2nn_t = torch.stack(s2nn_list)
            params["s2nn"] = s2nn_t
            if params["has_alloy_pairs"]:
                rows_a: list[torch.Tensor] = []
                rows_b: list[torch.Tensor] = []
                for i in range(size):
                    row_a: list[torch.Tensor] = []
                    row_b: list[torch.Tensor] = []
                    for j in range(size):
                        if i == j:
                            row_a.append(s2nn_t[i])
                            row_b.append(s2nn_t[i])
                        else:
                            sa, sb = slots[i], slots[j]
                            if int(self._lookup_pair(self.file.nn2, sa, sb, 0)):
                                default_lat = (
                                    found[i].lattice
                                    if sa <= sb
                                    else found[j].lattice
                                )
                                lat_ab = str(
                                    self._lookup_pair(
                                        self.file.lattce,
                                        sa,
                                        sb,
                                        default_lat,
                                    )
                                )
                                if lat_ab == "l12":
                                    if (sa, sb) in self.file.lattce:
                                        maj, min_s = i, j
                                    elif (sb, sa) in self.file.lattce:
                                        maj, min_s = j, i
                                    else:
                                        maj, min_s = (
                                            (i, j) if sa <= sb else (j, i)
                                        )
                                    s_aaa = _screen_2nn_torch(
                                        1.0,
                                        1,
                                        cmin_t[maj, maj, maj],
                                        cmax_t[maj, maj, maj],
                                    )
                                    s_aab = _screen_2nn_torch(
                                        1.0,
                                        1,
                                        cmin_t[maj, maj, min_s],
                                        cmax_t[maj, maj, min_s],
                                    )
                                    row_a.append(
                                        (s_aaa * s_aaa) * (s_aab * s_aab)
                                    )
                                    row_b.append(
                                        _screen_2nn_torch(
                                            1.0,
                                            4,
                                            cmin_t[min_s, min_s, maj],
                                            cmax_t[min_s, min_s, maj],
                                        )
                                    )
                                else:
                                    sp = _lattice_spec(lat_ab)
                                    row_a.append(
                                        _screen_2nn_torch(
                                            sp.cref,
                                            sp.nscr,
                                            cmin_t[i, i, j],
                                            cmax_t[i, i, j],
                                        )
                                    )
                                    row_b.append(
                                        _screen_2nn_torch(
                                            sp.cref,
                                            sp.nscr,
                                            cmin_t[j, j, i],
                                            cmax_t[j, j, i],
                                        )
                                    )
                            else:
                                zero = cmin_t[i, i, j] * 0.0
                                row_a.append(zero)
                                row_b.append(zero)
                    rows_a.append(torch.stack(row_a))
                    rows_b.append(torch.stack(row_b))
                params["pair_s2_a"] = torch.stack(rows_a)
                params["pair_s2_b"] = torch.stack(rows_b)
        if params["has_alloy_pairs"]:
            for key, live, override in (
                ("pair_re", params["re"], self.file.re),
                ("pair_alpha", params["alpha"], self.file.alpha_pair),
                ("pair_ec", params["esub"], self.file.ec),
            ):
                base_mat = params[key]
                avg = 0.5 * (live[:, None] + live[None, :])
                if key == "pair_ec":
                    l12_maj = params["pair_l12_maj"]
                    l12_min = params["pair_l12_min"]
                    l12_mask = params["pair_is_l12"] != 0
                    l12_avg = 0.75 * live[l12_maj] + 0.25 * live[l12_min]
                    avg = torch.where(l12_mask, l12_avg, avg)
                    delta_mat = torch.zeros_like(avg)
                    for i in range(size):
                        for j in range(size):
                            if i != j:
                                delta_mat[i, j] = float(
                                    self._lookup_pair(
                                        self.file.delta,
                                        slots[i],
                                        slots[j],
                                        0.0,
                                    )
                                )
                    avg = avg - delta_mat
                fixed = torch.zeros(
                    (size, size), dtype=torch.bool, device=live.device
                )
                for i in range(size):
                    for j in range(size):
                        if i != j and (
                            (slots[i], slots[j]) in override
                            or (slots[j], slots[i]) in override
                        ):
                            fixed[i, j] = True
                params[key] = torch.where(fixed, base_mat, avg)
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
        file = dc.replace(
            self.file,
            cmin=dict(),
            cmax=dict(),
            re={k: v for k, v in self.file.re.items() if k[0] != k[1]},
            ec={k: v for k, v in self.file.ec.items() if k[0] != k[1]},
            alpha_pair={
                k: v for k, v in self.file.alpha_pair.items() if k[0] != k[1]
            },
            rho0={},
        )
        for lo in range(size):
            for hi in range(lo, size):
                for c in range(size):
                    file.cmin[(lo, hi, c)] = float(cmin[lo, hi, c])
                    file.cmax[(lo, hi, c)] = float(cmax[lo, hi, c])
        return library, file

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> MEAM:
        """Plain :class:`MEAM` holding the current trained parameters."""
        library, file = self.as_parameters()
        options: dict[str, Any] = {
            "backend": backend,
            "dtype": dtype,
            "device": device,
            "builder": self.builder,
            "skin": self.skin,
            "element_map": self._element_map,
        }
        options.update(kwargs)
        return MEAM(
            library,
            file,
            elements=self.element_names,
            **options,
        )
