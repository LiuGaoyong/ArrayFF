"""Trainable PyTorch module for Grimme DFT-D3 dispersion parameters."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.dispersion.dftd3 import DFTD3

__all__ = ["DFTD3Torch"]


class DFTD3Torch(DFTD3, TorchPotential):
    """Trainable DFT-D3 dispersion potential.

    Exposes the damping scale parameters (``s6``, ``s8``, and ``a1``/``a2``
    for BJ/BJM or ``rs6``/``rs8`` for zero/zerom) as ``nn.Parameter`` while
    keeping the atomic Grimme reference tables fixed.
    """

    parameters = nn.Module.parameters  # type: ignore[assignment]

    def __init__(
        self,
        *,
        damping: str = "bj",
        functional: str = "pbe",
        s6: float | None = None,
        s8: float | None = None,
        a1: float | None = None,
        a2: float | None = None,
        rs6: float | None = None,
        rs8: float | None = None,
        alp: float | None = None,
        cutoff: float = 12.5,
        cuton: float | None = None,
        cn_cutoff: float | None = None,
        cn_cuton: float | None = None,
        smoothing: bool = True,
        params_file: str | pathlib.Path = "param_dftd3.npz",
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        DFTD3.__init__(
            self,
            damping=damping,
            functional=functional,
            s6=s6,
            s8=s8,
            a1=a1,
            a2=a2,
            rs6=rs6,
            rs8=rs8,
            alp=alp,
            cutoff=cutoff,
            cuton=cuton,
            cn_cutoff=cn_cutoff,
            cn_cuton=cn_cuton,
            smoothing=smoothing,
            params_file=params_file,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            element_map=element_map,
        )
        self.s6_param = nn.Parameter(
            torch.tensor(float(self.s6), dtype=dtype)
        )
        self.s8_param = nn.Parameter(
            torch.tensor(float(self.s8), dtype=dtype)
        )
        if self.damping in ("bj", "bjm"):
            self.a1_param = nn.Parameter(
                torch.tensor(float(self.a1), dtype=dtype)
            )
            self.a2_param = nn.Parameter(
                torch.tensor(float(self.a2), dtype=dtype)
            )
        else:
            self.raw_rs6 = nn.Parameter(
                torch.log(torch.tensor(max(float(self.rs6), 1e-6), dtype=dtype))
            )
            if self.damping == "zero":
                self.raw_rs8 = nn.Parameter(
                    torch.log(
                        torch.tensor(max(float(self.rs8), 1e-6), dtype=dtype)
                    )
                )
            else:
                self.rs8_param = nn.Parameter(
                    torch.tensor(float(self.rs8), dtype=dtype)
                )
            self.register_buffer(
                "_alp", torch.tensor(float(self.alp), dtype=dtype)
            )
        self._table_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self._init_placement(dtype, device)

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        super().clear_cache(keep_compiled=keep_compiled)
        self._table_cache.clear()

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        tables = self._table_cache.get(key)
        dev = self.s6_param.device
        dt = self.s6_param.dtype
        if (
            tables is None
            or tables["rcov"].device != dev
            or tables["rcov"].dtype != dt
        ):
            raw = self._element_tables_numpy(elements)
            tables = {}
            for name, val in raw.items():
                if isinstance(val, np.ndarray):
                    tables[name] = torch.as_tensor(
                        val,
                        dtype=(
                            torch.bool
                            if val.dtype == np.bool_
                            else dt
                        ),
                        device=dev,
                    )
                else:
                    tables[name] = val
            self._table_cache[key] = tables
        params: dict[str, Any] = dict(tables)
        params["s6"] = self.s6_param
        params["s8"] = self.s8_param
        if self.damping in ("bj", "bjm"):
            params["a1"] = self.a1_param
            params["a2"] = self.a2_param
        else:
            params["rs6"] = torch.exp(self.raw_rs6)
            if self.damping == "zero":
                params["rs8"] = torch.exp(self.raw_rs8)
            else:
                params["rs8"] = self.rs8_param
            params["alp"] = self._alp
        return params

    def as_parameters(self) -> dict[str, Any]:
        """Return plain Python scalar damping parameters."""
        out: dict[str, Any] = {
            "damping": self.damping,
            "functional": self.functional,
            "s6": float(self.s6_param.detach().item()),
            "s8": float(self.s8_param.detach().item()),
            "cutoff": float(self.cutoff),
            "cuton": float(self.cuton),
            "cn_cutoff": float(self.cn_cutoff),
            "cn_cuton": float(self.cn_cuton),
            "smoothing": bool(self.smoothing),
        }
        if self.damping in ("bj", "bjm"):
            out["a1"] = float(self.a1_param.detach().item())
            out["a2"] = float(self.a2_param.detach().item())
        else:
            out["rs6"] = float(torch.exp(self.raw_rs6.detach()).item())
            if self.damping == "zero":
                out["rs8"] = float(torch.exp(self.raw_rs8.detach()).item())
            else:
                out["rs8"] = float(self.rs8_param.detach().item())
            alp_buf: Any = self._alp
            out["alp"] = float(alp_buf.detach().item())
        return out

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> DFTD3:
        """Plain :class:`DFTD3` holding the current trained parameters."""
        p = self.as_parameters()
        init_kw: dict[str, Any] = {
            "damping": p["damping"],
            "functional": p["functional"],
            "s6": p["s6"],
            "s8": p["s8"],
            "cutoff": p["cutoff"],
            "cuton": p["cuton"],
            "cn_cutoff": p["cn_cutoff"],
            "cn_cuton": p["cn_cuton"],
            "smoothing": p["smoothing"],
            "params_file": self._table_path,
            "builder": self.builder,
            "skin": self.skin,
            "element_map": self._element_map,
            "backend": backend,
            "dtype": dtype,
            "device": device,
        }
        if p["damping"] in ("bj", "bjm"):
            init_kw["a1"] = p["a1"]
            init_kw["a2"] = p["a2"]
        else:
            init_kw["rs6"] = p["rs6"]
            init_kw["rs8"] = p["rs8"]
            init_kw["alp"] = p["alp"]
        init_kw.update(kwargs)
        return DFTD3(**init_kw)
