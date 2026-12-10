"""Trainable torch module for tabulated EAM (``setfl``) potentials.

Supports both fine-tuning from an existing ``setfl`` / ``.eam.alloy`` file and
training from scratch (``potential=None`` with ``species``).  The tabulated
values ``embedded``, ``density`` and ``rphi`` are registered as
``nn.Parameter`` and converted to not-a-knot cubic spline coefficients inside
PyTorch via an exact, differentiable tridiagonal solve so gradients flow
through both energies and analytic forces.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from arrayff.io.eam_setfl import EAMTable, template_eam
from arrayff.models._torch import TorchPotential
from arrayff.models.eam.eam import EAM

__all__ = ["EAMTorch"]

#: Half-width of the exponentially decaying inverse kernel of tridiag(1, 4, 1).
#: ``(2 - sqrt(3))**30 < 1e-17``, so 30 taps are exact to float64 machine eps.
_KERNEL_HALF = 30


def _tridiag4_kernel(dtype: torch.dtype, device: Any) -> torch.Tensor:
    """1D convolution kernel for ``inv(tridiag(1, 4, 1))``."""
    lam = 2.0 - math.sqrt(3.0)
    scale = 1.0 / (2.0 * math.sqrt(3.0))
    offsets = np.arange(-_KERNEL_HALF, _KERNEL_HALF + 1, dtype=np.float64)
    weights = ((-1.0) ** np.abs(offsets)) * scale * (lam ** np.abs(offsets))
    return torch.as_tensor(weights, dtype=dtype, device=device).view(1, 1, -1)


def _solve_tridiag4(rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``(tridiag(1, 4, 1)) x = rhs`` along the last axis.

    For small sizes (``n <= 256``) this uses a direct solve; for large grids
    it uses odd-periodic reflection plus 1D convolution with the exact Green's
    function (accurate to ``< 1e-15`` in float64 and ``O(n)`` memory/time).
    """
    n = rhs.shape[-1]
    if n == 0:
        return rhs
    if n <= 256:
        mat = torch.diag(
            torch.full((n,), 4.0, dtype=rhs.dtype, device=rhs.device)
        )
        if n > 1:
            off = torch.ones(n - 1, dtype=rhs.dtype, device=rhs.device)
            mat = mat + torch.diag(off, 1) + torch.diag(off, -1)
        return torch.linalg.solve(mat, rhs.transpose(-1, -2)).transpose(-1, -2)

    # Odd reflection across -1 and n enforces Dirichlet zero boundary
    # conditions at indices -1 and n, matching the finite tridiagonal matrix.
    k = min(_KERNEL_HALF, n)
    left = -torch.flip(rhs[..., :k], dims=(-1,))
    right = -torch.flip(rhs[..., n - k :], dims=(-1,))
    zeros = torch.zeros(
        (*rhs.shape[:-1], 1), dtype=rhs.dtype, device=rhs.device
    )
    padded = torch.cat([left, zeros, rhs, zeros, right], dim=-1)
    if k < _KERNEL_HALF:
        pad = _KERNEL_HALF - k
        padded = F.pad(padded, (pad, pad))
    # Remove the extra 1-element zero slots outside the kernel window:
    # index 0 of rhs sits at offset k + 1 in [left, 0, rhs, 0, right].
    # We need exactly _KERNEL_HALF elements before rhs[..., 0] and after
    # rhs[..., -1].
    if k == _KERNEL_HALF:
        # [left (k-1), 0, rhs, 0, right (k-1)] has k elements on each side.
        padded = torch.cat(
            [left[..., 1:], zeros, rhs, zeros, right[..., :-1]], dim=-1
        )
    kernel = _tridiag4_kernel(rhs.dtype, rhs.device)
    lead = rhs.shape[:-1]
    flat = padded.reshape(-1, 1, padded.shape[-1])
    out = F.conv1d(flat, kernel).reshape(*lead, n)
    return out


def _torch_spline_coefficients(table: torch.Tensor, dx: float) -> torch.Tensor:
    """Differentiable not-a-knot cubic spline coefficients on a uniform grid.

    Matches :func:`arrayff.core.interp.spline_coefficients` (``CubicSpline``
    with ``bc_type="not-a-knot"``): returns ``(R, T - 1, 4)`` with
    ``c0 s^3 + c1 s^2 + c2 s + c3`` on each segment ``s = x - x_k``.
    """
    t = table.shape[-1]
    if t < 4:
        raise ValueError("cubic spline needs at least 4 grid points")
    h = float(dx)
    inv_h2 = 1.0 / (h * h)
    # Second-difference right-hand side for interior knots k = 1 .. T - 2
    d2 = (table[:, :-2] - 2.0 * table[:, 1:-1] + table[:, 2:]) * inv_h2
    m1 = d2[:, 0:1]
    m_last = d2[:, -1:]
    if t == 4:
        m_mid = torch.cat([m1, m_last], dim=-1)
    else:
        rhs = 6.0 * d2[:, 1:-1].clone()
        rhs[:, 0] = rhs[:, 0] - m1[:, 0]
        rhs[:, -1] = rhs[:, -1] - m_last[:, 0]
        m_inner = _solve_tridiag4(rhs)
        m_mid = torch.cat([m1, m_inner, m_last], dim=-1)
    # Not-a-knot endpoints: m_0 = 2 m_1 - m_2, m_{T-1} = 2 m_{T-2} - m_{T-3}
    m0 = 2.0 * m_mid[:, 0:1] - m_mid[:, 1:2]
    m_end = 2.0 * m_mid[:, -1:] - m_mid[:, -2:-1]
    m = torch.cat([m0, m_mid, m_end], dim=-1)  # (R, T)

    m_lo = m[:, :-1]
    m_hi = m[:, 1:]
    y_lo = table[:, :-1]
    y_hi = table[:, 1:]

    c0 = (m_hi - m_lo) / (6.0 * h)
    c1 = 0.5 * m_lo
    c2 = (y_hi - y_lo) / h - h * (2.0 * m_lo + m_hi) / 6.0
    c3 = y_lo
    return torch.stack([c0, c1, c2, c3], dim=-1)


class EAMTorch(EAM, TorchPotential):
    """Trainable torch module version of :class:`arrayff.models.EAM`.

    Parameters
    ----------
    potential:
        Path/name of a ``setfl`` file (fine-tuning) or ``None`` (train from
        scratch using ``species`` and grid options).
    species:
        Atomic numbers when training from scratch (``potential=None``).
    cutoff, nrho, drho, nr:
        Grid definition used when ``potential=None``.
    """

    def __init__(
        self,
        potential: str | pathlib.Path | EAMTable | None = None,
        cutoff: float | None = None,
        *,
        species: Sequence[int] | None = None,
        nrho: int = 100,
        drho: float = 0.05,
        nr: int = 100,
        max_neighbors: int | None = None,
        builder: str = "scipy",
        skin: float = 0.5,
        layout: str | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        if potential is None:
            if not species:
                raise ValueError(
                    "EAMTorch requires either a potential file or species "
                    "to initialise from scratch"
                )
            potential = template_eam(
                [int(z) for z in species],
                cutoff=5.0 if cutoff is None else float(cutoff),
                nrho=nrho,
                drho=drho,
                nr=nr,
            )
        self._element_map = None if element_map is None else dict(element_map)
        nn.Module.__init__(self)
        EAM.__init__(
            self,
            potential,
            cutoff,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            layout=layout,
            element_map=element_map,
        )
        self.elements = [int(z) for z in self.table.z]
        self.embedded_param = nn.Parameter(
            torch.as_tensor(
                np.array(self.table.embedded, dtype=float), dtype=dtype
            )
        )
        self.density_param = nn.Parameter(
            torch.as_tensor(
                np.array(self.table.density, dtype=float), dtype=dtype
            )
        )
        self.rphi_param = nn.Parameter(
            torch.as_tensor(np.array(self.table.rphi, dtype=float), dtype=dtype)
        )
        # Keep the last grid point of density and rphi at zero at the cutoff.
        end_mask = np.ones(self.table.nr, dtype=float)
        end_mask[-1] = 0.0
        self.register_buffer(
            "_cutoff_mask", torch.as_tensor(end_mask, dtype=dtype)
        )
        self._init_placement(dtype, device)

    def _effective_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.embedded_param
        density = self.density_param * self._cutoff_mask[None, :]
        rphi_sym = 0.5 * (self.rphi_param + self.rphi_param.transpose(0, 1))
        rphi = rphi_sym * self._cutoff_mask[None, None, :]
        return embedded, density, rphi

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        mapped = self._map_elements(elements)
        index = [self.table.index_of(int(z)) for z in mapped]
        size = len(elements)
        idx = torch.as_tensor(
            index, dtype=torch.long, device=self._placement.device
        )
        embedded, density, rphi = self._effective_tables()
        emb_sel = embedded.index_select(0, idx)
        den_sel = density.index_select(0, idx)
        rphi_sel = (
            rphi.index_select(0, idx)
            .index_select(1, idx)
            .reshape(size * size, -1)
        )
        dr, drho = self.table.dr, self.table.drho
        return {
            "size": size,
            "embedded": _torch_spline_coefficients(emb_sel, drho),
            "density": _torch_spline_coefficients(den_sel, dr),
            "rphi": _torch_spline_coefficients(rphi_sel, dr),
            "nr": self.table.nr,
            "dr": dr,
            "nrho": self.table.nrho,
            "drho": drho,
        }

    def as_parameters(self) -> EAMTable:
        """Current tables as a NumPy :class:`EAMTable`."""
        embedded, density, rphi = self._effective_tables()
        return EAMTable(
            elements=self.table.elements,
            z=np.array(self.table.z, dtype=int),
            nrho=self.table.nrho,
            drho=self.table.drho,
            nr=self.table.nr,
            dr=self.table.dr,
            cutoff=self.cutoff,
            embedded=embedded.detach().cpu().numpy().copy(),
            density=density.detach().cpu().numpy().copy(),
            rphi=rphi.detach().cpu().numpy().copy(),
        )

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
    ) -> EAM:
        """Plain :class:`EAM` holding the current trained tables."""
        return EAM(
            self.as_parameters(),
            cutoff=self.cutoff,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            builder=self.builder,
            skin=self.skin,
            layout=self.layout,
            element_map=self._element_map,
        )
