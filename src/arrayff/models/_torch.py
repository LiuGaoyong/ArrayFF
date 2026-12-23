"""Shared tensor level API for the optional torch wrappers.

Importing this module is the opt-in point for PyTorch: ``arrayff.models``
itself never imports it.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["TorchPotential", "sync_placement"]


def sync_placement(potential: Any, anchor: torch.Tensor) -> None:
    """Point ``potential`` at the device/dtype of ``anchor``; drop caches."""
    potential.device = anchor.device
    potential.dtype = anchor.dtype
    potential.clear_cache()
    cache = getattr(potential, "_param_cache", None)
    if cache is not None:
        cache.clear()


class TorchPotential(nn.Module):
    """Mixin adding tensor energy/forces on top of a :class:`Potential`.

    ``module.to(device)`` / ``module.double()`` also move the arrays the
    potential builds itself (positions, neighbour tables, cached parameters):
    an empty non-persistent buffer tracks the module placement.
    """

    _placement: torch.Tensor

    def _init_placement(self, dtype: torch.dtype, device: Any) -> None:
        """Register the placement anchor; call after ``nn.Module.__init__``."""
        self.register_buffer(
            "_placement", torch.zeros(0, dtype=dtype), persistent=False
        )
        if device is not None:
            self.to(device)

    def _apply(self, fn, *args, **kwargs):
        module = super()._apply(fn, *args, **kwargs)
        anchor = getattr(self, "_placement", None)
        if anchor is not None:
            sync_placement(self, anchor)
        return module

    def energy_tensor(
        self, atoms: Any, positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the energy as a scalar tensor (graph attached).

        ``positions`` replaces the positions of ``atoms`` (e.g. a leaf shared
        by several components that is differentiated afterwards).
        """
        system, nbrs, params = self._context(atoms)  # type: ignore
        if positions is not None:
            system = system.replace(positions=positions)
        return self.total_energy(system, nbrs, params).sum()  # type: ignore

    def forces_tensor(
        self, atoms: Any, *, method: str = "autodiff"
    ) -> torch.Tensor:
        """Return forces (eV/Angstrom) as a tensor."""
        system, nbrs, params = self._context(atoms)  # type: ignore
        if method == "analytic":
            return self.analytic(system, nbrs, params, ("forces",))["forces"]  # type: ignore
        positions = system.positions.detach().clone().requires_grad_(True)
        energy = self.total_energy(
            system.replace(positions=positions),
            nbrs,
            params,  # type: ignore
        ).sum()
        (gradient,) = torch.autograd.grad(
            energy, positions, create_graph=self.training, allow_unused=True
        )
        if gradient is None:
            return torch.zeros_like(positions)
        return -gradient

    def forward(self, atoms: Any) -> torch.Tensor:
        return self.energy_tensor(atoms)
