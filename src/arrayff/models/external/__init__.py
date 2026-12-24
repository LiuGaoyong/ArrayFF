"""External interatomic potential adapters."""

from __future__ import annotations

from arrayff.models.external.base import ExternalASEPotential, ExternalPotential
from arrayff.models.external.deepmd import DeepMD, DeepMDTorch
from arrayff.models.external.nequip import NequIP, NequIPTorch

__all__ = [
    "DeepMD",
    "DeepMDTorch",
    "ExternalASEPotential",
    "ExternalPotential",
    "NequIP",
    "NequIPTorch",
]
