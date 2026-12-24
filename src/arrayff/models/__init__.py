"""Short ranged potentials and their optional adapters.

The core potential classes are imported eagerly.  ASE calculators and torch
wrappers are exposed lazily: importing ``arrayff.models`` must not import
``torch`` or ``ase.calculators`` on their behalf.
"""

from __future__ import annotations

import importlib
from typing import Any

from arrayff.models.adp import ADP
from arrayff.models.base import Potential, PotentialBase
from arrayff.models.committee import CommitteePotential
from arrayff.models.composite import CompositePotential
from arrayff.models.dispersion import DFTD3
from arrayff.models.eam.eam import EAM
from arrayff.models.electrostatics.fixed import Coulomb
from arrayff.models.emt.emt import EMT
from arrayff.models.hybrid import load_lammps_hybrid
from arrayff.models.interlayer import ILP, KolmogorovCrespi
from arrayff.models.meam import MEAM
from arrayff.models.pairwise.buck import Buckingham
from arrayff.models.pairwise.lj import LennardJones
from arrayff.models.pairwise.lj93 import LennardJones93 as LJ93
from arrayff.models.pairwise.mie import Mie
from arrayff.models.pairwise.morse import Morse
from arrayff.models.pairwise.repulsion import PowerRepulsion
from arrayff.models.pairwise.table import TabulatedPair
from arrayff.models.pairwise.zbl import ZBL
from arrayff.models.reaxff import ReaxFF
from arrayff.models.snap import SNAP
from arrayff.models.sw import StillingerWeber
from arrayff.models.tersoff import Tersoff
from arrayff.models.uf import UF2, UF3
from arrayff.models.vashishta import Vashishta
from arrayff.models.registry import (
    available_potentials,
    build_potential,
    get_potential,
    parse_spec,
    register_potential,
)

__all__ = [
    "ADP",
    "ADPTorch",  # type: ignore
    "EAM",
    "EMT",
    "ILP",
    "ILPTorch",  # type: ignore
    "KCTorch",  # type: ignore
    "KolmogorovCrespi",
    "LJ93",
    "MEAM",
    "ReaxFF",
    "ReaxFFTorch",  # type: ignore
    "SNAP",
    "SNAPTorch",  # type: ignore
    "StillingerWeber",
    "SWTorch",  # type: ignore
    "TabulatedPair",
    "Tersoff",
    "TersoffTorch",  # type: ignore
    "UF2",
    "UF2Torch",  # type: ignore
    "UF3",
    "UF3Torch",  # type: ignore
    "Vashishta",
    "VashishtaTorch",  # type: ignore
    "ArrayFFCalculator",  # type: ignore
    "Buckingham",
    "BuckinghamTorch",  # type: ignore
    "CommitteePotential",
    "CompositePotential",
    "Coulomb",
    "CoulombTorch",  # type: ignore
    "DFTD3",
    "DFTD3Torch",  # type: ignore
    "DeepMD",  # type: ignore
    "DeepMDTorch",  # type: ignore
    "EAMTorch",  # type: ignore
    "EMTTorch",  # type: ignore
    "LJ93Torch",  # type: ignore
    "LJTorch",  # type: ignore
    "LennardJones",
    "Mie",
    "MieTorch",  # type: ignore
    "Morse",
    "MorseTorch",  # type: ignore
    "NequIP",  # type: ignore
    "NequIPTorch",  # type: ignore
    "PairwiseTorch",  # type: ignore
    "Potential",
    "PotentialBase",
    "PowerRepulsion",
    "PowerRepulsionTorch",  # type: ignore
    "ZBL",
    "ZBLTorch",  # type: ignore
    "available_potentials",
    "build_potential",
    "get_potential",
    "load_lammps_hybrid",
    "parse_spec",
    "register_potential",
]  # type: ignore

_LAZY: dict[str, str] = {
    "ADPTorch": "arrayff.models.adp._torch",
    "ArrayFFCalculator": "arrayff.interfaces.ase",
    "BuckinghamTorch": "arrayff.models.pairwise._torch",
    "CoulombTorch": "arrayff.models.electrostatics._torch",
    "DFTD3Torch": "arrayff.models.dispersion._torch",
    "DeepMD": "arrayff.models.external.deepmd",
    "DeepMDTorch": "arrayff.models.external.deepmd",
    "ILPTorch": "arrayff.models.interlayer._torch",
    "KCTorch": "arrayff.models.interlayer._torch",
    "LJTorch": "arrayff.models.pairwise._torch",
    "MieTorch": "arrayff.models.pairwise._torch",
    "MorseTorch": "arrayff.models.pairwise._torch",
    "NequIP": "arrayff.models.external.nequip",
    "NequIPTorch": "arrayff.models.external.nequip",
    "LJ93Torch": "arrayff.models.pairwise._torch",
    "PairwiseTorch": "arrayff.models.pairwise._torch",
    "PowerRepulsionTorch": "arrayff.models.pairwise._torch",
    "SNAPTorch": "arrayff.models.snap._torch",
    "SWTorch": "arrayff.models.sw._torch",
    "TersoffTorch": "arrayff.models.tersoff._torch",
    "VashishtaTorch": "arrayff.models.vashishta._torch",
    "ZBLTorch": "arrayff.models.pairwise._torch",
    "EMTTorch": "arrayff.models.emt._torch",
    "UF3Torch": "arrayff.models.uf._torch",
    "ReaxFFTorch": "arrayff.models.reaxff._torch",
    "UF2Torch": "arrayff.models.uf._torch",
    "EAMTorch": "arrayff.models.eam._torch",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
