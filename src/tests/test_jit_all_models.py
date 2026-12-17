"""Verify every ``_auto_jit=True`` model compiles under JAX JIT cleanly.

``pyproject.toml`` ignores ``RuntimeWarning`` globally so numeric warnings
elsewhere do not abort tests; without a dedicated guard, a silent ``jax.jit``
fallback to eager execution can slip through unnoticed.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, graphene, molecule

from arrayff.core import enable_x64
from arrayff.models.adp import ADP
from arrayff.models.eam import EAM
from arrayff.models.electrostatics import Coulomb, QEq
from arrayff.models.emt import EMT
from arrayff.models.interlayer import ILP, KolmogorovCrespi
from arrayff.models.meam import MEAM
from arrayff.models.pairwise import (
    LJ93,
    ZBL,
    Buckingham,
    LennardJones,
    Morse,
)
from arrayff.models.reaxff import ReaxFF
from arrayff.models.snap import SNAP
from arrayff.models.sw import StillingerWeber
from arrayff.models.tersoff import Tersoff
from arrayff.models.uf import UF2, UF3
from arrayff.models.vashishta import Vashishta


def _cu_cell() -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=0)
    return atoms


def _si_cell() -> Atoms:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=0)
    return atoms


def _sic_cell() -> Atoms:
    atoms = bulk("SiC", "zincblende", a=4.36, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=0)
    return atoms


def _nb_cell() -> Atoms:
    atoms = bulk("Nb", "bcc", a=3.30, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=0)
    return atoms


def _ta_cell() -> Atoms:
    atoms = bulk("Ta", "bcc", a=3.304, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=0)
    return atoms


def _bilayer_graphene() -> Atoms:
    g1 = graphene(size=(3, 3, 1), vacuum=10.0)
    g2 = g1.copy()
    g2.positions[:, 2] += 3.35
    return g1 + g2


def _ethanol() -> Atoms:
    atoms = molecule("CH3CH2OH")
    atoms.center(vacuum=5.0)
    return atoms


_CASES: list[tuple[str, Any, Any]] = [
    (
        "lj",
        lambda b, j: LennardJones(
            cutoff=6.0, sigma=3.4, epsilon=0.01, backend=b, jit=j
        ),
        _si_cell,
    ),
    (
        "lj93",
        lambda b, j: LJ93(cutoff=5.0, r0=2.5, depth=0.1, backend=b, jit=j),
        _cu_cell,
    ),
    (
        "morse",
        lambda b, j: Morse(
            cutoff=5.0, r0=2.5, depth=0.3, a=1.5, backend=b, jit=j
        ),
        _cu_cell,
    ),
    (
        "buckingham",
        lambda b, j: Buckingham(
            cutoff=5.0, A=1000.0, rho=0.3, C=10.0, backend=b, jit=j
        ),
        _cu_cell,
    ),
    (
        "zbl",
        lambda b, j: ZBL(cutoff=2.5, inner=1.5, backend=b, jit=j),
        _cu_cell,
    ),
    ("emt", lambda b, j: EMT(backend=b, jit=j), _cu_cell),
    ("eam", lambda b, j: EAM("AlCu.eam.alloy", backend=b, jit=j), _cu_cell),
    ("adp", lambda b, j: ADP("AlCu.adp", backend=b, jit=j), _cu_cell),
    ("sw", lambda b, j: StillingerWeber("Si.sw", backend=b, jit=j), _si_cell),
    (
        "tersoff",
        lambda b, j: Tersoff("SiC.tersoff", backend=b, jit=j),
        _si_cell,
    ),
    (
        "vashishta",
        lambda b, j: Vashishta("SiC.vashishta", backend=b, jit=j),
        _sic_cell,
    ),
    (
        "meam",
        lambda b, j: MEAM("library.meam", "Cu.meam", backend=b, jit=j),
        _cu_cell,
    ),
    ("uf2", lambda b, j: UF2("Nb.uf3", backend=b, jit=j), _nb_cell),
    ("uf3", lambda b, j: UF3("Nb.uf3", backend=b, jit=j), _nb_cell),
    (
        "snap",
        lambda b, j: SNAP(
            "Ta06A.snapcoeff", "Ta06A.snapparam", backend=b, jit=j
        ),
        _ta_cell,
    ),
    ("ilp", lambda b, j: ILP("BNCH.ILP", backend=b, jit=j), _bilayer_graphene),
    (
        "kc",
        lambda b, j: KolmogorovCrespi("CC.KC", backend=b, jit=j),
        _bilayer_graphene,
    ),
    (
        "reaxff",
        lambda b, j: ReaxFF("ffield.reax.cho", backend=b, jit=j),
        _ethanol,
    ),
    (
        "qeq",
        lambda b, j: QEq(
            {29: 4.5}, {29: 8.0}, kernel="gaussian", backend=b, jit=j
        ),
        _cu_cell,
    ),
    (
        "coulomb",
        lambda b, j: Coulomb(
            charges={29: 0.1}, solver="ewald", backend=b, jit=j
        ),
        _cu_cell,
    ),
]


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,factory,make_atoms", _CASES, ids=[c[0] for c in _CASES]
)
def test_jax_jit_compiles_without_fallback(name, factory, make_atoms):
    """Every auto-JIT model must compile cleanly on JAX and match NumPy."""
    pytest.importorskip("jax")
    enable_x64()
    atoms = make_atoms()
    ref = factory("numpy", False).evaluate(
        atoms, properties=("energy", "forces")
    )
    jitted = factory("jax", True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = jitted.evaluate(atoms, properties=("energy", "forces"))
    cache = jitted._evaluator._cache
    assert len(cache) >= 1, f"{name}: no compiled kernel cached"
    assert not cache.failed(), f"{name}: JAX JIT fell back to eager"
    assert out["energy"] == pytest.approx(ref["energy"], rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(
        out["forces"], ref["forces"], rtol=1e-8, atol=1e-8
    )
