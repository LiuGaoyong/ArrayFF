"""Tests for unified ``element_map`` across potential models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models.eam.eam import EAM
from arrayff.models.meam import MEAM
from arrayff.models.reaxff import ReaxFF
from arrayff.models.uf.uf3 import UF3

DATA = Path(__file__).parent / "data"


def test_eam_element_map_cu_zhou():
    """Map Z=1 in Cu_zhou.eam.alloy to real Cu (Z=29) atoms."""
    path = (DATA / "eam" / "Cu_zhou.eam.alloy").as_posix()
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    cu.rattle(0.05, seed=0)

    legacy = cu.copy()
    legacy.numbers[:] = 1
    e_ref, f_ref = EAM(path).energy_and_forces(legacy)

    for mapping in ({1: 29}, {1: "Cu"}):
        pot = EAM(path, element_map=mapping)
        e, f = pot.energy_and_forces(cu)
        assert e == pytest.approx(e_ref, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(f, f_ref, rtol=1e-12, atol=1e-12)

    calc = ArrayFFCalculator("eam", potential=path, element_map={1: 29})
    cu.calc = calc
    assert cu.get_potential_energy() == pytest.approx(
        e_ref, rel=1e-12, abs=1e-12
    )
    np.testing.assert_allclose(cu.get_forces(), f_ref, rtol=1e-12, atol=1e-12)


def test_meam_element_map():
    """MEAM accepts both symbol and atomic-number element_map entries."""
    library = (DATA / "meam" / "library.meam").as_posix()
    meam = (DATA / "meam" / "Cu.meam").as_posix()
    cu = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    cu.rattle(0.05, seed=1)
    e_ref, f_ref = MEAM(library, meam, ("Cu",)).energy_and_forces(cu)

    ag = cu.copy()
    ag.numbers[:] = 47
    for mapping in ({"Cu": "Ag"}, {29: 47}):
        pot = MEAM(library, meam, ("Cu",), element_map=mapping)
        e, f = pot.energy_and_forces(ag)
        assert e == pytest.approx(e_ref, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(f, f_ref, rtol=1e-12, atol=1e-12)


def test_uf3_element_map():
    """UF3 maps potential symbols onto target Atoms elements."""
    path = (DATA / "uf3" / "Nb.uf3").as_posix()
    nb = bulk("Nb", "bcc", a=3.3, cubic=True).repeat((2, 2, 2))
    nb.rattle(0.05, seed=2)
    e_ref, f_ref = UF3(path).energy_and_forces(nb)

    ta = nb.copy()
    ta.numbers[:] = 73
    for mapping in ({"Nb": "Ta"}, {41: 73}):
        pot = UF3(path, element_map=mapping)
        e, f = pot.energy_and_forces(ta)
        assert e == pytest.approx(e_ref, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(f, f_ref, rtol=1e-12, atol=1e-12)


def test_reaxff_element_map():
    """ReaxFF maps force-field symbols onto target Atoms elements."""
    path = (DATA / "reaxff" / "ffield.reax.cho").as_posix()
    water = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
    )
    e_ref, f_ref = ReaxFF(path).energy_and_forces(water)

    mapped_atoms = Atoms(
        "Li2S",
        positions=water.positions.copy(),
        cell=water.cell.copy(),
        pbc=True,
    )
    pot = ReaxFF(path, element_map={"H": "Li", "O": "S"})
    e, f = pot.energy_and_forces(mapped_atoms)
    assert e == pytest.approx(e_ref, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(f, f_ref, rtol=1e-12, atol=1e-12)


def test_element_map_validation_errors():
    """Duplicate targets or invalid element specs raise clear errors."""
    path = (DATA / "eam" / "Cu_zhou.eam.alloy").as_posix()
    with pytest.raises(ValueError, match="duplicate"):
        EAM(path, element_map={1: 29, 2: "Cu"})
    with pytest.raises(ValueError, match="unknown chemical symbol"):
        EAM(path, element_map={1: "NotAnElement"})
    with pytest.raises(ValueError, match="positive"):
        EAM(path, element_map={1: 0})


def test_eam_torch_element_map():
    """Torch wrapper forwards element_map cleanly."""
    pytest.importorskip("torch")
    from arrayff.models.eam._torch import EAMTorch

    path = (DATA / "eam" / "Cu_zhou.eam.alloy").as_posix()
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    e_np = EAM(path, element_map={1: 29}).energy(cu)
    e_th = EAMTorch(path, element_map={1: 29}).energy(cu)
    assert e_th == pytest.approx(e_np, rel=1e-12, abs=1e-12)
