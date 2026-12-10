"""Tests for bundled potential data and automatic lookup in ``arrayff.data``."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import arrayff
from arrayff.data import (
    DATA_DIR,
    available_kinds,
    data_dir,
    list_potentials,
    resolve_potential,
)
from arrayff.models import EAM, MEAM, ReaxFF, UF2, UF3, build_potential


def test_data_module_lists_bundled_potentials():
    assert arrayff.data.DATA_DIR == DATA_DIR
    kinds = available_kinds()
    for expected in ("eam", "meam", "reaxff", "uf3"):
        assert expected in kinds
        assert data_dir(expected).is_dir()

    all_files = list_potentials()
    assert "Cu_zhou.eam.alloy" in all_files["eam"]
    assert "CuNi.eam.alloy" in all_files["eam"]
    assert "library.meam" in all_files["meam"]
    assert "Cu.meam" in all_files["meam"]
    assert "ffield.reax.cho" in all_files["reaxff"]
    assert "Nb.uf3" in all_files["uf3"]
    assert all_files["eam"] == list_potentials("eam")


def test_resolve_potential_local_takes_precedence(tmp_path, monkeypatch):
    local = tmp_path / "Cu_zhou.eam.alloy"
    local.write_text("local override\n")
    monkeypatch.chdir(tmp_path)
    assert (
        resolve_potential("Cu_zhou.eam.alloy", "eam").resolve()
        == local.resolve()
    )
    assert resolve_potential(local, "eam") == local


def test_resolve_potential_exact_and_stem_lookup():
    assert (
        resolve_potential("Cu_zhou.eam.alloy", "eam").name
        == "Cu_zhou.eam.alloy"
    )
    assert resolve_potential("Cu_zhou", "eam").name == "Cu_zhou.eam.alloy"
    assert resolve_potential("library", "meam").name == "library.meam"
    assert resolve_potential("Cu", "meam").name == "Cu.meam"
    assert resolve_potential("Nb", "uf3").name == "Nb.uf3"
    assert (
        resolve_potential("ffield.reax.cho", "reaxff").name == "ffield.reax.cho"
    )


def test_resolve_potential_ambiguous_stem_raises():
    # ``ffield.reax`` matches multiple ffield.reax.* files
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_potential("ffield.reax", "reaxff")


def test_resolve_potential_blocks_path_traversal_and_reports_available():
    with pytest.raises(FileNotFoundError, match="Available built-in"):
        resolve_potential("../meam/Cu.meam", "eam")
    with pytest.raises(FileNotFoundError, match="Cu_zhou.eam.alloy"):
        resolve_potential("does_not_exist.eam.alloy", "eam")


def test_potentials_load_bundled_files_by_name():
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    e_eam = EAM("Cu_zhou", element_map={1: "Cu"}).energy(cu)
    e_eam_build = build_potential(
        "eam", potential="Cu_zhou.eam.alloy", element_map={1: "Cu"}
    ).energy(cu)
    assert e_eam == pytest.approx(e_eam_build, rel=1e-12)

    e_meam = MEAM("library", "Cu", elements=("Cu",)).energy(cu)
    assert np.isfinite(e_meam)

    nb = bulk("Nb", "bcc", a=3.3, cubic=True)
    assert np.isfinite(UF3("Nb").energy(nb))
    assert np.isfinite(UF2("Nb.uf3").energy(nb))

    water = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
    )
    assert np.isfinite(ReaxFF("ffield.reax.cho").energy(water))
