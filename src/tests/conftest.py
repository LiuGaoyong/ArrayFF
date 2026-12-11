"""Shared pytest configuration.

Tests are marked ``slow`` centrally so that the default CI job can run
``-m "not slow"`` and a separate job runs only the slow ones:

* every ``[jax]`` parametrisation (JAX compilation dominates their run time);
* tests that drive an external LAMMPS binary.
"""

from __future__ import annotations

import pytest

#: Tests that call ``lmp_serial`` (matched by node id substring).
_LAMMPS = (
    "test_mc.py::test_tfmc_matches_lammps_eam",
    "test_meam.py::test_copper_",
    "test_meam.py::test_rattled_",
    "test_meam.py::test_nickel_",
    "test_meam.py::test_large_rattled_cell_matches_lammps",
    "test_meam.py::test_trained_meam_export_matches_lammps",
    "test_buck_zbl.py::test_buckingham_matches_lammps",
    "test_buck_zbl.py::test_zbl_matches_lammps",
    "test_eam_fs.py::test_eam_fs_matches_lammps",
    "test_coulomb.py::test_coulomb_matches_lammps",
    "test_sw.py::test_sw_matches_lammps",
    "test_tersoff.py::test_tersoff_matches_lammps",
    "test_adp.py::test_adp_matches_lammps",
    "test_vashishta.py::test_vashishta_matches_lammps",
    "test_meam.py::test_meam_2nn_and_lattices_match_lammps",
    "test_interlayer.py::test_interlayer_matches_lammps",
    "test_snap.py::test_snap_matches_lammps",
)


def pytest_collection_modifyitems(config, items):
    slow = pytest.mark.slow
    for item in items:
        callspec = getattr(item, "callspec", None)
        params = callspec.params.values() if callspec is not None else ()
        if any(value == "jax" for value in params):
            item.add_marker(slow)
            continue
        if any(name in item.nodeid for name in _LAMMPS):
            item.add_marker(slow)
