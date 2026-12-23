"""Shared pytest configuration.

Tests are marked ``slow`` centrally so that the default CI job can run
``-m "not slow"`` and a separate job runs only the slow ones:

* every ``[jax]`` parametrisation (JAX compilation dominates their run time);
* tests that drive an external LAMMPS binary.
"""

from __future__ import annotations

import pytest

#: Tests that invoke an external LAMMPS binary.
#: Entries ending with ``_`` match by prefix; all others match the test
#: function name exactly (ignoring parametrisation brackets), so co-located
#: offline ``*_snapshot`` tests stay in the fast ``not slow`` suite.
_LAMMPS = (
    "test_lj.py::test_lj_matches_lammps",
    "test_pairwise.py::test_lj93_matches_lammps",
    "test_pairwise.py::test_morse_matches_lammps",
    "test_buck_zbl.py::test_buckingham_matches_lammps",
    "test_buck_zbl.py::test_zbl_matches_lammps",
    "test_eam.py::test_eam_alloy_matches_lammps",
    "test_eam_fs.py::test_eam_fs_matches_lammps",
    "test_adp.py::test_adp_matches_lammps",
    "test_sw.py::test_sw_matches_lammps",
    "test_tersoff.py::test_tersoff_matches_lammps",
    "test_tersoff.py::test_tersoff_d0_and_modc_match_lammps",
    "test_vashishta.py::test_vashishta_matches_lammps",
    "test_meam.py::test_copper_",
    "test_meam.py::test_rattled_",
    "test_meam.py::test_nickel_",
    "test_meam.py::test_large_rattled_cell_matches_lammps",
    "test_meam.py::test_trained_meam_export_matches_lammps",
    "test_meam.py::test_meam_2nn_and_lattices_match_lammps",
    "test_meam.py::test_meam_l12_delta_ialloy_match_lammps",
    "test_meam.py::test_meam_erose1_and_zbl_match_lammps",
    "test_interlayer.py::test_interlayer_matches_lammps",
    "test_interlayer.py::test_interlayer_tmd_matches_lammps",
    "test_snap.py::test_snap_matches_lammps",
    "test_table_hybrid.py::test_hybrid_and_table_match_lammps",
    "test_torch_gradients_and_lammps_parity.py::test_tersoff_zbl_and_snap_rmin0_match_lammps",
    "test_coulomb.py::test_coulomb_matches_lammps",
    "test_qeq.py::test_qeq_and_eem_match_lammps",
    "test_uf3.py::test_uf2_and_uf3_match_lammps_live",
    "test_reaxff.py::test_reaxff_matches_lammps_live",
    "test_mc.py::test_tfmc_matches_lammps_eam",
)


def _is_lammps_test(nodeid: str) -> bool:
    base = nodeid.split("[", 1)[0]
    for pattern in _LAMMPS:
        if pattern.endswith("_"):
            if pattern in base:
                return True
        elif base.endswith(pattern):
            return True
    return False


def pytest_collection_modifyitems(config, items):
    slow = pytest.mark.slow
    for item in items:
        callspec = getattr(item, "callspec", None)
        params = callspec.params.values() if callspec is not None else ()
        if any(value == "jax" for value in params):
            item.add_marker(slow)
            continue
        if _is_lammps_test(item.nodeid):
            item.add_marker(slow)
