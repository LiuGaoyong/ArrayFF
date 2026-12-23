"""Kernels must not import a concrete array library.

The kernels are the pieces handed to ``autojit``: if they called ``np`` or
``torch`` directly, autoray could not dispatch and compiled paths would
silently skip those operations. This AST check keeps the rule honest.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

BACKEND_NAMES = {"np", "numpy", "torch", "jax", "jnp"}
#: Kernel entry points and the private helpers they are built from.
KERNEL_FUNCTIONS = {
    "total_energy",
    "per_atom_energy",
    "analytic",
    "_pairs",
    "_eam_terms",
    "_emt_terms",
    "_gamma1_gamma2",
    "pair_view",
    "lattice_shift",
    "graph_sum",
    "quintic_switch",
    "reaxff_taper",
    "full",
    "remainder",
    "pair_terms",
    "real_space",
    "assemble",
    "lattice_matrix",
    "lattice_derivatives",
    "solve_charges",
    "_solve",
    "_hardness",
    "bspline_basis",
    "two_body",
    "three_body",
    "three_body_forces",
    "three_body_virial",
    "_symmetrize",
    "bond_state",
    "bond_order_backward",
    "cos_gradient",
    "ratio_slope",
    "_ratio_value_and_slope",
    "_angle_backward",
    "_reaxff_terms",
    "energy_gradient",
    "bond_energy",
    "coordination",
    "lone_pair",
    "valence_angles",
    "bond_angle",
    "torsions",
    "hydrogen_bonds",
    "van_der_waals",
    "coulomb",
    "polarization",
    "energy_terms",
    "_g",
    "_screening",
    "_reference_density",
    "_beta",
    "_cutoff_terms",
    "_g_terms",
    "_background_terms",
    "_embedding_terms",
    "_shell_terms",
    "_phi_terms",
    "_switch_terms",
    "_switch_terms_compact",
    "_screening_terms",
    "_screening_gradient",
    "_meam_terms",
    "_short_range_terms",
    "_sw_terms",
    "_tersoff_terms",
    "_tersoff_angular",
    "_tersoff_zeta_forces",
    "_fc_standard",
    "_fc_mod",
    "_zbl_raw",
    "_adp_terms",
    "_vashishta_terms",
    "_raw_pair",
    "_rose_terms",
    "_psi_single_terms",
    "_alloy_shell_terms",
    "_alloy_phi_ab",
    "_apply_zbl_blend",
    "_phi_pair_terms",
    "compute_normals",
    "compute_normals_pairs",
    "normals_backward",
    "normals_backward_pairs",
    "taper_terms",
    "_kc_terms",
    "_ilp_terms",
    "_uarray_forward",
    "uarray_and_backward",
    "mirror_half_columns",
    "_contract_z",
    "_contract_z_complex",
    "_contract_z_group_half",
    "bispectrum_and_adjoint",
    "compute_yi",
    "_snap_terms",
    "_table_terms",
    "_eval_cubic",
    "_dftd3_terms",
}
#: Kernels must exist in each of these modules (guards against renames).
EXPECTED = {
    "models/base.py": {"total_energy"},
    "models/pairwise/base.py": {"per_atom_energy", "analytic"},
    "models/pairwise/table.py": {
        "per_atom_energy",
        "analytic",
        "_table_terms",
        "_eval_cubic",
    },
    "models/eam/eam.py": {"per_atom_energy", "analytic"},
    "models/adp/adp.py": {"per_atom_energy", "analytic", "_adp_terms"},
    "models/sw/sw.py": {"per_atom_energy", "analytic", "_sw_terms"},
    "models/tersoff/tersoff.py": {
        "per_atom_energy",
        "analytic",
        "_tersoff_terms",
        "_tersoff_angular",
        "_tersoff_zeta_forces",
    },
    "models/vashishta/vashishta.py": {
        "per_atom_energy",
        "analytic",
        "_vashishta_terms",
    },
    "models/interlayer/normals.py": {
        "compute_normals",
        "compute_normals_pairs",
        "normals_backward",
        "normals_backward_pairs",
        "taper_terms",
    },
    "models/interlayer/kc.py": {"per_atom_energy", "analytic", "_kc_terms"},
    "models/interlayer/ilp.py": {"per_atom_energy", "analytic", "_ilp_terms"},
    "models/snap/bispectrum.py": {
        "_uarray_forward",
        "uarray_and_backward",
        "mirror_half_columns",
        "_contract_z",
        "_contract_z_complex",
        "_contract_z_group_half",
        "bispectrum_and_adjoint",
        "compute_yi",
    },
    "models/snap/snap.py": {"per_atom_energy", "analytic", "_snap_terms"},
    "models/emt/emt.py": {"per_atom_energy", "analytic"},
    "models/electrostatics/model.py": {"total_energy", "analytic", "_solve"},
    "models/electrostatics/fixed.py": {
        "total_energy",
        "per_atom_energy",
        "analytic",
        "_short_range_terms",
    },
    "models/electrostatics/solvers/ewald.py": {
        "pair_terms",
        "lattice_matrix",
        "lattice_derivatives",
    },
    "core/switching.py": {"quintic_switch", "reaxff_taper"},
    "core/bspline.py": {"bspline_basis"},
    "models/uf/_terms.py": {"two_body", "three_body"},
    "models/uf/uf3.py": {"per_atom_energy", "analytic", "_symmetrize"},
    "models/reaxff/bond_order.py": {"bond_state", "bond_order_backward"},
    "models/reaxff/model.py": {
        "energy_terms",
        "total_energy",
        "analytic",
        "_reaxff_terms",
    },
    "models/reaxff/terms/angles.py": {
        "valence_angles",
        "_angle_backward",
        "_ratio_value_and_slope",
    },
    "models/reaxff/terms/torsions.py": {"torsions"},
    "models/meam/_reference.py": {
        "_g",
        "_g_terms",
        "_background_terms",
        "_embedding_terms",
        "_rose_terms",
        "_shell_terms",
        "_reference_density",
        "_psi_single_terms",
        "_phi_terms",
        "_alloy_shell_terms",
        "_alloy_phi_ab",
        "_apply_zbl_blend",
        "_phi_pair_terms",
    },
    "models/meam/_screening.py": {
        "_cutoff_terms",
        "_switch_terms",
        "_switch_terms_compact",
        "_screening_terms",
        "_screening",
        "_screening_gradient",
    },
    "models/meam/meam.py": {"_meam_terms", "per_atom_energy", "analytic"},
    "models/dispersion/dftd3.py": {
        "_dftd3_terms",
        "per_atom_energy",
        "analytic",
    },
    "models/electrostatics/kernels.py": {"full", "remainder", "_beta"},
}
ROOT = pathlib.Path(__file__).parents[1] / "arrayff"


def _kernel_sources() -> list[tuple[pathlib.Path, ast.FunctionDef]]:
    root = ROOT
    found: list[tuple[pathlib.Path, ast.FunctionDef]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name not in KERNEL_FUNCTIONS:
                    continue
                found.append((path, node))
    return found


@pytest.mark.parametrize("path,node", _kernel_sources(), ids=lambda x: None)
def test_kernel_does_not_touch_backends(path, node):
    offenders = []
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in BACKEND_NAMES:
            offenders.append(f"{path.name}:{node.name} uses {child.id!r}")
        is_attr = isinstance(child, ast.Attribute)
        if is_attr and isinstance(child.value, ast.Name):
            if child.value.id in BACKEND_NAMES:
                offenders.append(
                    f"{path.name}:{node.name} uses "
                    f"{child.value.id}.{child.attr}"
                )
    assert not offenders, "\n".join(offenders)


def test_expected_kernels_are_scanned():
    found: dict[str, set[str]] = {}
    for path, node in _kernel_sources():
        found.setdefault(str(path.relative_to(ROOT)), set()).add(node.name)
    for module, names in EXPECTED.items():
        assert names <= found.get(module, set()), (module, found.get(module))
