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
    "pair_view",
    "lattice_shift",
    "graph_sum",
}
#: Kernels must exist in each of these modules (guards against renames).
EXPECTED = {
    "models/base.py": {"total_energy"},
    "models/pairwise/base.py": {"per_atom_energy", "analytic"},
    "models/eam/eam.py": {"per_atom_energy", "analytic"},
    "models/emt/emt.py": {"per_atom_energy", "analytic"},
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
