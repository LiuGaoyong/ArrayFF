"""Legacy import paths keep working and point at the new modules."""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run(code: str) -> None:
    subprocess.run([sys.executable, "-W", "error::DeprecationWarning:", "-c",
                    code], check=True)


@pytest.mark.parametrize(
    "legacy,new",
    [
        ("arrayff.utils.dispatch", "arrayff.core.dispatch"),
        ("arrayff.utils.ase", "arrayff.core.atoms"),
        ("arrayff.potentials.pairwise.lj", "arrayff.models.pairwise.lj"),
        ("arrayff.potentials.eam.io.eam", "arrayff.io.eam_setfl"),
        ("arrayff.potentials.calculator", "arrayff.interfaces.ase"),
        ("arrayff.electrostatics.qeq", "arrayff.models.electrostatics.qeq"),
    ],
)
def test_legacy_module_is_the_new_module(legacy, new):
    code = (
        "import warnings, importlib\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        f"    old = importlib.import_module({legacy!r})\n"
        f"new = importlib.import_module({new!r})\n"
        "assert old is new\n"
        "assert any(issubclass(w.category, DeprecationWarning) "
        "for w in caught), caught\n"
    )
    _run(code)


def test_legacy_names_and_laziness():
    code = (
        "import sys, warnings\n"
        "warnings.simplefilter('ignore', DeprecationWarning)\n"
        "from arrayff.potentials import EMT, LennardJones\n"
        "from arrayff.electrostatics import QEq\n"
        "from arrayff.utils import do\n"
        "import arrayff\n"
        "assert arrayff.potentials.EMT is EMT\n"
        "assert 'torch' not in sys.modules\n"
    )
    _run(code)
