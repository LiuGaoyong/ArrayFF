"""Import purity: optional backends must not load on ``import arrayff``."""

from __future__ import annotations

import subprocess
import sys

import pytest

from arrayff.core.optional import is_available


def test_core_import_does_not_load_optional_backends():
    code = (
        "import sys, arrayff, arrayff.models, arrayff.neighbors; "
        "bad = [m for m in ('torch', 'jax', 'advect') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_optional_modules_are_importable():
    # Importing the modules themselves must not fail at package import time.
    import arrayff
    import arrayff.models
    import arrayff.neighbors
    import arrayff.core

    assert arrayff.__version__


def test_numpy_dispatch_without_autoray():
    """NumPy (and autograd) kernels run through the built-in dispatcher."""
    pytest.importorskip("autoray")
    code = (
        "import sys; sys.modules['autoray'] = None\n"
        "import importlib.util, numpy as np\n"
        "from ase.build import bulk\n"
        "from arrayff.models import EMT, LennardJones\n"
        "from arrayff.core import dispatch\n"
        "assert dispatch.ar is None\n"
        "atoms = bulk('Cu', 'fcc', a=3.6, cubic=True).repeat((2, 2, 2))\n"
        "atoms.rattle(0.02, seed=1)\n"
        "for calc in (EMT(backend='numpy'), LennardJones(backend='numpy')):\n"
        "    out = calc.evaluate(atoms, properties=('energy', 'forces',"
        " 'stress'))\n"
        "    print(repr(out['energy']), out['forces'].tolist(),"
        " out['stress'].tolist())\n"
        "    if importlib.util.find_spec('autograd'):\n"
        "        ad = calc.evaluate(atoms, properties=('energy', 'forces'),"
        " method='autodiff')\n"
        "        assert np.allclose(ad['forces'], out['forces'], atol=1e-10)\n"
    )
    without = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    with_autoray = subprocess.run(
        [sys.executable, "-c", code.replace("sys.modules['autoray'] = None",
                                            "pass")
         .replace("assert dispatch.ar is None", "pass")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert without == with_autoray


def test_torch_without_autoray_has_install_hint(monkeypatch):
    from arrayff.core import dispatch
    from arrayff.core.exceptions import MissingBackendError

    monkeypatch.setattr(dispatch, "ar", None)
    with pytest.raises(MissingBackendError, match=r"arrayff\[torch\]"):
        dispatch.get_function("torch", "sum")


@pytest.mark.skipif(
    not is_available("torch"),
    reason="torch not installed",
)
def test_torch_modules_are_opt_in():
    code = (
        "import sys, arrayff; "
        "assert 'torch' not in sys.modules; "
        "from arrayff.models import LJTorch; "
        "assert 'torch' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
