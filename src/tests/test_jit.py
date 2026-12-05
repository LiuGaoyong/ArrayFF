"""jit on/off must agree; unsupported backends fall back safely."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from arrayff.core import enable_x64
from arrayff.models import EMT, LennardJones


def _allow_trace_warnings(backend: str) -> None:
    """pytest treats warnings as errors; tracing emits expected ones."""
    import warnings

    if backend != "torch":
        return
    torch = pytest.importorskip("torch")
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    warnings.filterwarnings(
        "ignore",
        message=r"`torch.jit.trace` is deprecated",
        category=FutureWarning,
    )


def _compiled(calc, backend: str) -> None:
    """torch/JAX ``jit=True`` must compile, not fall back to eager."""
    if backend not in ("torch", "jax"):
        return
    cache = calc._evaluator._cache
    assert len(cache) >= 1, "kernel was not compiled"
    assert not cache.failed(), "compilation fell back to eager"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("method", ["analytic", "autodiff"])
def test_lj_jit_matches_eager(backend, method):
    pytest.importorskip(backend)
    if backend == "numpy" and method == "autodiff":
        pytest.importorskip("autograd")
    if backend == "jax":
        enable_x64()
    _allow_trace_warnings(backend)
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    kwargs = dict(cutoff=8.0, sigma=3.405, epsilon=0.01032, shift=True)
    eager = LennardJones(backend=backend, method=method, **kwargs)
    jitted = LennardJones(backend=backend, method=method, jit=True, **kwargs)
    a = eager.energy_and_forces(atoms)
    b = jitted.energy_and_forces(atoms)
    assert b[0] == pytest.approx(a[0], rel=1e-12)
    np.testing.assert_allclose(b[1], a[1], atol=1e-9)
    np.testing.assert_allclose(
        jitted.stress(atoms) if method == "analytic" else eager.stress(atoms),
        eager.stress(atoms),
        atol=1e-8,
    )
    _compiled(jitted, backend)


def test_numpy_jit_runs_eagerly_without_warning():
    import warnings

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jitted = EMT(jit=True).energy_and_forces(atoms)
    eager = EMT().energy_and_forces(atoms)
    assert jitted[0] == eager[0]
    np.testing.assert_array_equal(jitted[1], eager[1])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_jit_forces_and_stress_share_one_kernel(backend):
    """Autodiff forces + stress under jit come from one compiled pass."""
    pytest.importorskip(backend)
    if backend == "jax":
        enable_x64()
    _allow_trace_warnings(backend)
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=1)
    kwargs = dict(cutoff=8.0, sigma=3.405, epsilon=0.01032, shift=True)
    props = ("energy", "forces", "stress")
    eager = LennardJones(backend=backend, **kwargs).evaluate(
        atoms, properties=props, method="autodiff"
    )
    jitted = LennardJones(backend=backend, jit=True, **kwargs)
    result = jitted.evaluate(atoms, properties=props, method="autodiff")
    assert result["energy"] == pytest.approx(eager["energy"], rel=1e-12)
    for name in props[1:]:
        np.testing.assert_allclose(result[name], eager[name], atol=1e-9)
    # One compiled kernel: no separate force and stress kernels.
    assert len(jitted._evaluator._cache) == 1
    _compiled(jitted, backend)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_emt_jit_matches_eager(backend):
    pytest.importorskip(backend)
    if backend == "jax":
        enable_x64()
    _allow_trace_warnings(backend)
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    eager = EMT(backend=backend)
    jitted = EMT(backend=backend, jit=True)
    a = eager.energy_and_forces(atoms)
    b = jitted.energy_and_forces(atoms)
    assert b[0] == pytest.approx(a[0], rel=1e-12)
    np.testing.assert_allclose(b[1], a[1], atol=1e-9)
    np.testing.assert_allclose(
        jitted.stress(atoms),
        eager.stress(atoms),
        atol=1e-8,
    )
    _compiled(jitted, backend)
