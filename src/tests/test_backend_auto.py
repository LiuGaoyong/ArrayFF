"""Tests for ``backend="auto"`` resolution and default JIT behaviour."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

import arrayff.core.backend as backend_mod
from arrayff.core.backend import resolve_backend
from arrayff.models.electrostatics import PQEq, QEq
from arrayff.models.pairwise import LennardJones


def test_resolve_backend_priority_and_fallbacks(monkeypatch):
    # Explicit backend keeps jit=False by default.
    assert resolve_backend("numpy") == ("numpy", False)
    assert resolve_backend("torch") == ("torch", False)
    assert resolve_backend("torch", jit=True) == ("torch", True)

    # Auto prefers jax > torch > numpy.
    if backend_mod.is_available("jax"):
        assert resolve_backend("auto") == ("jax", True)
        assert resolve_backend("auto", jit=False) == ("jax", False)
        assert resolve_backend("auto", auto_jit=False) == ("jax", False)

    # Accelerator device routes to torch when available.
    if backend_mod.is_available("torch"):
        assert resolve_backend("auto", device="cuda") == ("torch", True)
        assert resolve_backend("auto", device="mps", jit=False) == (
            "torch",
            False,
        )

    # Fallback jax unavailable -> torch -> numpy.
    real_avail = backend_mod.is_available
    monkeypatch.setattr(
        backend_mod,
        "is_available",
        lambda name: False if name == "jax" else real_avail(name),
    )
    if real_avail("torch"):
        assert resolve_backend("auto") == ("torch", True)
        assert resolve_backend("auto", jit=False) == ("torch", False)

    monkeypatch.setattr(backend_mod, "is_available", lambda _name: False)
    assert resolve_backend("auto") == ("numpy", False)


def test_default_potential_uses_auto_and_matches_numpy():
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.rattle(0.05, seed=0)
    auto_pot = LennardJones(sigma=3.4, epsilon=0.01, cutoff=5.5)
    ref_pot = LennardJones(
        sigma=3.4, epsilon=0.01, cutoff=5.5, backend="numpy"
    )
    expected_backend, expected_jit = resolve_backend("auto")
    assert auto_pot.backend == expected_backend
    assert auto_pot.jit is expected_jit

    a = auto_pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    b = ref_pot.evaluate(atoms, properties=("energy", "forces", "stress"))
    for prop in ("energy", "forces", "stress"):
        np.testing.assert_allclose(a[prop], b[prop], atol=1e-11)


def test_auto_disables_jit_for_non_jit_models():
    pqeq = PQEq(
        chi={1: 4.5},
        J={1: 12.0},
        radius={1: 0.35},
        spring={1: 300.0},
        charge={1: 1.0},
    )
    assert pqeq.jit is False

    qeq_iter = QEq(chi={1: 4.5}, J={1: 12.0}, solver_method="minres")
    assert qeq_iter.jit is False
    _ = pytest
