"""Behaviour of the backend dispatcher."""

from __future__ import annotations

import numpy as np
import pytest


def test_autograd_gather_vjp_keeps_negative_indices():
    """The bincount gather backward falls back for negative indices."""
    autograd = pytest.importorskip("autograd")
    import autograd.numpy as anp

    from arrayff.core.dispatch import _register_autograd_gather_vjp

    _register_autograd_gather_vjp()
    x = np.arange(4.0)
    for index in (np.array([-1, 0, 0]), np.array([3, 0, 0])):
        grad = autograd.grad(lambda v, i=index: anp.sum(v[i] ** 2))(x)
        expected = np.zeros_like(x)
        np.add.at(expected, index, 2.0 * x[index])
        np.testing.assert_allclose(grad, expected)


def test_autograd_gather_vjp_supports_second_order():
    """grad of grad through an integer gather (traced cotangent)."""
    autograd = pytest.importorskip("autograd")
    import autograd.numpy as anp

    from arrayff.core.dispatch import _register_autograd_gather_vjp

    _register_autograd_gather_vjp()
    index = np.array([2, 0, 0, 1])
    x = np.array([0.3, -1.2, 0.7])

    def f(v):
        return anp.sum(v[index] ** 3)

    hessian = autograd.hessian(f)(x)
    expected = np.zeros((3, 3))
    np.add.at(expected, (index, index), 6.0 * x[index])
    np.testing.assert_allclose(hessian, expected)
