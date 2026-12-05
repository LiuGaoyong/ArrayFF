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
