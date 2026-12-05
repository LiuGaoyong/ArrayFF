"""``torch.compile`` traces the kernels as one graph (no breaks in ``do``)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase.build import bulk

torch = pytest.importorskip("torch")
dynamo = pytest.importorskip("torch._dynamo")


def _explain(model, atoms):
    system, nbrs, params = model._context(atoms)
    want = ("energy", "forces")

    def kernel(system, nbrs, params):
        return model.analytic(system, nbrs, params, want)

    kernel(system, nbrs, params)  # eager: resolve torch functions first
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dynamo.explain(kernel)(system, nbrs, params)


def test_do_dispatches_torch_without_graph_breaks():
    from arrayff.models.pairwise import LennardJones

    atoms = bulk("Ar", "fcc", 5.26, cubic=True).repeat(2)
    atoms.rattle(0.02, seed=0)
    model = LennardJones(
        cutoff=8.0, sigma=3.405, epsilon=0.01032, backend="torch"
    )
    explanation = _explain(model, atoms)
    assert explanation.graph_break_count == 0
    assert explanation.graph_count == 1


def test_emt_kernel_has_no_graph_breaks():
    from arrayff.models.emt.emt import EMT

    atoms = bulk("Cu", "fcc", 3.6, cubic=True).repeat(2)
    atoms.rattle(0.02, seed=1)
    explanation = _explain(EMT(backend="torch"), atoms)
    assert explanation.graph_break_count == 0
    assert explanation.graph_count == 1


def test_do_torch_fast_path_matches_autoray():
    import autoray as ar

    from arrayff.core.dispatch import do

    x = torch.linspace(0.1, 2.0, 7, dtype=torch.float64)
    for name in ("exp", "sqrt", "sum", "where"):
        args = (x > 1.0, x, -x) if name == "where" else (x,)
        assert torch.equal(do(name, *args), ar.do(name, *args))
    stacked = do("stack", [x, x])
    assert stacked.shape == (2, 7)
    m = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4) - 5.0
    for name in ("sum", "max", "min"):
        for kwargs in (
            {},
            {"axis": -1},
            {"axis": (0, 2)},
            {"axis": 1, "keepdims": True},
            {"keepdims": True},
        ):
            # NumPy is the reference: autoray itself rejects some of these
            # (``keepdims`` without ``axis``).
            expected = getattr(np, name)(m.numpy(), **kwargs)
            got = do(name, m, **kwargs)
            assert got.shape == expected.shape, (name, kwargs)
            np.testing.assert_array_equal(got.numpy(), expected)
    assert torch.equal(do("sum", m, -1), ar.do("sum", m, -1))
    for name in ("concatenate", "stack"):
        for args in (([m, m],), ([m, m], 1), ([m, m], -1)):
            assert torch.equal(do(name, *args), ar.do(name, *args))
    assert torch.equal(do("clip", m, -1.0, 3.0), ar.do("clip", m, -1.0, 3.0))
    assert torch.equal(do("clip", m, a_max=2.0), ar.do("clip", m, a_max=2.0))
    np.testing.assert_allclose(
        do("einsum", "i,i->", x, x).item(), float((x * x).sum())
    )
