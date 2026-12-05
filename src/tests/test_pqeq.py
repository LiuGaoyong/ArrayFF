"""PQEq: conservation, shell balance, forces, the QEq limit, induced dipoles."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.models.electrostatics import QEq
from arrayff.models.electrostatics.pqeq import (
    PQEq,
    _kernel_derivatives,
    _pair_beta,
)

_OH = dict(
    chi={1: 4.5, 8: 8.5},
    J={1: 12.0, 8: 10.0},
    radius={1: 0.35, 8: 0.30},
    spring={1: 300.0, 8: 400.0},
    charge={1: 1.0, 8: 6.0},
)


def _hydroxyl() -> Atoms:
    return Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])


def test_charge_conservation_and_shell_balance():
    atoms = _hydroxyl()
    model = PQEq(**_OH)
    charges, displacement = model.relax(atoms)
    assert charges.sum() == pytest.approx(0.0, abs=1e-10)
    gradient, _ = model._shell_step(atoms, displacement, charges)
    assert np.max(np.abs(gradient)) < 1e-8


def test_relax_converges_on_rattled_water():
    # Preconditioned Newton alone missed the charge response and needed
    # ~170 iterations here (it stopped at |g| ~ 2.5e-6 after 100).
    atoms = Atoms(
        "OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]
    )
    atoms.rattle(0.02, seed=3)
    model = PQEq(**_OH)
    charges, displacement = model.relax(atoms)
    assert model.iterations <= 30
    gradient, _ = model._shell_step(atoms, displacement, charges)
    assert np.max(np.abs(gradient)) < model.tol


def test_forces_match_finite_differences():
    atoms = _hydroxyl()
    model = PQEq(**_OH, solver_method="dense")
    forces = model.energy_and_forces(atoms)[1]
    step = 1e-5
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            plus = atoms.copy()
            minus = atoms.copy()
            plus.positions[atom, axis] += step
            minus.positions[atom, axis] -= step
            numeric[atom, axis] = -(model.energy(plus) - model.energy(minus))
            numeric[atom, axis] /= 2.0 * step
    np.testing.assert_allclose(forces, numeric, atol=1e-6)


def test_cg_matches_dense():
    atoms = _hydroxyl()
    dense = PQEq(**_OH, solver_method="dense").charges(atoms)
    iterative = PQEq(**_OH, solver_method="cg").charges(atoms)
    np.testing.assert_allclose(iterative, dense, atol=1e-8)


def test_infinite_spring_matches_gaussian_qeq():
    atoms = _hydroxyl()
    radius = 0.4
    params = dict(
        chi={1: 4.0, 8: 7.0},
        J={1: 10.0, 8: 10.0},
        radius={1: radius, 8: radius},
        spring={1: 1.0e8, 8: 1.0e8},
        charge={1: 1.0, 8: 1.0},
        lam=0.5,
    )
    model = PQEq(**params, solver_method="dense")
    alpha = params["lam"] / (2.0 * radius**2)
    beta = _pair_beta(alpha, alpha)
    reference = QEq(
        chi=params["chi"],
        J=params["J"],
        kernel="gaussian",
        shielding=1.0 / beta,
    )
    np.testing.assert_allclose(
        model.charges(atoms), reference.charges(atoms), atol=1e-5
    )
    energy = model.energy(atoms)
    assert energy == pytest.approx(reference.energy(atoms), abs=1e-5)


def test_induced_dipole_matches_polarizability():
    field = 0.02
    model = PQEq(
        chi=2.0,
        J=10.0,
        radius=0.4,
        spring=200.0,
        charge=1.0,
        field=(field, 0.0, 0.0),
    )
    atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    _charges, displacement = model.relax(atom)
    alpha_i = model.lam / (2.0 * 0.4**2)
    pair = _pair_beta(alpha_i, alpha_i)
    curvature = _kernel_derivatives(pair, 0.0)[2]
    stiffness = 200.0 - model.ke * curvature
    polarizability = 1.0 / stiffness
    # p = -Z u, parallel to the field.
    dipole = -displacement[0, 0]
    assert dipole == pytest.approx(polarizability * field, rel=1e-6)


@pytest.mark.parametrize("implicit", [True, False])
def test_pqeq_torch_parameter_gradient(implicit):
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _hydroxyl()
    module = PQEqTorch(
        [1, 8],
        chi=_OH["chi"],
        J=_OH["J"],
        spring=_OH["spring"],
        radius=_OH["radius"],
        charge=_OH["charge"],
        implicit=implicit,
    )
    energy = module(atoms)
    energy.backward()
    parameters = (module.chi_param, module.raw_J, module.raw_spring)
    analytic = [p.grad.detach().clone() for p in parameters]
    step = 1e-5
    with torch.no_grad():
        for parameter, gradient in zip(parameters, analytic):
            assert float(gradient.abs().sum()) > 0.0
            for index in range(parameter.numel()):
                original = float(parameter[index])
                parameter[index] = original + step
                high = module.energy(atoms)
                parameter[index] = original - step
                low = module.energy(atoms)
                parameter[index] = original
                numeric = (high - low) / (2.0 * step)
                assert float(gradient[index]) == pytest.approx(
                    numeric, rel=1e-5, abs=1e-7
                )


def _implicit_structures() -> dict[str, Atoms]:
    # Geometries whose relax() reaches tol=1e-12 at every perturbed
    # parameter set of the finite differences below; for many others the
    # float64 floor of the shell gradient sits at 1e-12 - 5e-12.
    water = Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.96, 0.02, 0.03], [-0.24, 0.93, 0.05]],
    )
    box = Atoms(
        "OH",
        positions=[[0, 0, 0], [0.96, 0.1, 0.05]],
        cell=[4.0, 4.3, 4.6],
        pbc=True,
    )
    return {"cluster": water, "periodic": box}


def _parameter_gradients(module, loss) -> list:
    import torch

    parameters = (module.chi_param, module.raw_J, module.raw_spring)
    module.zero_grad()
    loss().backward()
    return [
        torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
        for p in parameters
    ]


def _relaxed_differences(module, loss, step: float = 1e-5) -> list:
    """Central differences; every evaluation re-relaxes ``q`` and ``u``."""
    import torch

    parameters = (module.chi_param, module.raw_J, module.raw_spring)
    numeric = []
    for parameter in parameters:
        column = torch.zeros_like(parameter)
        for index in range(parameter.numel()):
            original = float(parameter[index].detach())
            values = []
            for value in (original + step, original - step):
                with torch.no_grad():
                    parameter[index] = value
                values.append(float(loss().detach()))
            with torch.no_grad():
                parameter[index] = original
            column[index] = (values[0] - values[1]) / (2.0 * step)
        numeric.append(column)
    return numeric


def _assert_implicit_matches(module, loss) -> None:
    module.implicit = True
    implicit = _parameter_gradients(module, loss)
    module.implicit = False
    explicit = _parameter_gradients(module, loss)
    module.implicit = True
    numeric = _relaxed_differences(module, loss)
    for got, plain, reference in zip(implicit, explicit, numeric):
        expected = reference.numpy()
        assert float(np.abs(expected).max()) > 1e-3
        # Observed agreement ~1e-8 relative; limited by the finite step
        # and by relax(tol=1e-12).
        np.testing.assert_allclose(
            got.numpy(), expected, rtol=1e-5, atol=1e-8
        )
        # Without the implicit term the gradient misses the response.
        assert not np.allclose(plain.numpy(), expected, rtol=1e-2)


@pytest.mark.parametrize("kind", ["cluster", "periodic"])
def test_pqeq_torch_force_gradient_includes_implicit_response(kind):
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _implicit_structures()[kind]
    module = PQEqTorch(
        [1, 8], **_OH, solver_method="dense", tol=1e-12, max_iter=200
    )
    module.train()  # forces_tensor keeps the graph to the parameters
    weights = torch.as_tensor(
        np.random.default_rng(0).normal(size=(len(atoms), 3))
    )

    def loss():
        return (weights * module.forces_tensor(atoms)).sum()

    _assert_implicit_matches(module, loss)


def test_pqeq_torch_stress_gradient_includes_implicit_response():
    torch = pytest.importorskip("torch")
    from arrayff.interfaces.torch import TorchModel

    atoms = _implicit_structures()["periodic"]
    model = TorchModel(
        "pqeq",
        species=[1, 8],
        **_OH,
        solver_method="dense",
        tol=1e-12,
        max_iter=200,
    )
    model.train()
    module = model.component("pqeq")
    weights = torch.as_tensor(
        np.random.default_rng(1).normal(size=(1, 3, 3))
    )

    def loss():
        out = model(atoms, forces=True, stress=True)
        return (weights * out["stress"]).sum()

    _assert_implicit_matches(module, loss)


def test_pqeq_torch_implicit_keeps_values():
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _implicit_structures()["periodic"]
    results = []
    for implicit in (True, False):
        module = PQEqTorch(
            [1, 8], **_OH, solver_method="dense", implicit=implicit
        )
        system, nbrs, params = module._context(atoms)
        energy = module.total_energy(system, nbrs, params)
        results.append(
            (
                params["charges"].detach(),
                params["displacement"].detach(),
                energy.detach(),
                module.forces_tensor(atoms).detach(),
            )
        )
    for a, b in zip(*results):
        assert torch.equal(a, b)


def _rattled_cell() -> Atoms:
    """Mixed O/H cell: shells are pulled off their cores by neighbours."""
    crystal = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms = Atoms(
        "OH2H", positions=crystal.positions, cell=crystal.cell, pbc=True
    )
    atoms.rattle(0.1, seed=2)
    return atoms


def test_periodic_relax_converges_with_balanced_shells():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    charges, displacement = model.relax(atoms)
    assert charges.sum() == pytest.approx(0.0, abs=1e-8)
    assert np.max(np.linalg.norm(displacement, axis=1)) > 1e-4
    gradient, _ = model._shell_step(atoms, displacement, charges)
    assert np.max(np.abs(gradient)) < 1e-8


def test_periodic_forces_match_finite_differences():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    forces = model.energy_and_forces(atoms)[1]
    step = 1e-5
    numeric = np.zeros_like(forces)
    for atom in range(len(atoms)):
        for axis in range(3):
            plus = atoms.copy()
            minus = atoms.copy()
            plus.positions[atom, axis] += step
            minus.positions[atom, axis] -= step
            numeric[atom, axis] = -(model.energy(plus) - model.energy(minus))
            numeric[atom, axis] /= 2.0 * step
    np.testing.assert_allclose(forces, numeric, atol=1e-6)


def test_periodic_stress_matches_finite_differences():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    stress = model.evaluate(atoms, properties=("stress",))["stress"]
    numeric = model.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(
        np.reshape(stress, (3, 3)), np.reshape(numeric, (3, 3)), atol=1e-5
    )


def test_site_neighbor_table_reused_at_fixed_geometry(monkeypatch):
    """The 2N core/shell pair table is rebuilt once per distinct geometry.

    Several ``_ghost`` calls at the same shell displacement (what one
    ``relax()`` iteration does between the shell step and the accepted
    line-search trial) must hit :class:`NeighborCache`, not rebuild the
    table from scratch every time.
    """
    from arrayff.neighbors._table import NeighborEdgeList

    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense", site_skin=0.0)

    calls = {"n": 0}
    original = NeighborEdgeList.from_ase.__func__

    def counted(cls, *args, **kwargs):
        calls["n"] += 1
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(NeighborEdgeList, "from_ase", classmethod(counted))

    displacement = np.full((len(atoms), 3), 0.01)
    for _ in range(5):
        model._ghost(atoms, displacement)
    assert calls["n"] == 1

    other = np.full((len(atoms), 3), 0.02)
    model._ghost(atoms, other)
    assert calls["n"] == 2


def test_site_skin_reuses_the_table_without_changing_the_energy(monkeypatch):
    """A positive ``site_skin`` builds the table once per relax.

    Pairs between the cutoff and cutoff + skin are dropped, so energy,
    forces and stress agree with ``site_skin=0`` to rounding.
    """
    from arrayff.neighbors._table import NeighborEdgeList

    atoms = _rattled_cell().repeat((2, 1, 1))
    props = ("energy", "forces", "stress", "charges")
    exact = PQEq(**_OH, site_skin=0.0).evaluate(atoms, properties=props)

    calls = {"n": 0}
    original = NeighborEdgeList.from_ase.__func__

    def counted(cls, ghost, *args, **kwargs):
        if len(ghost) == 2 * len(atoms):  # the 2N-site table only
            calls["n"] += 1
        return original(cls, ghost, *args, **kwargs)

    monkeypatch.setattr(NeighborEdgeList, "from_ase", classmethod(counted))
    model = PQEq(**_OH, site_skin=0.5)
    skinned = model.evaluate(atoms, properties=props)
    assert calls["n"] == 1
    assert skinned["energy"] == pytest.approx(exact["energy"], abs=1e-10)
    for name in props[1:]:
        np.testing.assert_allclose(
            skinned[name], exact[name], atol=1e-9, err_msg=name
        )
    # A second structure close by reuses the table and still agrees.
    moved = atoms.copy()
    moved.rattle(0.01, seed=5)
    again = model.evaluate(moved, properties=props)
    assert calls["n"] == 1
    fresh = PQEq(**_OH, site_skin=0.0).evaluate(moved, properties=props)
    assert again["energy"] == pytest.approx(fresh["energy"], abs=1e-10)
    np.testing.assert_allclose(again["stress"], fresh["stress"], atol=1e-9)


def test_closed_form_stress_matches_strain_differences():
    """Sheared cell: the virial against central strain differences."""
    atoms = _rattled_cell()
    deform = np.eye(3) + 0.03 * np.random.default_rng(0).normal(size=(3, 3))
    atoms.set_cell(atoms.cell.array @ deform, scale_atoms=True)
    model = PQEq(**_OH)
    charges, displacement = model.relax(atoms)
    np.testing.assert_allclose(
        model._stress(atoms, charges, displacement),
        model._strain_difference(atoms, charges, displacement),
        atol=1e-8,
    )


def _structures():
    return {"cluster": _hydroxyl(), "periodic": _rattled_cell()}


def _properties(atoms: Atoms) -> tuple[str, ...]:
    base = ("energy", "forces", "charges")
    return base + ("stress",) if atoms.pbc.all() else base


@pytest.mark.parametrize("kind", ["cluster", "periodic"])
def test_backend_energy_matches_numpy_kernels(kind):
    """``total_energy`` reproduces the numpy ``_energy_from`` exactly."""
    atoms = _structures()[kind]
    model = PQEq(**_OH, solver_method="dense")
    system, nbrs, params = model._context(atoms)
    charges, displacement = model.relax(atoms)
    reference = model._energy_from(
        atoms, charges, displacement, model._matrix(atoms, displacement)
    )
    energy = float(np.asarray(model.total_energy(system, nbrs, params))[0])
    assert energy == pytest.approx(reference, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("kind", ["cluster", "periodic"])
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backends_agree(kind, backend):
    pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    atoms = _structures()[kind]
    props = _properties(atoms)
    reference = PQEq(**_OH, solver_method="dense").evaluate(
        atoms, properties=props
    )
    for method in ("analytic", "autodiff"):
        model = PQEq(**_OH, solver_method="dense", backend=backend)
        result = model.evaluate(atoms, properties=props, method=method)
        assert result["energy"] == pytest.approx(
            reference["energy"], rel=1e-12, abs=1e-9
        )
        for name in props[1:]:
            np.testing.assert_allclose(
                result[name], reference[name], atol=1e-9, err_msg=name
            )


@pytest.mark.parametrize("kind", ["cluster", "periodic"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_autodiff_matches_analytic(kind, backend):
    pytest.importorskip("autograd" if backend == "numpy" else backend)
    atoms = _structures()[kind]
    props = _properties(atoms)[:2] + _properties(atoms)[3:]
    model = PQEq(**_OH, solver_method="dense", backend=backend)
    analytic = model.evaluate(atoms, properties=props, method="analytic")
    autodiff = model.evaluate(atoms, properties=props, method="autodiff")
    np.testing.assert_allclose(
        autodiff["forces"], analytic["forces"], atol=1e-9
    )
    if "stress" in props:
        # The analytic stress is a central difference (step 1e-5).
        np.testing.assert_allclose(
            autodiff["stress"], analytic["stress"], atol=1e-9
        )


def test_shell_displacements_output():
    atoms = _rattled_cell()
    model = PQEq(**_OH, solver_method="dense")
    out = model.evaluate(
        atoms, properties=("energy", "shell_displacements")
    )
    _charges, displacement = model.relax(atoms)
    np.testing.assert_allclose(out["shell_displacements"], displacement)
    only = model.evaluate(atoms, properties=("shell_displacements",))
    assert set(only) == {"shell_displacements"}


def test_torch_model_pqeq_forward_backward():
    torch = pytest.importorskip("torch")
    from arrayff.interfaces.torch import TorchModel

    atoms = _hydroxyl()
    model = TorchModel(
        "pqeq",
        species=[1, 8],
        chi=_OH["chi"],
        J=_OH["J"],
        spring=_OH["spring"],
        radius=_OH["radius"],
        charge=_OH["charge"],
        solver_method="dense",
    )
    out = model(atoms, forces=True, charges=True)
    reference = PQEq(**_OH, solver_method="dense").evaluate(
        atoms, properties=("energy", "forces", "charges")
    )
    assert float(out["energy"].detach().sum()) == pytest.approx(
        reference["energy"], abs=1e-9
    )
    np.testing.assert_allclose(
        out["forces"].detach().numpy(), reference["forces"], atol=1e-9
    )
    np.testing.assert_allclose(
        out["charges"].detach().numpy(), reference["charges"], atol=1e-9
    )
    loss = out["energy"].sum() + (out["forces"] ** 2).sum()
    loss.backward()
    module = model.component("pqeq")
    for parameter in (module.chi_param, module.raw_J, module.raw_spring):
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
