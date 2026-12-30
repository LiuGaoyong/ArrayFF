"""PQEq: conservation, shell balance, forces, the QEq limit, induced dipoles."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.models.electrostatics import QEq
from arrayff.models.electrostatics.pqeq import (
    PQEq,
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
    # Per Naserifar et al. (JCP 146, 124117, 2017), intra-atom core-shell
    # interaction is purely harmonic: alpha = Z^2 / K_s.
    polarizability = 1.0 / 200.0
    # p = -Z u, parallel to the field.
    dipole = -displacement[0, 0]
    assert dipole == pytest.approx(polarizability * field, rel=1e-6)


def test_pqeq_torch_loads_state_dict_without_radius():
    """Checkpoints from before ``radius`` was trainable still load."""
    pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    module = PQEqTorch([1, 8], **_OH)
    state = module.state_dict()
    radius = state.pop("raw_radius").clone()
    module.load_state_dict(state)
    assert np.array_equal(module.raw_radius.detach().numpy(), radius.numpy())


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
        for parameter, gradient in zip(parameters, analytic, strict=True):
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
    for got, plain, reference in zip(implicit, explicit, numeric, strict=True):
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
    for a, b in zip(*results, strict=True):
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


def test_relax_trial_matches_full_rebuild():
    """The per-relax frame gives the same energy, charges and gradient as
    rebuilding the 2N-site matrix (cluster, periodic, field, both solvers).
    """
    rng = np.random.default_rng(3)
    water = _implicit_structures()["cluster"]
    cases = [
        (_rattled_cell(), {}),
        (water, {}),
        (water, {"field": (0.05, 0.0, 0.02)}),
    ]
    for atoms, extra in cases:
        for method in ("cg", "dense"):
            model = PQEq(**_OH, solver_method=method, **extra)
            frame = model._relax_frame(atoms)
            u = 0.02 * rng.normal(size=(len(atoms), 3))
            energy, charges, gradient, hessian = model._relax_trial(frame, u)
            ref_energy, ref_charges = model._relaxed_energy(atoms, u)
            ref_gradient, ref_hessian = model._shell_step(
                atoms, u, ref_charges
            )
            assert energy == pytest.approx(ref_energy, abs=1e-11)
            np.testing.assert_allclose(charges, ref_charges, atol=1e-11)
            np.testing.assert_allclose(gradient, ref_gradient, atol=1e-10)
            np.testing.assert_allclose(
                hessian[:, None, None] * np.eye(3)[None],
                ref_hessian,
                rtol=1e-12,
            )


def test_relax_trial_rows_follow_table_rebuild():
    """The shell rows cached in the frame are dropped when the Verlet table
    is rebuilt (a shell moved more than ``site_skin / 2``)."""
    atoms = _rattled_cell()
    model = PQEq(**_OH)
    frame = model._relax_frame(atoms)
    rng = np.random.default_rng(7)
    small = 0.02 * rng.normal(size=(len(atoms), 3))
    large = small + np.array([0.4, 0.0, 0.0])
    for u in (small, large, small):
        version = model._site_neighbors.version
        energy, charges, gradient, _ = model._relax_trial(frame, u)
        moved = model._site_neighbors.version != version
        ref_energy, ref_charges = model._relaxed_energy(atoms, u)
        ref_gradient, _ = model._shell_step(atoms, u, ref_charges)
        assert energy == pytest.approx(ref_energy, abs=1e-11)
        np.testing.assert_allclose(charges, ref_charges, atol=1e-11)
        np.testing.assert_allclose(gradient, ref_gradient, atol=1e-10)
        if u is large:
            assert moved


def test_kernel_derivatives_small_distance_series():
    """Near ``r = 0`` the derivatives follow the series of erf(x)/x."""
    from arrayff.models.electrostatics.pqeq import _kernel_derivatives_array

    beta = np.full(4, 1.3)
    contact = 2.0 * 1.3 / np.sqrt(np.pi)
    # Leading order; the next term is O((beta r)^2) relative.
    small = np.array([1e-9, 1e-8, 1e-7, 1e-5])
    _, first, second = _kernel_derivatives_array(beta, small)
    np.testing.assert_allclose(
        first, contact * 1.3**2 * small * (-2.0 / 3.0), rtol=1e-6
    )
    np.testing.assert_allclose(
        second, np.full(4, contact * 1.3**2 * (-2.0 / 3.0)), rtol=1e-6
    )
    # Continuous across the switch to the closed form at beta r = 0.05.
    edge = 0.05 / 1.3 * np.array([1.0 - 1e-9, 1.0 + 1e-9])
    _, first, second = _kernel_derivatives_array(beta[:2], edge)
    assert first[0] == pytest.approx(first[1], rel=1e-7)
    assert second[0] == pytest.approx(second[1], rel=1e-7)


def test_pqeq_torch_radius_gradient_matches_finite_differences():
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _implicit_structures()["cluster"]
    module = PQEqTorch(
        [1, 8], **_OH, solver_method="dense", tol=1e-12, max_iter=200
    )
    module.train()
    weights = torch.as_tensor(
        np.random.default_rng(4).normal(size=(len(atoms), 3))
    )
    losses = {
        "energy": lambda: module.energy_tensor(atoms),
        "forces": lambda: (weights * module.forces_tensor(atoms)).sum(),
    }
    for name, loss in losses.items():
        module.zero_grad()
        loss().backward()
        assert module.raw_radius.grad is not None
        analytic = module.raw_radius.grad.detach().clone().numpy()
        numeric = np.zeros_like(analytic)
        step = 1e-5
        for index in range(module.raw_radius.numel()):
            original = float(module.raw_radius[index].detach())
            values = []
            for value in (original + step, original - step):
                with torch.no_grad():
                    module.raw_radius[index] = value
                values.append(float(loss().detach()))
            with torch.no_grad():
                module.raw_radius[index] = original
            numeric[index] = (values[0] - values[1]) / (2.0 * step)
        assert float(np.abs(numeric).max()) > 1e-3, name
        np.testing.assert_allclose(
            analytic, numeric, rtol=1e-5, atol=1e-8, err_msg=name
        )


def _dense_sensitivity(module, system, nbrs, params, thetas):
    """Reference ``S`` from the explicit bordered KKT matrix (old code)."""
    import torch

    charges = params["charges"]
    n = int(charges.shape[0])
    size = 4 * n
    state = torch.cat([charges, params["displacement"].reshape(-1)])
    state = state.detach().clone().requires_grad_(True)
    trial = dict(params)
    trial.update(module.element_parameters(system.elements))
    trial["charges"] = state[:n]
    trial["displacement"] = state[n:].reshape(n, 3)
    energy = module.total_energy(system, nbrs, trial).sum()
    (gradient,) = torch.autograd.grad(energy, state, create_graph=True)
    rows = torch.autograd.grad(
        gradient,
        [state, *thetas],
        grad_outputs=torch.eye(size, dtype=state.dtype),
        is_grads_batched=True,
        allow_unused=True,
        materialize_grads=True,
    )
    mixed = torch.cat([r.reshape(size, -1) for r in rows[1:]], dim=1)
    bordered = torch.zeros((size + 1, size + 1), dtype=state.dtype)
    bordered[:size, :size] = 0.5 * (rows[0] + rows[0].T)
    bordered[:size, size] = 0.0
    bordered[:n, size] = 1.0
    bordered[size, :n] = 1.0
    rhs = torch.cat([-mixed, mixed.new_zeros((1, mixed.shape[1]))])
    return torch.linalg.solve(bordered, rhs)[:size].detach()


@pytest.mark.parametrize("kind", ["cluster", "periodic"])
def test_pqeq_torch_matrix_free_sensitivity_matches_dense(kind):
    """The MINRES / Hessian-vector solve equals the dense KKT solve."""
    pytest.importorskip("torch")
    from arrayff.models.electrostatics import _torch as module_file
    from arrayff.models.electrostatics.pqeq import PQEq as Plain

    atoms = _implicit_structures()[kind]
    if kind == "periodic":
        atoms = _rattled_cell()
    module = module_file.PQEqTorch(
        [1, 8],
        **_OH,
        solver_method="dense",
        tol=1e-12,
        max_iter=200,
        implicit_solver="minres",
    )
    module._install()
    system, nbrs, params = Plain._context(module, atoms)
    thetas = list(module._trainable())
    reference = _dense_sensitivity(module, system, nbrs, params, thetas)
    captured = {}
    original = module_file._projected_minres

    def spy(hvp, rhs, precondition, **kwargs):
        captured["S"] = original(hvp, rhs, precondition, **kwargs)
        return captured["S"]

    module_file._projected_minres = spy
    try:
        module._implicit_state(system, nbrs, params)
    finally:
        module_file._projected_minres = original
    got = captured["S"].T
    assert got.shape == reference.shape
    scale = float(reference.abs().max())
    assert float((got - reference).abs().max()) < 1e-7 * scale
    # The response keeps the total charge: c^T S = 0.
    n = len(atoms)
    assert float(got[:n].sum(dim=0).abs().max()) < 1e-8 * scale


def test_pqeq_torch_keeps_caches_while_parameters_are_fixed(monkeypatch):
    """Unchanged parameters keep the numpy caches across evaluations."""
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _rattled_cell()
    module = PQEqTorch([1, 8], **_OH, solver_method="dense")
    calls = {"n": 0}
    original = PQEq._invalidate

    def counted(self):
        calls["n"] += 1
        original(self)

    monkeypatch.setattr(PQEq, "_invalidate", counted)
    first = module.energy(atoms)
    for _ in range(3):
        assert module.energy(atoms) == first
    assert calls["n"] == 0
    with torch.no_grad():
        module.raw_radius[0] += 0.01
    moved = module.energy(atoms)
    assert calls["n"] == 1
    assert moved != first
    # The numpy side follows the new radius (cutoff and Gaussian width).
    rebuilt = PQEq(
        chi=_OH["chi"],
        J=_OH["J"],
        radius={
            1: float(torch.exp(module.raw_radius[0].detach())),
            8: float(torch.exp(module.raw_radius[1].detach())),
        },
        spring=_OH["spring"],
        charge=_OH["charge"],
        solver_method="dense",
    )
    assert rebuilt.energy(atoms) == pytest.approx(moved, rel=1e-12)


@pytest.mark.parametrize("kind", ["cluster", "periodic"])
def test_pqeq_torch_dense_and_minres_paths_agree(kind):
    """Both implicit solvers give the same force-loss parameter gradient."""
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    atoms = _implicit_structures()["cluster"]
    if kind == "periodic":
        atoms = _rattled_cell()
    weights = torch.as_tensor(
        np.random.default_rng(5).normal(size=(len(atoms), 3))
    )
    results = []
    for solver in ("dense", "minres"):
        module = PQEqTorch(
            [1, 8],
            **_OH,
            solver_method="dense",
            tol=1e-12,
            max_iter=200,
            implicit_solver=solver,
        )
        module.train()
        (weights * module.forces_tensor(atoms)).sum().backward()
        results.append(
            torch.cat([p.grad.reshape(-1) for p in module._trainable()])
        )
    dense, minres = results
    scale = float(dense.abs().max())
    assert scale > 1e-3
    assert float((minres - dense).abs().max()) <= 1e-7 * scale


def test_pqeq_torch_implicit_solver_selection(monkeypatch):
    """``auto`` uses the dense solve up to ``implicit_dense_max_size``."""
    pytest.importorskip("torch")
    from arrayff.models.electrostatics import _torch as module_file

    atoms = _rattled_cell()  # 4 atoms: 4N = 16
    used = []

    def spy(name, original):
        def wrapped(*args, **kwargs):
            used.append(name)
            return original(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(
        module_file,
        "_dense_sensitivity",
        spy("dense", module_file._dense_sensitivity),
    )
    monkeypatch.setattr(
        module_file,
        "_projected_minres",
        spy("minres", module_file._projected_minres),
    )
    expected = {
        ("auto", 128): "dense",
        ("auto", 15): "minres",
        ("auto", 16): "dense",
        ("dense", 0): "dense",
        ("minres", 10**6): "minres",
    }
    for (solver, limit), name in expected.items():
        used.clear()
        module = module_file.PQEqTorch(
            [1, 8],
            **_OH,
            solver_method="dense",
            implicit_solver=solver,
            implicit_dense_max_size=limit,
        )
        module.energy_tensor(atoms)
        assert used == [name], (solver, limit)
    with pytest.raises(ValueError):
        module_file.PQEqTorch([1, 8], **_OH, implicit_solver="cg")


def test_pqeq_universal_preset_heteronuclear_and_export(tmp_path) -> None:
    """103-element universal preset: charge transfer, manual FD & export."""
    import json

    from ase.cluster import Octahedron

    from arrayff.io.export import export
    from arrayff.models.electrostatics.pqeq import (
        PQEQ_UNIVERSAL_LAM,
        PQEQ_UNIVERSAL_PARAMETERS,
    )

    assert len(PQEQ_UNIVERSAL_PARAMETERS) == 103
    # Heteronuclear Cu-Ag Janus cluster (real charge transfer & shell relax).
    atoms = Octahedron("Cu", 3, 1)
    atoms.positions -= atoms.get_center_of_mass()
    atoms.numbers[atoms.positions[:, 2] > 0.0] = 47
    atoms.rattle(0.05, seed=4)

    model = PQEq(preset="universal", solver_method="dense", backend="numpy")
    assert model.lam == pytest.approx(PQEQ_UNIVERSAL_LAM)
    out = model.evaluate(atoms, properties=("energy", "forces", "charges"))
    assert float(np.sum(out["charges"])) == pytest.approx(0.0, abs=1e-8)
    assert float(np.max(np.abs(out["charges"]))) > 1e-3
    assert float(np.max(np.abs(out["forces"]))) > 1e-3
    assert np.isfinite(out["energy"])

    # True manual central finite differences for forces on a subset of atoms.
    h = 1e-5
    f_fd = np.zeros((3, 3), dtype=float)
    for idx in range(3):
        for axis in range(3):
            a_p = atoms.copy()
            a_p.positions[idx, axis] += h
            a_m = atoms.copy()
            a_m.positions[idx, axis] -= h
            f_fd[idx, axis] = -(
                model.energy(a_p) - model.energy(a_m)
            ) / (2.0 * h)
    np.testing.assert_allclose(out["forces"][:3], f_fd, rtol=1e-5, atol=1e-5)

    # Export preserves the universal 103-element table, not the 5-element one.
    out_json = tmp_path / "pqeq_univ.json"
    export(model, out_json)
    payload = json.loads(out_json.read_text())
    assert payload["preset"] == "universal"
    assert len(payload["chi"]) == 103
    assert "47" in payload["chi"]

    # Also covers heavy elements outside the 5-element default table (Ag, Pt).
    dimer = Atoms("PtAg", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    res = model.evaluate(dimer, properties=("energy", "charges"))
    assert np.isfinite(res["energy"])
    assert float(np.sum(res["charges"])) == pytest.approx(0.0, abs=1e-8)


def test_pqeq_torch_universal_preset() -> None:
    pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    dimer = Atoms("PtAg", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    ref = PQEq(preset="universal", solver_method="dense", backend="numpy")
    mod = PQEqTorch([47, 78], preset="universal", solver_method="dense")
    assert mod.energy(dimer) == pytest.approx(ref.energy(dimer), rel=1e-10)
    plain = mod.as_potential()
    assert plain.preset == "universal"
    assert plain.energy(dimer) == pytest.approx(ref.energy(dimer), rel=1e-10)


def test_pqeq_universal_atomic_polarizabilities_and_field_relax() -> None:
    """Naserifar 2017 universal preset reproduces exact single-atom
    polarizabilities (no spurious intra-atom core-shell Coulomb coupling) and
    multi-atom molecules relax cleanly in an external electric field.
    """
    from arrayff.models.electrostatics.pqeq import PQEQ_UNIVERSAL_PARAMETERS

    model = PQEq(preset="universal", solver_method="dense", backend="numpy")
    # Experimental/reference polarizabilities (A^3): q_s^2 * ke / k_s.
    expected_alpha = {1: 0.163, 6: 1.67, 8: 0.802, 29: 6.20}
    field = np.array([0.02, 0.0, 0.0])
    model_f = PQEq(
        preset="universal",
        field=tuple(field),
        solver_method="dense",
        backend="numpy",
    )
    for z, alpha_ref in expected_alpha.items():
        atom = Atoms(numbers=[z], positions=[[0.0, 0.0, 0.0]])
        _q, disp = model_f.relax(atom)
        qs = PQEQ_UNIVERSAL_PARAMETERS[z][4]
        # Induced dipole p = -q_s * u = alpha * E / ke (in e*A vs V/A).
        alpha_num = -qs * disp[0, 0] * model.ke / field[0]
        assert alpha_num == pytest.approx(alpha_ref, rel=2e-2)

    # Multi-atom H2O in external electric field must relax without error and
    # match manual finite-difference forces.
    h2o = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    res = model_f.evaluate(h2o, properties=("energy", "forces", "charges"))
    assert np.isfinite(res["energy"])
    assert np.all(np.isfinite(res["forces"]))
    h = 1e-5
    f_fd = np.zeros_like(res["forces"])
    for idx in range(len(h2o)):
        for axis in range(3):
            ap, am = h2o.copy(), h2o.copy()
            ap.positions[idx, axis] += h
            am.positions[idx, axis] -= h
            f_fd[idx, axis] = -(
                model_f.energy(ap) - model_f.energy(am)
            ) / (2.0 * h)
    np.testing.assert_allclose(res["forces"], f_fd, rtol=1e-5, atol=1e-5)


def test_pqeq_periodic_single_species_rank1_and_empty_atoms() -> None:
    """Periodic single-species FCC Cu (near-singular Ewald Hessian) and empty
    Atoms() both evaluate cleanly without Cholesky failure or IndexError.
    """
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu.rattle(0.05, seed=2)
    for method in ("dense", "cg"):
        model = PQEq(preset="universal", solver_method=method, backend="numpy")
        res = model.evaluate(
            cu, properties=("energy", "forces", "stress", "charges")
        )
        assert np.isfinite(res["energy"])
        assert float(np.sum(res["charges"])) == pytest.approx(0.0, abs=1e-10)
        assert np.all(np.isfinite(res["forces"]))

    empty = Atoms()
    out = PQEq(preset="universal", backend="numpy").evaluate(
        empty, properties=("energy", "forces", "charges")
    )
    assert out["energy"] == 0.0
    assert out["forces"].shape == (0, 3)
    assert out["charges"].shape == (0,)

    # Empty periodic cell on PQEq + empty Atoms on PQEqTorch(implicit=True).
    empty_pbc = Atoms(cell=[10.0, 10.0, 10.0], pbc=True)
    out_p = PQEq(preset="universal", backend="numpy").evaluate(
        empty_pbc, properties=("energy", "forces", "stress", "charges")
    )
    assert out_p["energy"] == 0.0
    assert out_p["stress"].shape == (3, 3)
    pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import PQEqTorch

    mod_e = PQEqTorch([1, 8], **_OH, implicit=True)
    e_empty = mod_e.energy_tensor(empty)
    assert float(e_empty.detach()) == 0.0


def test_pqeq_warm_start_and_cached_core_neighbors_match_cold_eval() -> None:
    mol = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    kw = dict(**_OH, site_skin=0.5, tol=1e-9)
    warm_model = PQEq(**kw)
    warm_model.energy_and_forces(mol)
    step2 = mol.copy()
    step2.positions[1, 0] += 0.02
    e_warm, f_warm = warm_model.energy_and_forces(step2)
    s_warm = warm_model.stress(step2)

    cold_model = PQEq(**kw)
    e_cold, f_cold = cold_model.energy_and_forces(step2)
    s_cold = cold_model.stress(step2)
    assert e_warm == pytest.approx(e_cold, abs=1e-9)
    np.testing.assert_allclose(f_warm, f_cold, atol=1e-7)
    np.testing.assert_allclose(s_warm, s_cold, atol=1e-7)


def test_pqeq_pair_terms_numpy_matches_solver() -> None:
    from arrayff.models.electrostatics._pqeq_relax import _pqeq_pair_terms_numpy
    from arrayff.neighbors.container import Neighbors

    rng = np.random.default_rng(7)
    r = rng.uniform(0.5, 8.0, size=64)
    si = rng.integers(0, 2, size=64)
    sj = rng.integers(0, 2, size=64)

    for atoms in (
        Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]], pbc=False),
        Atoms(
            "OH",
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        ),
    ):
        model = PQEq(**_OH)
        kernel, solver, kparams, _, reciprocal = model._coulomb_setup(atoms)
        context = Neighbors(
            pairs=None,  # type: ignore[arg-type]
            reciprocal=reciprocal,
        )
        alpha_el = np.asarray(kparams["alpha"], dtype=np.float64)
        beta_ss = np.sqrt(
            (alpha_el[:, None] * alpha_el[None, :])
            / (alpha_el[:, None] + alpha_el[None, :])
        )
        ewald_alpha = (
            float(reciprocal.alpha) if reciprocal is not None else None
        )
        ewald_rc = (
            getattr(reciprocal, "cutoff", None)
            if reciprocal is not None
            else None
        )
        phi_ref, dphi_ref = solver.pair_terms(
            r, si, sj, kernel, kparams, context, with_derivative=True
        )
        phi_np, dphi_np = _pqeq_pair_terms_numpy(
            r, si, sj, beta_ss, ewald_alpha, ewald_rc, with_derivative=True
        )
        assert dphi_np is not None
        np.testing.assert_allclose(phi_np, phi_ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(dphi_np, dphi_ref, rtol=1e-12, atol=1e-13)
