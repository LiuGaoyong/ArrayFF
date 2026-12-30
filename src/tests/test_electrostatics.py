"""Electrostatics building blocks: kernels, solvers, charge models."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.core.exceptions import ScopeError
from arrayff.core.switching import quintic_switch, reaxff_taper
from arrayff.models.electrostatics import (
    EEM,
    DirectSolver,
    EwaldSolver,
    GaussianKernel,
    QEq,
    ReaxFFShieldedKernel,
)
from arrayff.models.registry import build_potential

CHI = {8: 8.5, 1: 4.5}
J = {8: 10.0, 1: 12.0}
SALT = dict(chi={11: 2.8, 17: 8.3}, J={11: 6.0, 17: 9.4})
GAMMA = {11: 0.65, 17: 0.80}


def _water():
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


def _salt():
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    atoms.rattle(0.1, seed=3)
    return atoms


def _numeric_derivative(fn, r, step=1e-6):
    return (fn(r + step)[0] - fn(r - step)[0]) / (2 * step)


@pytest.mark.parametrize(
    "fn",
    [
        lambda r: quintic_switch(r, 2.0, 5.0),
        lambda r: reaxff_taper(r, 5.0),
    ],
)
def test_switch_derivatives(fn):
    r = np.linspace(0.5, 6.0, 300)
    np.testing.assert_allclose(
        fn(r)[1], _numeric_derivative(fn, r), atol=1e-7
    )


def test_reaxff_taper_vanishes_at_cutoff():
    value, derivative = reaxff_taper(np.array([0.0, 5.0, 6.0]), 5.0)
    np.testing.assert_allclose(value, [1.0, 0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(derivative, 0.0, atol=1e-14)


def test_reaxff_kernel_derivative():
    kernel = ReaxFFShieldedKernel({1: 0.8}, cutoff=8.0)
    params = kernel.element_parameters(np.array([1]))
    index = np.zeros(200, dtype=int)
    r = np.linspace(0.3, 9.0, 200)

    def fn(x):
        return kernel.full(x, index, index, params)

    np.testing.assert_allclose(fn(r)[1], _numeric_derivative(fn, r), atol=1e-7)
    # The shielding keeps the kernel finite at short range.
    assert np.all(np.isfinite(fn(np.array([1e-6]))[0]))


def test_eem_equals_qeq_with_doubled_hardness():
    atoms = _water()
    eem = EEM(chi=CHI, eta={z: 0.5 * j for z, j in J.items()})
    qeq = QEq(chi=CHI, J=J)
    props = ("energy", "forces", "charges")
    a = eem.evaluate(atoms, properties=props)
    b = qeq.evaluate(atoms, properties=props)
    for name in props:
        np.testing.assert_allclose(a[name], b[name], atol=1e-12)


def test_eem_is_registered():
    built = build_potential("eem", chi=CHI, eta=J)
    assert isinstance(built, EEM)
    assert built.charges(_water()).sum() == pytest.approx(0.0, abs=1e-12)


def test_reaxff_kernel_periodic_uses_direct_solver():
    atoms = _salt()
    calc = EEM(
        chi=SALT["chi"],
        eta=SALT["J"],
        kernel=ReaxFFShieldedKernel(GAMMA, cutoff=10.0),
    )
    assert isinstance(calc._solver_for_atoms(atoms), DirectSolver)
    result = calc.evaluate(
        atoms, properties=("energy", "forces", "stress", "charges")
    )
    assert result["charges"].sum() == pytest.approx(0.0, abs=1e-10)
    step = 1e-5
    numeric = np.zeros(3)
    for axis in range(3):
        moved = atoms.copy()
        moved.positions[0, axis] += step
        plus = calc.energy(moved)
        moved.positions[0, axis] -= 2 * step
        minus = calc.energy(moved)
        numeric[axis] = -(plus - minus) / (2 * step)
    np.testing.assert_allclose(result["forces"][0], numeric, atol=1e-6)
    fd = calc.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(result["stress"], fd, atol=1e-6)


def test_reaxff_kernel_analytic_matches_autodiff():
    pytest.importorskip("autograd")
    atoms = _salt()
    calc = EEM(
        chi=SALT["chi"],
        eta=SALT["J"],
        kernel=ReaxFFShieldedKernel(GAMMA, cutoff=8.0),
        charge_response="relaxed",
    )
    props = ("energy", "forces", "stress")
    analytic = calc.evaluate(atoms, properties=props, method="analytic")
    autodiff = calc.evaluate(atoms, properties=props, method="autodiff")
    for name in props:
        np.testing.assert_allclose(analytic[name], autodiff[name], atol=1e-8)


def test_direct_solver_rejects_untapered_periodic_kernel():
    calc = QEq(**SALT, kernel="gaussian")
    calc.solver = "direct"
    with pytest.raises(ScopeError, match="Ewald"):
        calc.energy(_salt())


def test_ewald_rejects_clusters():
    calc = QEq(chi=CHI, J=J, kernel=GaussianKernel(1.0))
    calc.solver = EwaldSolver()
    with pytest.raises(ScopeError, match="periodic"):
        calc.energy(_water())


def test_hardness_matrix_is_symmetric():
    matrix = QEq(**SALT, kernel="gaussian").hardness_matrix(_salt())
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)


def test_composite_charges_match_charge_model():
    atoms = _water()
    qeq = QEq(chi=CHI, J=J)
    composite = build_potential(
        "lj+qeq",
        lj={"sigma": 3.0, "epsilon": 0.01, "cutoff": 6.0},
        qeq={"chi": CHI, "J": J},
    )
    np.testing.assert_allclose(
        composite.evaluate(atoms, properties=("charges",))["charges"],
        qeq.charges(atoms),
        atol=1e-12,
    )


def test_charges_do_not_need_autodiff_method():
    atoms = _water()
    result = QEq(chi=CHI, J=J, method="autodiff").evaluate(
        atoms, properties=("charges",)
    )
    assert result["charges"].shape == (3,)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_qeq_jit_matches_eager(backend):
    import warnings

    module = pytest.importorskip(backend)
    if backend == "jax":
        from arrayff.core import enable_x64

        enable_x64()
    else:
        warnings.filterwarnings("ignore", category=module.jit.TracerWarning)
        warnings.filterwarnings(
            "ignore", message=r"`torch.jit.trace` is deprecated"
        )
    atoms = _salt()
    props = ("energy", "forces", "stress", "charges")
    eager = QEq(**SALT, kernel="gaussian", backend=backend)
    jitted = QEq(**SALT, kernel="gaussian", backend=backend, jit=True)
    a = eager.evaluate(atoms, properties=props)
    b = jitted.evaluate(atoms, properties=props)
    assert b["energy"] == pytest.approx(a["energy"], rel=1e-12)
    for name in ("forces", "stress", "charges"):
        np.testing.assert_allclose(b[name], a[name], atol=1e-10)
    cache = jitted._evaluator._cache
    assert len(cache) >= 1 and not cache.failed()


def test_cg_matches_dense_and_warm_starts():
    atoms = _water()
    dense = QEq(
        chi=CHI, J=J, solver_method="dense", backend="numpy"
    ).charges(atoms)
    iterative = QEq(chi=CHI, J=J, solver_method="cg", backend="numpy")
    first = iterative.charges(atoms)
    assert iterative._cg_warm is not None
    moved = atoms.copy()
    moved.positions[1, 0] += 0.02
    second = iterative.charges(moved)
    reference = QEq(chi=CHI, J=J).charges(moved)
    np.testing.assert_allclose(first, dense, atol=1e-8)
    np.testing.assert_allclose(second, reference, atol=1e-8)


def test_eem_chemical_potentials_are_equal():
    atoms = _water()
    chi = {8: 8.5, 1: 4.5}
    eem = EEM(chi=chi, eta={8: 5.0, 1: 6.0}, kernel="point")
    charges = eem.charges(atoms)
    hardness = eem.hardness_matrix(atoms)
    electronegativity = np.array([chi[z] for z in atoms.numbers])
    potential = electronegativity + hardness @ charges
    assert charges.sum() == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(potential, potential[0], atol=1e-8)


def test_eem_three_atom_matches_hand_solve():
    """Explicit bordered system for three hydrogens and a point kernel."""
    from arrayff.models.electrostatics.qeq import KE

    atoms = Atoms(
        "H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    chi = 2.0
    eta = 3.0
    charges = EEM(chi=chi, eta=eta, kernel="point").charges(atoms)
    hardness = 2.0 * eta
    distance = np.sqrt(2.0)
    matrix = np.full((3, 3), KE)
    np.fill_diagonal(matrix, hardness)
    matrix[2, 1] = matrix[1, 2] = KE / distance
    bordered = np.zeros((4, 4))
    bordered[:3, :3] = matrix
    bordered[:3, 3] = 1.0
    bordered[3, :3] = 1.0
    expected = np.linalg.solve(bordered, [-chi, -chi, -chi, 0.0])[:3]
    np.testing.assert_allclose(charges, expected, atol=1e-9)


def test_eem_periodic_gaussian_ewald():
    chi = {11: 2.8, 17: 8.3}
    eta = {11: 3.0, 17: 4.7}
    atoms = _salt()
    eem = EEM(chi=chi, eta=eta, kernel="gaussian", solver="ewald")
    charges = eem.charges(atoms)
    assert charges.sum() == pytest.approx(0.0, abs=1e-8)
    potential = np.array([chi[z] for z in atoms.numbers])
    potential = potential + eem.hardness_matrix(atoms) @ charges
    np.testing.assert_allclose(potential, potential[0], atol=1e-6)
    iterative = EEM(
        chi=chi,
        eta=eta,
        kernel="gaussian",
        solver="ewald",
        solver_method="cg",
    )
    np.testing.assert_allclose(iterative.charges(atoms), charges, atol=1e-6)


def test_ewald_half_space_and_matrix_free_cg_match_dense():
    from arrayff.models.electrostatics.solvers.ewald import reciprocal_indices

    atoms = _salt()
    kv = reciprocal_indices(atoms.cell.array, 2.5)
    assert len(kv) > 0
    seen = {tuple(int(x) for x in row) for row in kv}
    for row in kv:
        neg = tuple(-int(x) for x in row)
        assert neg not in seen

    props = ("energy", "forces", "stress", "charges")
    dense = QEq(
        chi=SALT["chi"],
        J=SALT["J"],
        shielding=1.5,
        kernel="gaussian",
        solver_method="dense",
        skin=0.5,
    ).evaluate(atoms, properties=props)
    cg = QEq(
        chi=SALT["chi"],
        J=SALT["J"],
        shielding=1.5,
        kernel="gaussian",
        solver_method="cg",
        skin=0.5,
    ).evaluate(atoms, properties=props)
    for name in props:
        np.testing.assert_allclose(cg[name], dense[name], atol=1e-10)


def test_pme_and_minres_match_ewald():
    from arrayff.models.electrostatics.solvers import EwaldSolver, PMESolver

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.1, seed=3)
    props = ("energy", "forces", "stress", "charges")
    kw = dict(
        chi={11: 2.8, 17: 8.3},
        J={11: 10.0, 17: 12.0},
        shielding=1.5,
        kernel="gaussian",
        backend="numpy",
    )
    ew = QEq(**kw, solver="ewald", solver_method="dense").evaluate(
        atoms, properties=props
    )
    mr = QEq(**kw, solver="ewald", solver_method="minres").evaluate(
        atoms, properties=props
    )
    pme = QEq(
        **kw,
        solver="pme",
        solver_method="minres",
        pme_grid_spacing=0.5,
    ).evaluate(atoms, properties=props)

    for name in props:
        np.testing.assert_allclose(mr[name], ew[name], atol=1e-9)
    np.testing.assert_allclose(pme["energy"], ew["energy"], atol=1e-3)
    np.testing.assert_allclose(pme["forces"], ew["forces"], atol=5e-4)
    np.testing.assert_allclose(pme["stress"], ew["stress"], atol=1e-5)
    np.testing.assert_allclose(pme["charges"], ew["charges"], atol=1e-4)

    # Indefinite H (J < Gaussian self-energy): MINRES still matches dense.
    indef_kw = dict(
        chi={11: 2.8, 17: 8.3},
        J={11: 6.0, 17: 9.4},
        shielding=1.0,
        kernel="gaussian",
        backend="numpy",
    )
    indef_dense = QEq(**indef_kw, solver_method="dense").evaluate(
        atoms, properties=props
    )
    indef_mr = QEq(**indef_kw, solver_method="minres").evaluate(
        atoms, properties=props
    )
    for name in props:
        np.testing.assert_allclose(
            indef_mr[name], indef_dense[name], atol=1e-7
        )

    # solver="auto" switches to PME when N >= pme_threshold (iterative solve).
    auto_small = QEq(
        **kw, solver="auto", solver_method="minres", pme_threshold=100
    )
    assert isinstance(auto_small._solver_for_atoms(atoms), EwaldSolver)
    auto_large = QEq(
        **kw, solver="auto", solver_method="minres", pme_threshold=64
    )
    assert isinstance(auto_large._solver_for_atoms(atoms), PMESolver)


def test_ewald_pme_skin_invariance_rank1_and_torch_minres_grad():
    """Regressions: Ewald/PME skin>0 matches skin=0; near-singular periodic QEq
    stays accurate via rank-1 shift; empty Atoms() works; Torch MINRES/CG has
    no NaN backward on symmetric molecules and keeps grad on repeated calls;
    CoulombTorch.as_potential preserves PME/Ewald parameters.
    """
    from arrayff.models.electrostatics import Coulomb

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    nacl.rattle(0.05, seed=1)
    nacl.set_initial_charges([1.0 if z == 11 else -1.0 for z in nacl.numbers])
    for solver in ("ewald", "pme"):
        c0 = Coulomb(solver=solver, skin=0.0, backend="numpy")
        c1 = Coulomb(solver=solver, skin=1.5, backend="numpy")
        r0 = c0.evaluate(nacl, properties=("energy", "forces", "stress"))
        r1 = c1.evaluate(nacl, properties=("energy", "forces", "stress"))
        assert r1["energy"] == pytest.approx(r0["energy"], abs=1e-10)
        np.testing.assert_allclose(r1["forces"], r0["forces"], atol=1e-10)
        np.testing.assert_allclose(r1["stress"], r0["stress"], atol=1e-10)

    # Near-singular periodic QEq (FCC Cu3Ni): dense & CG agree tightly.
    cu3ni = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu3ni.numbers[0] = 28
    cu3ni.rattle(0.05, seed=4)
    q_kw = dict(
        chi={29: 4.48, 28: 4.40},
        J={29: 7.45, 28: 7.60},
        shielding=1.0,
        kernel="gaussian",
        backend="numpy",
    )
    qd = QEq(**q_kw, solver_method="dense").evaluate(
        cu3ni, properties=("energy", "forces", "charges")
    )
    qc = QEq(**q_kw, solver_method="cg").evaluate(
        cu3ni, properties=("energy", "forces", "charges")
    )
    assert qc["energy"] == pytest.approx(qd["energy"], abs=1e-10)
    np.testing.assert_allclose(qc["charges"], qd["charges"], atol=1e-10)

    # Empty Atoms() on QEq.
    empty = Atoms()
    qe = QEq(**q_kw, solver_method="dense").evaluate(
        empty, properties=("energy", "forces", "charges")
    )
    assert qe["energy"] == 0.0
    assert qe["forces"].shape == (0, 3)
    assert qe["charges"].shape == (0,)

    # PyTorch MINRES/CG relaxed-charge gradient on symmetric CH4 & 2nd call.
    torch = pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import CoulombTorch, QEqTorch

    ch4 = Atoms(
        "CH4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ],
    )
    for sm in ("minres", "cg"):
        mod = QEqTorch(
            [1, 6],
            chi={1: 4.5, 6: 5.3},
            J={1: 13.9, 6: 10.1},
            shielding=1.0,
            kernel="gaussian",
            solver_method=sm,
            charge_response="relaxed",
        )
        for _ in range(2):
            mod.zero_grad()
            sys, nbrs, prm = mod._context(ch4)
            e = mod.total_energy(sys, nbrs, prm).sum()
            e.backward()
            for p in mod.parameters():
                if p.requires_grad:
                    assert p.grad is not None
                    assert bool(torch.isfinite(p.grad).all())

    ct = CoulombTorch(
        [11, 17],
        charges={11: 1.0, 17: -1.0},
        solver="pme",
        ewald_accuracy=1e-6,
        pme_threshold=50,
        pme_grid_spacing=0.6,
        skin=0.4,
    )
    plain = ct.as_potential()
    assert plain._ewald.accuracy == pytest.approx(1e-6)
    assert plain.pme_threshold == 50
    assert plain._pme.grid_spacing == pytest.approx(0.6)
    assert plain.skin == pytest.approx(0.4)

    # backend="numpy" + method="autodiff" on minres, cg, and pme must not hit
    # raw-numpy float(ArrayBox) fast path.
    pytest.importorskip("autograd")
    h2o = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    for sm in ("minres", "cg"):
        qm = QEq(
            chi={1: 4.5, 8: 8.5},
            J={1: 12.0, 8: 10.0},
            shielding=1.0,
            kernel="gaussian",
            solver_method=sm,
            backend="numpy",
        )
        ana = qm.evaluate(
            h2o, properties=("energy", "forces"), method="analytic"
        )
        ad = qm.evaluate(
            h2o, properties=("energy", "forces"), method="autodiff"
        )
        np.testing.assert_allclose(ad["forces"], ana["forces"], atol=1e-10)

    qpme = QEq(
        chi={11: 2.8, 17: 8.3},
        J={11: 10.0, 17: 12.0},
        shielding=1.5,
        kernel="gaussian",
        solver="pme",
        solver_method="minres",
        pme_grid_spacing=0.6,
        backend="numpy",
    )
    ana_p = qpme.evaluate(
        nacl, properties=("energy", "forces", "stress"), method="analytic"
    )
    ad_p = qpme.evaluate(
        nacl, properties=("energy", "forces", "stress"), method="autodiff"
    )
    np.testing.assert_allclose(ad_p["forces"], ana_p["forces"], atol=1e-10)
    np.testing.assert_allclose(ad_p["stress"], ana_p["stress"], atol=1e-10)


def test_empty_atoms_and_empty_periodic_cell_no_crash():
    """Empty Atoms and empty periodic cells must not crash solvers/models."""
    import subprocess
    import sys

    from arrayff.core.system import System
    from arrayff.models.adp import ADP
    from arrayff.models.dispersion import DFTD3
    from arrayff.models.eam import EAM
    from arrayff.models.electrostatics.solvers.pme import PMESolver
    from arrayff.models.emt import EMT
    from arrayff.neighbors._table import NeighborEdgeList
    from arrayff.neighbors.container import Neighbors

    # Subprocess check so a BLAS cblas_dsyrk exit(255) cannot silently pass.
    code = """
from ase import Atoms
from arrayff.models.electrostatics import QEq
empty_pbc = Atoms(cell=[10.0, 10.0, 10.0], pbc=True)
q = QEq(
    chi={1: 4.5},
    J={1: 10.0},
    solver="ewald",
    solver_method="dense",
    backend="numpy",
)
res = q.evaluate(
    empty_pbc, properties=("energy", "forces", "stress", "charges")
)
assert res["energy"] == 0.0
assert res["forces"].shape == (0, 3)
assert res["stress"].shape == (3, 3)
assert res["charges"].shape == (0,)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    empty_pbc = Atoms(cell=[10.0, 10.0, 10.0], pbc=True)
    pme_solver = PMESolver()
    sys0 = System.from_atoms(empty_pbc)
    nbrs0 = Neighbors(pairs=NeighborEdgeList.from_ase(empty_pbc, 5.0))
    mat = pme_solver.lattice_matrix(sys0, nbrs0)
    assert mat.shape == (0, 0)

    for pot in (
        DFTD3(backend="numpy"),
        EAM("Cu_zhou.eam.alloy", backend="numpy"),
        ADP("AlCu.adp", backend="numpy"),
        EMT(backend="numpy"),
        EMT(asap_cutoff=True, backend="numpy"),
    ):
        for atoms in (Atoms(), empty_pbc):
            props = (
                ("energy", "forces", "stress")
                if atoms.cell.rank == 3
                else ("energy", "forces")
            )
            res = pot.evaluate(atoms, properties=props)
            assert res["energy"] == 0.0
            assert res["forces"].shape == (0, 3)
            if "stress" in props:
                assert res["stress"].shape == (3, 3)


def test_krylov_unconverged_warns_and_falls_back_to_quadratic_energy() -> None:
    from arrayff.core.exceptions import AccuracyWarning
    from arrayff.core.optional import is_available

    # Singular system (H == 0, chi_H != chi_O) cannot satisfy stationarity:
    # must warn cleanly and fall back to quadratic energy matching total_energy.
    bad_qeq = QEq(
        chi={1: 1.0, 8: 5.0},
        J={1: 0.0, 8: 0.0},
        ke=0.0,
        solver="direct",
        solver_method="minres",
        backend="numpy",
    )
    two_atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    with pytest.warns(AccuracyWarning, match="did not converge"):
        res_a = bad_qeq.evaluate(
            two_atoms, properties=("energy", "charges"), method="analytic"
        )
    assert np.isfinite(res_a["energy"])
    if is_available("autograd"):
        with pytest.warns(AccuracyWarning, match="did not converge"):
            res_e = bad_qeq.evaluate(
                two_atoms, properties=("energy",), method="autodiff"
            )
        assert res_a["energy"] == pytest.approx(res_e["energy"], abs=1e-8)


def test_qeq_torch_clear_cache_keep_compiled() -> None:
    pytest.importorskip("torch")
    from arrayff.models.electrostatics._torch import QEqTorch

    qeq_t = QEqTorch([1, 8], chi={1: 4.5, 8: 8.7}, J={1: 12.0, 8: 13.0})
    qeq_t.clear_cache(keep_compiled=True)
