"""Tests for BatchedNEB, BatchedDimer, Lanczos, compute_vibrations, TST."""

from __future__ import annotations

import concurrent.futures as cf

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms

from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models import EMT, LennardJones
from arrayff.optimize import (
    BatchedDimer,
    BatchedNEB,
    LanczosSaddleSearch,
    call_dimer,
    call_neb,
    call_neb_raw,
    call_vib,
    compute_vibrations,
    harmonic_tst_rate,
)


def _lj_dimer_cluster() -> Atoms:
    return Atoms(
        "Ar3",
        positions=[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [1.9, 3.2, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
    )


def test_batched_neb_and_call_neb_options():
    pot = LennardJones(sigma=3.4, epsilon=0.01, cutoff=7.0, shift=True)
    calc = ArrayFFCalculator(pot)

    # Periodic crossing path to verify mic=True interpolation
    a0 = Atoms(
        "Ar2",
        positions=[[0.5, 5.0, 5.0], [5.0, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    a1 = Atoms(
        "Ar2",
        positions=[[9.7, 5.0, 5.0], [5.0, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    a0_orig = a0.positions.copy()
    res = call_neb(
        a0,
        calc,
        a1,
        nimages=5,
        method4interpolate="linear",
        optimize_endpoints=False,
        copy_endpoints=True,
        batched=True,
        pre_relax_steps=2,
        max_steps=5,
        fmax=0.2,
        logfile=None,
    )
    # Caller's endpoints untouched
    np.testing.assert_array_equal(a0.positions, a0_orig)
    assert len(res.latest) == 5

    # Direct BatchedNEB evaluation
    imgs = [a0.copy() for _ in range(4)]
    imgs[-1] = a1.copy()
    neb = BatchedNEB(imgs, pot, climb=False)
    neb.interpolate(method="linear", mic=True)
    neb._populate_endpoints()
    forces = neb.get_forces()
    assert forces.shape == (4, 3)
    assert np.all(np.isfinite(forces))

    # allow_shared_calculator path
    imgs2 = [a0.copy() for _ in range(3)]
    imgs2[-1] = a1.copy()
    res2 = call_neb_raw(
        imgs2,
        calc,
        method4interpolate="linear",
        allow_shared_calculator=True,
        max_steps=3,
        logfile=None,
    )
    assert len(res2.latest) == 3


def test_call_dimer_thread_safe_and_guards():
    pot_factory = lambda: ArrayFFCalculator(  # noqa: E731
        LennardJones(sigma=3.4, epsilon=0.01, cutoff=7.0, shift=True)
    )

    def _run_one(seed: int) -> bool:
        at = _lj_dimer_cluster()
        at.set_constraint(FixAtoms(indices=[0, 1]))
        rng = np.random.default_rng(seed)
        disp = np.zeros_like(at.positions)
        disp[2] = rng.uniform(-0.1, 0.1, size=3)
        r = call_dimer(
            at,
            pot_factory(),
            displacement=disp,
            max_steps=5,
            fmax=0.05,
            record_trajectory=False,
            stop_callback=lambda _a, step, _c: step >= 3,
        )
        return len(r.lst) >= 2

    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(_run_one, [1, 2, 3]))
    assert all(results)


def test_batched_dimer_and_lanczos_fd_and_autodiff():
    # Saddle point of Ar3: linear configuration [0, 3.8, 7.6] is a saddle
    # or slightly displaced above the midpoint between two fixed atoms.
    atoms = Atoms(
        "Ar3",
        positions=[[0.0, 0.0, 0.0], [4.2, 0.0, 0.0], [2.1, 0.1, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
    )
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    calc = ArrayFFCalculator(
        LennardJones(sigma=3.4, epsilon=0.01, cutoff=8.0, shift=True)
    )
    init_mode = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    bd = BatchedDimer(calc, max_rotations=4, step_size=0.1)
    res_bd = bd.run(atoms, initial_mode=init_mode, max_steps=6, fmax=0.05)
    assert len(res_bd.lst) >= 2
    assert np.isfinite(res_bd.latest.info["dimer_curvature"])

    lanc_fd = LanczosSaddleSearch(calc, hvp_method="fd", lanczos_steps=6)
    mask = np.array([False, False, True])
    lam_fd, mode_fd = lanc_fd.min_eigenmode(atoms, init_mode, mask)
    assert np.isfinite(lam_fd)
    assert mode_fd.shape == (3, 3)

    torch = pytest.importorskip("torch")
    del torch
    calc_t = ArrayFFCalculator(
        LennardJones(
            sigma=3.4, epsilon=0.01, cutoff=8.0, shift=True, backend="torch"
        )
    )
    lanc_ad = LanczosSaddleSearch(
        calc_t, hvp_method="autodiff", lanczos_steps=6
    )
    lam_ad, _ = lanc_ad.min_eigenmode(atoms, init_mode, mask)
    assert lam_ad == pytest.approx(lam_fd, rel=1e-4, abs=1e-3)

    res_l = lanc_ad.run(atoms, initial_mode=init_mode, max_steps=4, fmax=0.05)
    assert len(res_l.lst) >= 2


def test_compute_vibrations_matches_call_vib_and_autodiff():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.set_constraint(FixAtoms(indices=[0, 1, 2]))
    calc = ArrayFFCalculator(EMT(backend="numpy"))

    freqs_mem, modes_mem = compute_vibrations(
        atoms, calc, respect_constraints=True, batched=True, method="fd"
    )
    freqs_ase, _ = call_vib(
        atoms.copy(),
        calc,
        respect_constraints=True,
        clamp_mode="none",
    )
    assert freqs_mem.shape == (3,)
    assert modes_mem.shape == (3, 4, 3)
    np.testing.assert_allclose(
        np.sort(freqs_mem), np.sort(freqs_ase), atol=1e-2
    )

    # All-fixed 0-DOF structure returns empty arrays cleanly
    all_fixed = atoms.copy()
    all_fixed.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    f0, m0 = compute_vibrations(all_fixed, calc, respect_constraints=True)
    assert f0.size == 0
    assert m0.shape == (0, 4, 3)

    # Autodiff Hessian matches FD
    pytest.importorskip("torch")
    calc_t = ArrayFFCalculator(EMT(backend="torch"))
    freqs_ad, _ = compute_vibrations(
        atoms, calc_t, respect_constraints=True, method="autodiff"
    )
    np.testing.assert_allclose(
        np.sort(freqs_ad), np.sort(freqs_mem), atol=0.5
    )

    # call_vib clamp_mode="signed" preserves imaginary mode signs
    saddle = Atoms(
        "Ar3",
        positions=[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [1.9, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
    )
    saddle.set_constraint(FixAtoms(indices=[0, 1]))
    lj_c = ArrayFFCalculator(
        LennardJones(sigma=3.4, epsilon=0.05, cutoff=8.0, shift=True)
    )
    f_signed, _ = call_vib(
        saddle, lj_c, respect_constraints=True, clamp_mode="signed"
    )
    assert np.any(f_signed < 0.0)


def test_harmonic_tst_rate_treatments():
    r_freqs = np.array([5.0, 120.0, 450.0, 1200.0])
    ts_freqs = np.array([-300.0, 8.0, 440.0, 1180.0])
    for mode in ("clamp", "grimme", "drop"):
        rate, pref, df = harmonic_tst_rate(
            r_freqs,
            ts_freqs,
            barrier=0.8,
            temperature=500.0,
            low_freq_treatment=mode,
            fqmin=20.0,
            degeneracy=2.0,
        )
        assert rate > 0.0 and pref > 0.0 and np.isfinite(df)
        from ase.units import kB

        assert rate == pytest.approx(
            pref * np.exp(-0.8 / (kB * 500.0)), rel=1e-12
        )


def _make_anisotropic_saddle():
    from arrayff.models.base import Capabilities, PotentialBase

    class _Pot(PotentialBase):
        capabilities = Capabilities(
            analytic_forces=True, analytic_stress=False
        )

        def __init__(self) -> None:
            super().__init__(backend="numpy")
            self.eval_count = 0

        def evaluate(
            self,
            atoms: Atoms,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ):
            del method
            self.eval_count += 1
            r = np.asarray(atoms.positions, dtype=float)
            k = np.array([-1.0, 4.0, 6.0], dtype=float)
            e = float(0.5 * np.sum(k * r * r))
            f = -(k * r)
            out = {}
            if "energy" in properties:
                out["energy"] = e
            if "forces" in properties:
                out["forces"] = f
            return out

    return _Pot()


def _make_double_well():
    from arrayff.models.base import Capabilities, PotentialBase

    class _Pot(PotentialBase):
        """1D double well V(x) = (x^2 - 1)^2 + 5*(y^2 + z^2), barrier 1 eV."""

        capabilities = Capabilities(
            analytic_forces=True, analytic_stress=False, batched=True
        )

        def __init__(self) -> None:
            super().__init__(backend="numpy")

        def evaluate(
            self,
            atoms: Atoms,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ):
            del method
            pos = np.asarray(atoms.positions, dtype=float)
            x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
            e = float(np.sum((x**2 - 1.0) ** 2 + 5.0 * (y**2 + z**2)))
            fx = -4.0 * x * (x**2 - 1.0)
            fy = -10.0 * y
            fz = -10.0 * z
            out = {}
            if "energy" in properties:
                out["energy"] = e
            if "forces" in properties:
                out["forces"] = np.column_stack([fx, fy, fz])
            return out

        def evaluate_batch(
            self,
            atoms_list,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ):
            del method
            frames = [
                self.evaluate(a, properties=properties) for a in atoms_list
            ]
            out = {}
            if "energy" in properties:
                out["energy"] = np.array(
                    [r["energy"] for r in frames], dtype=float
                )
            if "forces" in properties:
                out["forces"] = np.concatenate(
                    [r["forces"] for r in frames], axis=0
                )
            return out

    return _Pot()


def test_batched_dimer_rotation_exact_fourier_and_stationary_guard() -> None:
    pot = _make_anisotropic_saddle()
    calc = ArrayFFCalculator(pot)
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    mask = np.ones((1, 3), dtype=bool)
    dimer = BatchedDimer(
        calc, dimer_separation=1e-3, max_rotations=4, rot_angle_tol=1e-6
    )

    # Start tilted 45 deg between negative (-1) and positive (+4) modes.
    n0 = np.array([[1.0, 1.0, 0.0]], dtype=float) / np.sqrt(2.0)
    n_rot, curv, _, _ = dimer._rotate(atoms, n0, mask)
    assert abs(float(n_rot[0, 0])) > 0.99999
    assert curv == pytest.approx(-1.0, abs=1e-5)

    # Stationary eigenmode (already aligned with x) must not jump 90 deg.
    n_exact = np.array([[1.0, 0.0, 0.0]], dtype=float)
    n_rot2, curv2, _, _ = dimer._rotate(atoms, n_exact, mask)
    assert abs(float(n_rot2[0, 0])) > 0.99999
    assert curv2 == pytest.approx(-1.0, abs=1e-5)


def test_neb_shared_calculator_barrier_and_lazy_endpoints() -> None:
    pot = _make_double_well()
    calc = ArrayFFCalculator(pot)
    a0 = Atoms("H", positions=[[-1.0, 0.0, 0.0]])
    a1 = Atoms("H", positions=[[1.0, 0.0, 0.0]])

    # Direct BatchedNEB.get_forces() initializes endpoints lazily.
    imgs = (
        [a0.copy()]
        + [Atoms("H", positions=[[x, 0.0, 0.0]]) for x in (-0.5, 0.0, 0.5)]
        + [a1.copy()]
    )
    neb = BatchedNEB(imgs, pot, climb=False)
    forces = neb.get_forces()
    assert forces.shape == (3, 3)
    assert np.all(np.isfinite(forces))

    # call_neb_raw(..., allow_shared_calculator=True) preserves true barrier.
    imgs_raw = (
        [a0.copy()]
        + [Atoms("H", positions=[[x, 0.0, 0.0]]) for x in (-0.5, 0.0, 0.5)]
        + [a1.copy()]
    )
    res = call_neb_raw(
        imgs_raw,
        calc,
        climb=True,
        max_steps=50,
        fmax=0.05,
        logfile=None,
        allow_shared_calculator=True,
    )
    assert res.nsteps >= 0
    final_band = res.lst[-res.nimages :]
    traj_e = [float(img.get_potential_energy()) for img in final_band]
    assert max(traj_e) - traj_e[0] == pytest.approx(1.0, abs=0.05)


def test_exact_second_derivative_guard_and_low_temp_tst() -> None:
    from arrayff.core.exceptions import ScopeError
    from arrayff.models import ReaxFF
    from arrayff.models.electrostatics import PQEq, QEq

    qeq_frozen = QEq(chi={1: 4.5}, J={1: 12.0}, charge_response="frozen")
    qeq_relaxed = QEq(chi={1: 4.5}, J={1: 12.0}, charge_response="relaxed")
    pqeq = PQEq(preset="universal")
    reax_frozen = ReaxFF("ffield.reax.cho", charge_response="frozen")
    reax_relaxed = ReaxFF("ffield.reax.cho", charge_response="relaxed")

    assert qeq_frozen.capabilities.exact_second_derivatives is False
    assert qeq_relaxed.capabilities.exact_second_derivatives is True
    assert pqeq.capabilities.exact_second_derivatives is False
    assert reax_frozen.capabilities.exact_second_derivatives is False
    assert reax_relaxed.capabilities.exact_second_derivatives is True

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    calc_frozen = ArrayFFCalculator(qeq_frozen)
    with pytest.raises(ScopeError):
        compute_vibrations(h2, calc_frozen, method="autodiff")

    lanczos_auto = LanczosSaddleSearch(calc_frozen, hvp_method="auto")
    assert lanczos_auto._can_autodiff_hvp() is False
    lanczos_ad = LanczosSaddleSearch(calc_frozen, hvp_method="autodiff")
    with pytest.raises(ScopeError):
        lanczos_ad._make_autodiff_hvp(h2, np.ones(len(h2), dtype=bool))

    # Low temperature TST must not overflow expm1 or exp.
    r_high_barrier, _, df_hi = harmonic_tst_rate(
        [3000.0, 1500.0], [2000.0], 50.0, temperature=1.0
    )
    assert r_high_barrier == 0.0
    assert np.isfinite(df_hi)
    r_neg_barrier, _, df_lo = harmonic_tst_rate(
        [3000.0, 1500.0], [2000.0], -50.0, temperature=1.0
    )
    assert np.isinf(r_neg_barrier)
    assert np.isfinite(df_lo)


def test_lanczos_reused_autodiff_hvp_matches_fd() -> None:
    pytest.importorskip("torch")
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    cu.rattle(0.06, seed=5)
    lj_t = LennardJones(sigma=2.5, epsilon=0.1, cutoff=6.0, backend="torch")
    calc = ArrayFFCalculator(lj_t)
    v0 = np.random.default_rng(11).standard_normal(cu.positions.shape)
    mask = np.ones(len(cu), dtype=bool)
    lam_ad, vec_ad = LanczosSaddleSearch(
        calc, hvp_method="autodiff", lanczos_steps=10, lanczos_tol=1e-12
    ).min_eigenmode(cu, v0, mask)
    lam_fd, vec_fd = LanczosSaddleSearch(
        calc, hvp_method="fd", lanczos_steps=10, lanczos_tol=1e-12
    ).min_eigenmode(cu, v0, mask)
    assert lam_ad == pytest.approx(lam_fd, rel=1e-5, abs=1e-5)
    assert abs(float(np.sum(vec_ad * vec_fd))) > 0.999
