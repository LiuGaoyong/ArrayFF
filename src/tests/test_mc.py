"""Tests for the Monte Carlo samplers (NumPy only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.units import kB

from arrayff.mc import (
    GrandCanonical,
    NPT,
    NVE,
    NVT,
    SwapMove,
)
from arrayff.models.base import PotentialBase


class Harmonic(PotentialBase):
    """Single-particle harmonic trap ``E = 0.5 k Σ |r - c|²``."""

    def __init__(self, k: float = 1.0, centers=None) -> None:
        super().__init__(backend="numpy")
        self.k = float(k)
        self.centers = None if centers is None else np.asarray(centers, float)

    def evaluate(self, atoms, *, properties=("energy",), method=None):
        centers = 0.0 if self.centers is None else self.centers
        r = atoms.positions - centers
        out = {"energy": float(0.5 * self.k * (r**2).sum())}
        if "forces" in properties:
            out["forces"] = -self.k * r # type: ignore
        return out


class Zero(PotentialBase):
    """Ideal gas: the energy is always zero."""

    def evaluate(self, atoms, *, properties=("energy",), method=None):
        return {"energy": 0.0}


def _trap_atoms(n: int = 1, cell=None) -> Atoms:
    atoms = Atoms("Ar" * n, positions=np.zeros((n, 3)))
    if cell is not None:
        atoms.set_cell(cell)
        atoms.set_pbc(True)
    return atoms


def test_nvt_harmonic_equipartition():
    atoms = _trap_atoms(1)
    temperature = 300.0
    mc = NVT(atoms, Harmonic(k=1.0), temperature, max_step=0.3, rng=42)
    result = mc.run(4000, n_equil=1000)
    expected = 1.5 * kB * temperature  # three quadratic degrees of freedom
    assert np.isclose(result.mean_energy, expected, rtol=0.15)


def test_nvt_reproducible():
    atoms = _trap_atoms(1)
    a = NVT(atoms, Harmonic(k=1.0), 300.0, max_step=0.3, rng=7).run(200)
    b = NVT(atoms, Harmonic(k=1.0), 300.0, max_step=0.3, rng=7).run(200)
    np.testing.assert_array_equal(a.energies, b.energies)


def test_npt_ideal_gas_volume():
    # Ideal gas (zero energy): <V> = (N + 1) k_B T / P.
    n = 4
    atoms = _trap_atoms(n, cell=np.eye(3) * 3.0)
    temperature = 300.0
    pressure = kB * temperature  # so <V> = N + 1 = 5
    mc = NPT(
        atoms, Zero(), temperature, pressure, max_step=0.2, max_dv=1.0, rng=0
    )
    result = mc.run(4000, n_equil=1000)
    assert np.isclose(result.mean_volume, n + 1, rtol=0.15)


def test_grand_canonical_ideal_gas():
    # Ideal gas: <N> = (V / Lambda^3) exp(beta mu), with Poisson fluctuations.
    volume = 100.0
    atoms = _trap_atoms(2, cell=np.eye(3) * volume ** (1.0 / 3.0))
    temperature = 1.0 / kB  # beta = 1
    target = 4.0
    mu = np.log(target / volume)  # exp(mu) = target / V, Lambda = 1
    mc = GrandCanonical(
        atoms,
        Zero(),
        temperature,
        mu,
        elements=[18],
        de_broglie=1.0,
        max_step=0.5,
        rng=1,
    )
    result = mc.run(6000, n_equil=2000)
    assert np.isclose(result.mean_n_atoms, target, rtol=0.2)
    assert np.isclose(result.n_atoms.var(), target, rtol=0.5)


def test_thermal_de_broglie():
    """Thermal de Broglie wavelength matches h / sqrt(2 pi m k_B T) in A."""
    from arrayff.mc import thermal_de_broglie

    # H (1.00794 u) at 300 K -> ~1.006 A; scales as 1/sqrt(m * T).
    lam_h_300 = thermal_de_broglie(1.00794, 300.0)
    assert lam_h_300 == pytest.approx(1.006, rel=1e-2)
    lam_h_1200 = thermal_de_broglie(1.00794, 1200.0)
    assert lam_h_1200 == pytest.approx(0.5 * lam_h_300, rel=1e-12)


def test_grand_canonical_slab_species_and_z_bounds():
    """GCMC protects FixAtoms substrate and matches ideal gas in z_bounds."""
    from ase.constraints import FixAtoms

    from arrayff.mc import InsertDeleteMove, thermal_de_broglie

    # 4 fixed Ni substrate atoms at z=2.0 inside a 10x10x20 cell.
    substrate = Atoms(
        "Ni4",
        positions=[
            [1.0, 1.0, 2.0],
            [6.0, 1.0, 2.0],
            [1.0, 6.0, 2.0],
            [6.0, 6.0, 2.0],
        ],
        cell=[10.0, 10.0, 20.0],
        pbc=[True, True, True],
    )
    substrate.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    pinned_pos = substrate.positions.copy()

    # Exchange region z in [5, 10] -> V_ex = 10 * 10 * 5 = 500 A^3.
    z_bounds = (5.0, 10.0)
    v_ex = 10.0 * 10.0 * 5.0
    temp = 373.0
    beta = 1.0 / (kB * temp)

    # Multi-species ideal gas: H (Z=1) targeting <N_H>=3, C (Z=6) <N_C>=2.
    lam_h = thermal_de_broglie(1.008, temp)
    lam_c = thermal_de_broglie(12.011, temp)
    target_h, target_c = 3.0, 2.0
    mu_h = float(np.log(target_h * lam_h**3 / v_ex) / beta)
    mu_c = float(np.log(target_c * lam_c**3 / v_ex) / beta)

    moves = [
        InsertDeleteMove(
            [1],
            z_bounds=z_bounds,
            chemical_potential=mu_h,
            de_broglie=lam_h,
        ),
        InsertDeleteMove(
            [6],
            z_bounds=z_bounds,
            chemical_potential=mu_c,
            de_broglie=lam_c,
        ),
    ]
    mc = GrandCanonical(
        substrate,
        Zero(),
        temp,
        mu_h,
        elements=[1],
        de_broglie=lam_h,
        moves=moves,
        rng=7,
    )
    res = mc.run(8000, n_equil=2000, record_interval=20, record_atoms=True)

    # Substrate Ni atoms are never deleted or moved.
    final = res.current_atoms
    assert int(np.sum(final.numbers == 28)) == 4
    np.testing.assert_array_equal(final.positions[:4], pinned_pos)

    # Every inserted adsorbate lies strictly within z_bounds.
    for frame in res.atoms_history:
        ads = frame.positions[frame.numbers != 28, 2]
        if len(ads) > 0:
            assert float(ads.min()) >= z_bounds[0]
            assert float(ads.max()) <= z_bounds[1]

    # Mean counts match analytical ideal-gas grand-canonical expectations.
    n_h = np.mean([int(np.sum(f.numbers == 1)) for f in res.atoms_history])
    n_c = np.mean([int(np.sum(f.numbers == 6)) for f in res.atoms_history])
    assert np.isclose(n_h, target_h, rtol=0.15)
    assert np.isclose(n_c, target_c, rtol=0.15)


def test_nve_demon_conserves_total_energy():
    atoms = _trap_atoms(1)
    mc = NVE(atoms, Harmonic(k=1.0), demon_energy=0.5, max_step=0.3, rng=3)
    result = mc.run(500)
    total = result.energies + result.extra["demon_energy"]
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    acceptance = result.acceptance["DisplacementMove"]
    assert 0.0 < acceptance < 1.0


def test_swap_move_mechanics():
    atoms = Atoms("HeNe", positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    move = SwapMove()
    rng = np.random.default_rng(0)
    before = atoms.numbers.copy()
    trial = move.propose(atoms, rng)
    assert sorted(atoms.numbers) == sorted(before)
    move.revert(atoms, trial)
    np.testing.assert_array_equal(atoms.numbers, before)


def test_force_bias_component_mean():
    """⟨xi⟩ = coth(gamma) - 1/gamma for the eq. 12 proposal."""
    from arrayff.mc.force_bias import sample_xi

    gamma = 1.7
    xi = sample_xi(np.full(200_000, gamma), np.random.default_rng(0))
    expected = 1.0 / np.tanh(gamma) - 1.0 / gamma
    assert np.isclose(xi.mean(), expected, atol=0.01)
    assert xi.min() >= -1.0 and xi.max() <= 1.0


def test_mees_eq11_moments_and_detailed_balance():
    """Mees (2012) eq. 11 matches eq. 20 <|xi|>, eq. 16 ratio and eq. 23."""
    from arrayff.mc import TimeStampedMove
    from arrayff.mc.force_bias import log_mees_proposal, sample_mees_xi

    rng = np.random.default_rng(7)
    for gval in (0.0, 0.8, 1.8):
        xi = sample_mees_xi(np.full(150_000, gval), rng)
        assert xi.min() >= -1.0 and xi.max() <= 1.0
        if gval == 0.0:
            expected = 1.0 / 3.0
        else:
            expected = 0.5 * (
                1.0
                - (gval * np.cosh(gval) - np.sinh(gval))
                / (gval * gval * np.sinh(gval))
            )
        assert np.isclose(np.abs(xi).mean(), expected, atol=0.006)
        g_arr = np.full(10, gval)
        x_arr = np.linspace(-0.8, 0.8, 10)
        ratio = log_mees_proposal(x_arr, g_arr) - log_mees_proposal(
            -x_arr, g_arr
        )
        np.testing.assert_allclose(ratio, 2.0 * g_arr * x_arr, atol=1e-12)

    # Eq. 23 mass scaling default (0.5) and optional 0.25.
    atoms = Atoms("HCu", positions=[[0, 0, 0], [1, 0, 0]])
    m = atoms.get_masses()
    d_half = TimeStampedMove(0.1)._deltas(atoms).ravel()
    np.testing.assert_allclose(d_half, 0.1 * (m.min() / m) ** 0.5)
    d_qtr = TimeStampedMove(0.1, mass_exponent=0.25)._deltas(atoms).ravel()
    np.testing.assert_allclose(d_qtr, 0.1 * (m.min() / m) ** 0.25)


def test_tfmc_1d_sinusoidal_tst_rate():
    """1D sinusoidal barrier crossing rate matches TST (Mees 2012, Fig. 3)."""
    from ase import units

    from arrayff.mc import TimeStampedMove
    from arrayff.mc.force_bias import _mean_timestep

    # Table I spot check: Delta = 0.12 A, m = 50 u, T = 300 K -> 22.4 fs.
    dt_table1 = _mean_timestep(0.12, 50.0, 1.0 / (kB * 300.0)) / units.fs
    assert dt_table1 == pytest.approx(22.44, abs=0.05)

    # Eq. 27-28: U(x) = Q/2 (1 - cos(2 pi x / R)), R=1 A, Q=0.25 eV, m=60 u.
    period, barrier, mass, delta, temp = 1.0, 0.25, 60.0, 0.10, 700.0
    beta = 1.0 / (kB * temp)

    class Sinusoid1D(PotentialBase):
        def __init__(self) -> None:
            super().__init__(backend="numpy")

        def evaluate(self, atoms, *, properties=("energy",), method=None):
            x = float(atoms.positions[0, 0])
            e = 0.5 * barrier * (1.0 - np.cos(2.0 * np.pi * x / period))
            out: dict = {"energy": float(e)}
            if "forces" in properties:
                fx = -barrier * (np.pi / period) * np.sin(
                    2.0 * np.pi * x / period
                )
                out["forces"] = np.array([[fx, 0.0, 0.0]])
            return out

    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    atoms.set_masses([mass])
    mc = NVT(
        atoms,
        Sinusoid1D(),
        temp,
        moves=[TimeStampedMove(delta)],
        rng=21,
    )
    steps = 40_000
    crossings = 0
    prev_well = 0
    for _ in mc.irun(steps):
        well = int(np.floor((mc.atoms.positions[0, 0] + 0.5 * period) / period))
        if well != prev_well:
            crossings += abs(well - prev_well)
            prev_well = well
    total_s = mc.time / (1e15 * units.fs)
    k_sim = crossings / total_s

    grid = np.linspace(-0.5 * period, 0.5 * period, 4001)
    u_grid = 0.5 * barrier * (1.0 - np.cos(2.0 * np.pi * grid / period))
    z_part = float(np.trapezoid(np.exp(-beta * u_grid), grid))
    k_tst = (
        np.sqrt(2.0 * kB * temp / (np.pi * mass))
        * np.exp(-beta * barrier)
        / z_part
        * (1e15 * units.fs)
    )
    assert k_sim == pytest.approx(k_tst, rel=0.10)


def test_force_bias_and_tfmc_equipartition():
    from arrayff.mc import ForceBiasMove, TimeStampedMove

    temperature = 300.0
    atoms = _trap_atoms(1)
    expected = 1.5 * len(atoms) * kB * temperature
    fb = NVT(
        atoms,
        Harmonic(k=1.0),
        temperature,
        moves=[ForceBiasMove(0.05)],
        rng=4,
    )
    fb_energy = fb.run(3000, n_equil=500).mean_energy
    assert np.isclose(fb_energy, expected, rtol=0.15)
    tf = NVT(
        atoms,
        Harmonic(k=1.0),
        temperature,
        moves=[TimeStampedMove(0.05)],
        rng=5,
    )
    result = tf.run(6000, n_equil=500)
    assert np.isclose(result.mean_energy, expected, rtol=0.15)
    masses = atoms.get_masses()
    step = 0.05 / 3.0 * np.sqrt(np.pi * masses.min() / (2.0 * kB * temperature))
    assert result.time[-1] == pytest.approx(step * (6000 + 500))


def test_force_bias_metropolis_large_step():
    """A long step still equilibrates once the proposal ratio is included."""
    from arrayff.mc import ForceBiasMove

    temperature = 300.0
    mc = NVT(
        _trap_atoms(1),
        Harmonic(k=1.0),
        temperature,
        moves=[ForceBiasMove(1.0, acceptance="metropolis")],
        rng=9,
    )
    expected = 1.5 * kB * temperature
    mean = mc.run(4000, n_equil=1000).mean_energy
    assert np.isclose(mean, expected, rtol=0.15)


def test_force_bias_respects_fix_atoms():
    """FixAtoms pins coordinates, keeps detailed balance and excludes m_min."""
    from ase.constraints import FixAtoms

    from arrayff.mc import ForceBiasMove, TimeStampedMove

    temperature = 300.0
    center = np.array([5.0, 5.0, 5.0])
    # Light atom (H) pinned at center, heavier atom (Cu) free in a trap.
    atoms = Atoms(
        "HCu",
        positions=[center, center + np.array([0.05, 0.0, 0.0])],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    atoms.set_constraint(FixAtoms(indices=[0]))
    pinned = atoms.positions[0].copy()
    trap = Harmonic(k=1.0, centers=center)

    # 1. Uniform tfMC keeps pinned atom fixed and uses free atom's mass.
    tf = NVT(
        atoms,
        trap,
        temperature,
        moves=[TimeStampedMove(0.05)],
        rng=11,
    )
    res_tf = tf.run(3000, n_equil=500)
    np.testing.assert_array_equal(res_tf.current_atoms.positions[0], pinned)
    assert not np.allclose(
        res_tf.current_atoms.positions[1], center + np.array([0.05, 0.0, 0.0])
    )
    cu_mass = float(atoms.get_masses()[1])
    expected_dt = (
        0.05 / 3.0 * np.sqrt(np.pi * cu_mass / (2.0 * kB * temperature))
    )
    assert res_tf.time[-1] == pytest.approx(expected_dt * (3000 + 500))
    assert np.isclose(res_tf.mean_energy, 1.5 * kB * temperature, rtol=0.15)

    # 2. Metropolis fbMC with a large step also satisfies equipartition.
    fb = NVT(
        atoms,
        trap,
        temperature,
        moves=[ForceBiasMove(0.4, acceptance="metropolis")],
        rng=12,
    )
    res_fb = fb.run(4000, n_equil=1000)
    np.testing.assert_array_equal(res_fb.current_atoms.positions[0], pinned)
    assert np.isclose(res_fb.mean_energy, 1.5 * kB * temperature, rtol=0.15)


def test_observer_and_trajectory(tmp_path):
    from ase.io import read

    seen: list[float] = []
    atoms = _trap_atoms(1)
    mc = NVT(
        atoms,
        Harmonic(k=1.0),
        300.0,
        max_step=0.2,
        rng=2,
        trajectory=tmp_path / "mc.traj",
    )
    mc.attach(lambda: seen.append(mc.atoms.get_potential_energy()), interval=10)
    result = mc.run(30)
    assert len(seen) >= 2
    frames: list[Atoms] = read(tmp_path / "mc.traj", index=":") # type: ignore
    assert len(frames) == 31  # initial configuration plus one frame per move
    last: float = frames[-1].get_potential_energy() # type: ignore
    assert last == pytest.approx(result.current_energy)


class _Counting(Harmonic):
    """Harmonic trap that counts potential evaluations."""

    def __init__(self) -> None:
        super().__init__(k=1.0)
        self.calls = 0

    def evaluate(self, atoms, *, properties=("energy",), method=None):
        self.calls += 1
        return super().evaluate(atoms, properties=properties, method=method)


@pytest.mark.parametrize("acceptance", ["uniform", "metropolis"])
def test_force_bias_evaluates_once_per_step(acceptance):
    from arrayff.mc import ForceBiasMove

    potential = _Counting()
    mc = NVT(
        _trap_atoms(1),
        potential,
        300.0,
        moves=[ForceBiasMove(0.05, acceptance=acceptance)],
        rng=3,
    )
    mc.run(1)  # first step also computes the initial forces
    start = potential.calls
    steps = 50
    mc.run(steps)
    # One energy+forces call per step: accepted trials hand their forces to
    # the next proposal, rejected ones leave the cached forces valid.
    assert potential.calls - start == steps


def test_observer_forces_are_real_or_absent():
    from ase.calculators.calculator import PropertyNotImplementedError

    from arrayff.mc import ForceBiasMove

    atoms = _trap_atoms(1)
    atoms.positions[0] = [0.3, 0.0, 0.0]
    plain = NVT(atoms, Harmonic(k=1.0), 300.0, max_step=0.1, rng=1)
    plain.run(3)
    with pytest.raises(PropertyNotImplementedError):
        plain.atoms.get_forces()
    biased = NVT(
        atoms, Harmonic(k=1.0), 300.0, moves=[ForceBiasMove(0.05)], rng=1
    )
    biased.run(3)
    expected = -1.0 * biased.atoms.positions
    np.testing.assert_allclose(biased.atoms.get_forces(), expected)


def test_tfmc_matches_lammps_eam(tmp_path):
    """Equilibrium energy of Cu under tfMC agrees with LAMMPS fix tfmc."""
    import subprocess

    from _lammps_snapshot import require_lammps
    from ase.build import bulk

    from arrayff.data import resolve_potential
    from arrayff.mc import TimeStampedMove
    from arrayff.models.eam.eam import EAM

    lammps = require_lammps(pair_styles=("eam/alloy",), fix_styles=("tfmc",))
    potential = resolve_potential("Cu_zhou.eam.alloy", "eam").as_posix()
    crystal = bulk("Cu", "fcc", a=3.615, cubic=True)
    temperature = 600.0
    delta = 0.04
    steps = 400
    ours = NVT(
        crystal,
        EAM(potential),
        temperature,
        moves=[TimeStampedMove(delta)],
        rng=1,
    ).run(steps, n_equil=100)
    from ase.io import write

    write(
        tmp_path / "cu.data",
        bulk("Cu", "fcc", a=3.615, cubic=True),
        format="lammps-data",
        masses=True,
    )
    script = tmp_path / "in.tfmc"
    script.write_text(
        "\n".join(
            [
                "units metal",
                "atom_style atomic",
                "boundary p p p",
                f"read_data {tmp_path / 'cu.data'}",
                "pair_style eam/alloy",
                f"pair_coeff * * {potential} Cu",
                f"fix 1 all tfmc {delta} {temperature} 159345",
                "thermo 1",
                "thermo_style custom step pe",
                f"run {steps + 100}",
            ]
        )
        + "\n"
    )
    completed = subprocess.run(
        [lammps, "-in", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        if "Unknown fix style" in completed.stderr + completed.stdout:
            pytest.skip("LAMMPS was built without fix tfmc")
        raise AssertionError(completed.stderr[-500:])
    energies = []
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        try:
            energies.append(float(parts[1]))
        except ValueError:
            continue
    assert len(energies) > steps
    reference = float(np.mean(energies[100:]))
    assert ours.mean_energy == pytest.approx(reference, rel=0.02, abs=0.05)


def test_local_energy_matches_full_delta():
    """One-atom moves: incremental dE matches a full evaluation."""
    from ase.build import bulk

    from arrayff.mc import DisplacementMove, SwapMove
    from arrayff.models import EMT
    from arrayff.data import resolve_potential
    from arrayff.models.eam.eam import EAM
    from arrayff.models.pairwise.lj import LennardJones
    from arrayff.models.uf.uf3 import UF3

    uf3 = resolve_potential("Nb.uf3", "uf3")
    eam = resolve_potential("CuNi.eam.alloy", "eam").as_posix()
    copper = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    copper.rattle(0.05, seed=1)
    niobium = bulk("Nb", "bcc", a=3.3, cubic=True).repeat((2, 2, 2))
    niobium.rattle(0.05, seed=2)
    alloy = copper.copy()
    alloy.numbers[:4] = 28
    cases = [
        (
            LennardJones(sigma=2.5, epsilon=0.1, cutoff=6.0, backend="numpy"),
            copper,
        ),
        (EMT(backend="numpy"), copper),
        (EAM(eam, backend="numpy"), alloy),
        (UF3(uf3, backend="numpy"), niobium),
    ]
    library = resolve_potential("library.meam", "meam").as_posix()
    if Path(library).exists():
        from arrayff.models.meam import MEAM
        meam = resolve_potential("Cu.meam", "meam").as_posix()
        large = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((3, 3, 3))
        large.rattle(0.05, seed=4)
        cases.append((MEAM(library, meam, ("Cu",), backend="numpy"), large))
    for potential, atoms in cases:
        _assert_local_matches(potential, atoms, DisplacementMove(0.15))
        if len(set(atoms.numbers)) > 1:
            _assert_local_matches(potential, atoms, SwapMove())


def _assert_local_matches(potential, atoms, move) -> None:
    from arrayff.mc import LocalEnergy

    rng = np.random.default_rng(0)
    local = LocalEnergy(potential)
    for _ in range(5):
        trial_atoms = atoms.copy()
        local.ensure(trial_atoms)
        before = float(potential.energy(trial_atoms))
        trial = move.propose(trial_atoms, rng)
        assert trial is not None
        delta = local.try_delta(trial_atoms, move, trial)
        assert delta is not None
        after = float(potential.energy(trial_atoms))
        assert delta == pytest.approx(after - before, abs=1e-10)
        local.commit()
        atoms = trial_atoms


def test_local_cluster_paths_match_full_delta():
    """Cluster updates on a large cell (padded rows, MEAM margin-free)."""
    from ase.build import bulk

    from arrayff.data import resolve_potential
    from arrayff.mc import DisplacementMove, LocalEnergy
    from arrayff.models import EMT
    from arrayff.models.eam.eam import EAM

    eam = resolve_potential("CuNi.eam.alloy", "eam").as_posix()
    # Large enough that the cluster stays below ``max_fraction``.
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((8, 8, 8))
    atoms.rattle(0.05, seed=3)
    cases = [EMT(backend="numpy"), EAM(eam, backend="numpy")]
    library = resolve_potential("library.meam", "meam").as_posix()
    if Path(library).exists():
        from arrayff.models.meam import MEAM

        meam = resolve_potential("Cu.meam", "meam").as_posix()
        cases.append(MEAM(library, meam, ("Cu",), backend="numpy"))
    for potential in cases:
        used = []
        cluster = LocalEnergy._cluster_energies

        def spy(self, *args, _cluster=cluster, _used=used):
            _used.append(len(args[0]))
            return _cluster(self, *args)

        LocalEnergy._cluster_energies = spy  # type: ignore[method-assign]
        try:
            _assert_local_matches(potential, atoms, DisplacementMove(0.15))
        finally:
            LocalEnergy._cluster_energies = cluster  # type: ignore
        assert used and max(used) < len(atoms)


def test_padded_rows_match_to_padded():
    """The direct padded cluster table equals ``to_padded`` of its edges."""
    from ase.build import bulk

    from arrayff.mc import LocalEnergy
    from arrayff.models import EMT
    from arrayff.neighbors._table import NeighborEdgeList

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))
    atoms.rattle(0.05, seed=2)
    potential = EMT(layout="padded")
    local = LocalEnergy(potential)
    table = potential._table(atoms)
    source, target, order, start, pairs = local._flat_edges(
        table, len(atoms)
    )
    affected = np.unique(np.append(target[start[5] : start[6]], 5))
    rows = np.concatenate(
        [np.arange(start[a], start[a + 1]) for a in affected]
    )
    nodes = np.union1d(affected, target[rows])
    remap = np.full(len(atoms), -1, dtype=np.int64)
    remap[nodes] = np.arange(len(nodes))
    flat = np.flatnonzero(np.asarray(pairs.mask, dtype=bool))
    shift = np.asarray(pairs.shift).reshape(-1, 3)[flat[order[rows]]]
    expected = NeighborEdgeList(
        source=remap[source[rows]],
        target=remap[target[rows]],
        shift_x=shift[:, 0].copy(),
        shift_y=shift[:, 1].copy(),
        shift_z=shift[:, 2].copy(),
    ).to_padded(len(nodes))
    got = LocalEnergy._padded_rows(pairs, affected, nodes, remap, start)
    np.testing.assert_array_equal(got.index, expected.index)
    np.testing.assert_array_equal(got.shift, expected.shift)
    np.testing.assert_array_equal(got.mask, expected.mask)


# -- ported MetropolisMC coverage (SwapMove, sphere, ASE calc, CLI) -----------
def _cu_ag_janus_cluster() -> Atoms:
    """Ported from MetropolisMC/runner/test_mmc.py: Cu/Ag Janus octahedron."""
    from ase.cluster import Octahedron

    atoms = Octahedron("Cu", 5)
    atoms.positions -= atoms.get_center_of_mass()
    atoms.numbers[atoms.positions[:, 2] > 0.0] = 47
    return atoms


def test_displacement_move_sphere_equipartition():
    from arrayff.mc import DisplacementMove

    atoms = _trap_atoms(1)
    temperature = 300.0
    mc = NVT(
        atoms,
        Harmonic(k=1.0),
        temperature,
        moves=[DisplacementMove(0.4, shape="sphere")],
        rng=12,
    )
    result = mc.run(4000, n_equil=1000)
    expected = 1.5 * kB * temperature
    assert np.isclose(result.mean_energy, expected, rtol=0.15)


def test_swap_move_distinct_bonded_and_fixatoms():
    from ase.constraints import FixAtoms

    atoms = _cu_ag_janus_cluster()
    n_cu = int(np.sum(atoms.numbers == 29))
    n_ag = int(np.sum(atoms.numbers == 47))
    pinned = [0, 1]
    pinned_numbers = atoms.numbers[pinned].copy()
    atoms.set_constraint(FixAtoms(indices=pinned))

    for move in (
        SwapMove(distinct_species=True),
        SwapMove(distinct_species=True, bonded_only=True, bond_skin=0.3),
        SwapMove(distinct_species=True, cutoff=3.2),
    ):
        mc = NVT(atoms, "emt", 600.0, moves=[move], rng=5)
        res = mc.run(50)
        assert np.all(np.isfinite(res.energies))
        assert int(np.sum(res.current_atoms.numbers == 29)) == n_cu
        assert int(np.sum(res.current_atoms.numbers == 47)) == n_ag
        np.testing.assert_array_equal(
            res.current_atoms.numbers[pinned], pinned_numbers
        )
        assert res.attempted["SwapMove"] == 50


def test_swap_move_bonded_detailed_balance_hastings_bias():
    """Heteronuclear local swap keeps uniform flat-PES distribution."""
    # Asymmetric 3-atom chain (Cu-Ag-Cu, only 0-1 and 1-2 within cutoff):
    # State A: [Cu, Ag, Cu] has 2 heteronuclear bonded pairs (0-1, 1-2).
    # State B: [Ag, Cu, Cu] or [Cu, Cu, Ag] has 1 heteronuclear bonded pair.
    # On a zero-energy PES, all 3 labelings have equal Boltzmann weight, so
    # without the log(n_old / n_new) Hastings correction state A would be
    # under-sampled (1/4 instead of 1/3).
    atoms = Atoms(
        "CuAgCu", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]]
    )
    move = SwapMove(distinct_species=True, cutoff=3.0)
    mc = NVT(atoms, Zero(), 300.0, moves=[move], rng=99)
    n_center_ag = 0
    steps = 3000
    for _ in range(steps):
        mc.step()
        if int(mc.atoms.numbers[1]) == 47:
            n_center_ag += 1
    assert n_center_ag / steps == pytest.approx(1.0 / 3.0, abs=0.05)


def test_nvt_accepts_plain_ase_calculator():
    """Ported from MetropolisMC: NVT wraps arbitrary ASE calculators."""
    from ase.calculators.emt import EMT as ASEEMT

    atoms = _cu_ag_janus_cluster()
    mc = NVT(
        atoms,
        ASEEMT(),
        600.0,
        moves=[
            SwapMove(distinct_species=True, bonded_only=True, weight=1.0),
        ],
        rng=3,
    )
    res = mc.run(20)
    assert res.energies.shape == (20,)
    assert np.all(np.isfinite(res.energies))


@pytest.mark.parametrize(
    "extra_args",
    [
        [],
        ["--swap-interval", "2", "--swap-bonded"],
    ],
)
def test_cli_mc_cu_ag_nvt(tmp_path, capsys, extra_args):
    """Ported from MetropolisMC/runner/test_mmc.py:test_cli_mmc."""
    import json

    from ase.io import read, write

    from arrayff.cli import main

    atoms = _cu_ag_janus_cluster()
    n_cu = int(np.sum(atoms.numbers == 29))
    n_ag = int(np.sum(atoms.numbers == 47))
    write(tmp_path / "structure.xyz", atoms)

    argv = [
        "mc",
        "--workdir",
        str(tmp_path),
        "--potential",
        "emt",
        "--backend",
        "numpy",
        "--steps",
        "30",
        "--max-step",
        "0.1",
        "--temperature",
        "600",
        "--trajectory",
        "mc.traj",
        "--logfile",
        "mc.log",
        "--seed",
        "42",
        *extra_args,
    ]
    status = main(argv)
    out, err = capsys.readouterr()
    assert status == 0, err
    summary = json.loads(out)
    assert summary["steps"] == 30
    assert np.isfinite(summary["current_energy"])
    assert (tmp_path / "mc.log").is_file()
    traj = read(str(tmp_path / "mc.traj"), index=":")
    assert isinstance(traj, list) and len(traj) >= 2
    assert int(np.sum(traj[-1].numbers == 29)) == n_cu
    assert int(np.sum(traj[-1].numbers == 47)) == n_ag


def test_swap_move_dedup_no_self_swaps_and_nve_guard():
    from ase.build import bulk

    from arrayff.mc import NVE

    # Small cubic cell (L=3.615 < 2*cutoff=8.0): 4 atoms -> 6 unique pairs.
    cu3ag = bulk("Cu", "fcc", a=3.615, cubic=True)
    cu3ag.numbers[0] = 47
    move = SwapMove(distinct_species=False, cutoff=4.0)
    ii, jj = move._local_pairs(cu3ag, np.arange(len(cu3ag), dtype=int))
    assert len(ii) == 6
    assert np.all(ii < jj)

    # Biased swap must be rejected in NVE to preserve detailed balance.
    chain = Atoms(
        "CuAgCu", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]]
    )
    biased = SwapMove(distinct_species=True, cutoff=3.0)
    nve = NVE(chain, Zero(), demon_energy=1.0, moves=[biased], rng=1)
    with pytest.raises(ValueError, match="biased move"):
        nve.run(20)


def test_external_ase_potential_cache_compose_and_scope():
    from ase.calculators.emt import EMT as ASEEMT

    from arrayff.core.exceptions import ScopeError
    from arrayff.models import DFTD3
    from arrayff.models.external import ExternalASEPotential

    atoms = _cu_ag_janus_cluster()
    ext = ExternalASEPotential(ASEEMT())
    assert ext.backend == "numpy"
    # Composing with NumPy DFTD3 must work out of the box.
    comp = ext + DFTD3(backend="numpy")
    e_c = comp.energy(atoms)
    assert np.isfinite(e_c)
    with pytest.raises(ScopeError):
        ext.evaluate(atoms, properties=("charges",))


def test_cli_mc_validation_and_zero_steps(tmp_path, capsys):
    import json

    from ase.io import write

    from arrayff.cli import main

    write(tmp_path / "structure.xyz", _cu_ag_janus_cluster())
    # Swap modifier without weight/interval must fail cleanly (non-zero status).
    status = main(
        [
            "mc",
            "--workdir",
            str(tmp_path),
            "--potential",
            "emt",
            "--backend",
            "numpy",
            "--steps",
            "5",
            "--swap-bonded",
        ]
    )
    assert status != 0
    capsys.readouterr()

    # --steps 0 and --logfile - must emit valid JSON on stdout.
    status0 = main(
        [
            "mc",
            "--workdir",
            str(tmp_path),
            "--potential",
            "emt",
            "--backend",
            "numpy",
            "--steps",
            "0",
            "--logfile",
            "-",
        ]
    )
    out0, _ = capsys.readouterr()
    assert status0 == 0
    payload = json.loads(out0)
    assert payload["mean_energy"] is None

    # Invalid element in GCMC CLI must fail with exit code 2 (not traceback).
    status_bad = main(
        [
            "mc",
            "--workdir",
            str(tmp_path),
            "--potential",
            "emt",
            "--ensemble",
            "gcmc",
            "--chemical-potential",
            "-3.0",
            "--elements",
            "999",
            "--steps",
            "1",
        ]
    )
    assert status_bad == 2
    capsys.readouterr()


def test_local_energy_primitive_cell_and_emt_asap_and_rejected_rebuild():
    """LocalEnergy matches full energy on primitive cells, rejects EMT with
    asap_cutoff, and survives a rejected move that triggers a Verlet rebuild.
    """
    from ase.build import bulk

    from arrayff.mc import DisplacementMove
    from arrayff.mc.local import LocalEnergy
    from arrayff.models.emt import EMT
    from arrayff.models.pairwise import LennardJones as LJ

    # 1. Primitive 1-atom FCC cell (self-images) -> LocalEnergy must match.
    prim = bulk("Cu", "fcc", a=3.6, cubic=False).repeat((3, 3, 3))
    prim.rattle(0.05, seed=11)
    lj = LJ(epsilon=0.4, sigma=2.3, cutoff=4.5, skin=0.5, backend="numpy")
    move = DisplacementMove(max_step=0.1)
    le = LocalEnergy(lj)
    assert le.applies(move)
    le.ensure(prim)
    e0 = float(le._cache.sum())
    assert e0 == pytest.approx(lj.energy(prim), abs=1e-10)
    old_pos = prim.positions[0].copy()
    prim.positions[0] += np.array([0.08, -0.05, 0.03])
    de1 = le.try_delta(prim, move, (0, old_pos))
    assert de1 is not None
    assert e0 + de1 == pytest.approx(lj.energy(prim), abs=1e-10)
    le.commit()
    e1 = float(le._cache.sum())
    assert e1 == pytest.approx(lj.energy(prim), abs=1e-10)

    # 2. Rejected move large enough to trigger Verlet rebuild must not corrupt
    #    neighbor topology for subsequent moves.
    pos1 = prim.positions[0].copy()
    prim.positions[0] = pos1 + np.array([1.2, 0.0, 0.0])
    de_big = le.try_delta(prim, move, (0, pos1))
    assert de_big is not None
    assert e1 + de_big == pytest.approx(lj.energy(prim), abs=1e-10)
    prim.positions[0] = pos1
    le.discard()
    pos_b = prim.positions[1].copy()
    prim.positions[1] = pos_b + np.array([0.04, 0.02, -0.03])
    de_next = le.try_delta(prim, move, (1, pos_b))
    assert de_next is not None
    assert e1 + de_next == pytest.approx(lj.energy(prim), abs=1e-10)

    # 3. EMT(asap_cutoff=True) has composition-dependent cutoff -> disabled.
    emt_asap = EMT(asap_cutoff=True, backend="numpy")
    assert not LocalEnergy(emt_asap).applies(move)
    assert not LocalEnergy(emt_asap + lj).applies(move)


def test_mc_moves_revert_constraints_gcmc_and_timestamp():
    """Regression tests for SwapMove, VolumeMove+FixAtoms, NPT PBC,
    InsertDeleteMove exact revert/tilted z_bounds/exchangeable accounting,
    and ForceBiasMove Metropolis time rollback.
    """
    from ase.build import bulk
    from ase.constraints import FixAtoms

    from arrayff.mc import (
        DisplacementMove,
        ForceBiasMove,
        GrandCanonical,
        InsertDeleteMove,
        NPT,
        NVT,
        SwapMove,
        TimeStampedMove,
        VolumeMove,
    )
    from arrayff.models.emt import EMT
    from arrayff.models.pairwise import LennardJones as LJ

    # SwapMove swaps explicit masses & initial_charges.
    lj_pot = LJ(epsilon=0.4, sigma=2.3, cutoff=5.0, backend="numpy")
    pair = Atoms("CuAu", positions=[[0, 0, 0], [2.6, 0, 0]])
    pair.set_masses([63.546, 196.96657])
    pair.set_initial_charges([0.2, -0.2])
    ens_swap = NVT(pair, lj_pot, temperature=300.0)
    sw = SwapMove()
    proposal = sw.propose(pair, np.random.default_rng(0), ens_swap)
    assert proposal is not None
    assert list(pair.numbers) == [79, 29]
    np.testing.assert_allclose(pair.get_masses(), [196.96657, 63.546])
    np.testing.assert_allclose(pair.get_initial_charges(), [-0.2, 0.2])
    sw.revert(pair, proposal)
    assert list(pair.numbers) == [29, 79]
    np.testing.assert_allclose(pair.get_masses(), [63.546, 196.96657])
    np.testing.assert_allclose(pair.get_initial_charges(), [0.2, -0.2])

    # NPT rejects non-3D periodic cells; VolumeMove preserves FixAtoms.
    slab = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    slab.pbc = [True, True, False]
    with pytest.raises(ValueError, match="periodic"):
        NPT(slab, lj_pot, temperature=300.0, pressure=0.0)

    box = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    box.set_constraint(FixAtoms(indices=[0, 1]))
    fixed_pos0 = box.positions[:2].copy()
    free_pos0 = box.positions[2:].copy()
    vm = VolumeMove(0.05)
    npt = NPT(box, lj_pot, temperature=300.0, pressure=0.0)
    vp = vm.propose(box, np.random.default_rng(2), npt)
    assert vp is not None
    np.testing.assert_allclose(box.positions[:2], fixed_pos0)
    assert not np.allclose(box.positions[2:], free_pos0)
    vm.revert(box, vp)
    np.testing.assert_allclose(box.positions[:2], fixed_pos0)
    np.testing.assert_allclose(box.positions[2:], free_pos0)

    # InsertDeleteMove: tilted cell z_bounds volume, exact revert order/arrays,
    # and total-cell exchangeable count with DisplacementMove + max_n.
    tilted = Atoms(
        "Cu2",
        positions=[[0.5, 0.5, 1.0], [1.5, 1.5, 3.0]],
        cell=[[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [2.0, 0.0, 10.0]],
        pbc=True,
    )
    tilted.set_masses([63.5, 64.0])
    tilted.set_array("mol-id", np.array([10, 20], dtype=int))
    gcmc = GrandCanonical(
        tilted,
        lj_pot,
        temperature=300.0,
        chemical_potential={29: -2.0},
        elements=[29],
    )
    id_move = InsertDeleteMove(
        elements=[29], z_bounds=(0.0, 5.0), min_n=1, max_n=2
    )
    assert id_move._exchange_volume(tilted) == pytest.approx(4.0 * 4.0 * 5.0)
    # Force a deletion and verify exact restoration at original index.
    prop_del = id_move._delete(tilted, np.random.default_rng(1))
    assert prop_del is not None
    assert len(tilted) == 1
    id_move.revert(tilted, prop_del)
    assert len(tilted) == 2
    np.testing.assert_allclose(tilted.get_masses(), [63.5, 64.0])
    np.testing.assert_array_equal(tilted.get_array("mol-id"), [10, 20])
    # DisplacementMove outside z_bounds must not let InsertDelete exceed max_n.
    tilted.positions[1, 2] = 8.0
    rng_id = np.random.default_rng(3)
    for _ in range(20):
        t = id_move.propose(tilted, rng_id)
        if t is not None:
            assert t[0] == "delete"
            id_move.revert(tilted, t)
    assert len(tilted) == 2
    assert gcmc.chemical_potential == {29: -2.0}

    # TimeStampedMove(acceptance="metropolis") rolls back time on reject.
    ts = TimeStampedMove(0.5, acceptance="metropolis")
    cluster = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    nvt = NVT(cluster, EMT(backend="numpy"), temperature=300.0)
    prop_ts = ts.propose(cluster, np.random.default_rng(4), nvt)
    assert prop_ts is not None and nvt.time > 0.0
    ts.revert(cluster, prop_ts)
    assert nvt.time == 0.0
    assert isinstance(ForceBiasMove(0.2), ForceBiasMove)
    assert isinstance(DisplacementMove(0.1), DisplacementMove)


def test_gcmc_z_bounds_periodic_wrap_validation_and_record_step():
    """GCMC wraps pbc[2]=True z_bounds windows, rejects tilted lateral cells,
    and records 1-indexed steps so the final sample matches current_energy.
    """
    from arrayff.mc import InsertDeleteMove

    # Cross-boundary z_bounds=(8, 12) in a 10 A periodic z box: dz = 4 A.
    # Ideal gas target <N> = (V / Lambda^3) exp(beta mu) = 10.0.
    atoms = Atoms(cell=[5.0, 5.0, 10.0], pbc=True)
    vol = 5.0 * 5.0 * 4.0
    temp = 1.0 / kB
    target = 10.0
    mu = float(np.log(target / vol))
    gcmc = GrandCanonical(
        atoms,
        Zero(),
        temp,
        mu,
        elements=[18],
        de_broglie=1.0,
        moves=[
            InsertDeleteMove(elements=[18], z_bounds=(8.0, 12.0), weight=1.0)
        ],
        rng=123,
    )
    res = gcmc.run(8000, n_equil=2000, record_interval=5)
    assert len(res.energies) == 8000 // 5
    assert np.isclose(res.mean_n_atoms, target, rtol=0.15)

    # Non-horizontal lateral cell vector must raise ValueError under z_bounds.
    bad = Atoms(
        "Ar",
        positions=[[1.0, 1.0, 2.0]],
        cell=[[5.0, 0.0, 1.0], [0.0, 5.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=True,
    )
    mv = InsertDeleteMove(elements=[18], z_bounds=(0.0, 5.0))
    with pytest.raises(ValueError, match="xy plane"):
        mv._exchange_volume(bad)

    # 1-indexed recording: final recorded energy matches current_energy.
    mc = NVT(_trap_atoms(1), Harmonic(k=1.0), 300.0, max_step=0.4, rng=9)
    r_rec = mc.run(30, n_equil=5, record_interval=3)
    assert len(r_rec.energies) == 10
    assert float(r_rec.energies[-1]) == pytest.approx(r_rec.current_energy)


def test_swap_magmoms_rigid_body_molecule_gcmc_and_sgc():
    from ase.constraints import FixAtoms, FixBondLength, FixCartesian

    from arrayff.mc import (
        ForceBiasMove,
        MoleculeInsertDeleteMove,
        RigidBodyMove,
        SemiGrandCanonical,
        TransmutationMove,
    )
    from arrayff.models import LennardJones

    # 1. SwapMove preserves and swaps initial_magmoms
    a_mag = Atoms("FeCu", positions=[[0, 0, 0], [2.5, 0, 0]])
    a_mag.set_initial_magnetic_moments([2.2, 0.0])
    sw = SwapMove(distinct_species=True)
    rng = np.random.default_rng(0)
    tr = sw.propose(a_mag, rng)
    assert tr is not None
    assert list(a_mag.numbers) == [29, 26]
    np.testing.assert_allclose(a_mag.get_initial_magnetic_moments(), [0.0, 2.2])
    sw.revert(a_mag, tr)
    np.testing.assert_allclose(a_mag.get_initial_magnetic_moments(), [2.2, 0.0])

    # 2. RigidBodyMove preserves bond length & FixAtoms
    slab_co = Atoms(
        "CuCO",
        positions=[[0, 0, 0], [0, 0, 2.0], [0, 0, 3.15]],
        cell=[10, 10, 15],
        pbc=[True, True, False],
    )
    slab_co.set_constraint(FixAtoms(indices=[0]))
    slab_co.new_array("mol-id", np.array([0, 1, 1], dtype=np.int64))
    rb = RigidBodyMove(max_trans=0.3, max_angle=0.5)
    d0 = float(np.linalg.norm(slab_co.positions[2] - slab_co.positions[1]))
    res_rb = NVT(slab_co, Zero(), 300.0, moves=[rb], rng=5).run(30)
    np.testing.assert_allclose(res_rb.current_atoms.positions[0], [0, 0, 0])
    d1 = float(
        np.linalg.norm(
            res_rb.current_atoms.positions[2]
            - res_rb.current_atoms.positions[1]
        )
    )
    assert d1 == pytest.approx(d0, abs=1e-10)

    # 3. MoleculeInsertDeleteMove ideal gas mean molecule count
    co_tpl = Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.15]])
    vol = 100.0
    box = Atoms(cell=np.eye(3) * vol ** (1.0 / 3.0), pbc=True)
    temp = 1.0 / kB
    target_n = 3.0
    mu = float(np.log(target_n / vol))
    mid = MoleculeInsertDeleteMove(
        co_tpl, chemical_potential=mu, de_broglie=1.0
    )
    gcmc_mol = GrandCanonical(
        box, Zero(), temp, mu, elements=[6], de_broglie=1.0, moves=[mid], rng=7
    ).run(2000, n_equil=500)
    mean_n_mol = float(gcmc_mol.n_atoms.mean()) / 2.0
    assert np.isclose(mean_n_mol, target_n, rtol=0.25)

    # 4. SemiGrandCanonical with TransmutationMove + LocalEnergy
    # With zero energy and d_mu = mu_B - mu_A, exact fraction of B is
    # 1 / (1 + exp(-beta * d_mu)).
    alloy = Atoms(
        "Cu" * 8,
        positions=np.column_stack(
            [np.arange(8) * 3.0, np.zeros(8), np.zeros(8)]
        ),
        cell=[30, 10, 10],
        pbc=True,
    )
    beta_sgc = 1.0
    t_sgc = 1.0 / (kB * beta_sgc)
    d_mu = 0.7
    sgc = SemiGrandCanonical(
        alloy,
        Zero(),
        t_sgc,
        chemical_potentials={"Cu": 0.0, "Ni": d_mu},
        max_step=0.0,
        disp_weight=0.0,
        rng=11,
    )
    res_sgc = sgc.run(1500, n_equil=300, record_atoms=True)
    frac_ni = float(
        np.mean([np.mean(a.numbers == 28) for a in res_sgc.atoms_history])
    )
    expected_frac = 1.0 / (1.0 + np.exp(-beta_sgc * d_mu))
    assert np.isclose(frac_ni, expected_frac, atol=0.08)

    # LocalEnergy works on TransmutationMove with LennardJones
    lj = LennardJones(
        sigma={28: 2.3, 29: 2.4},
        epsilon={28: 0.2, 29: 0.15},
        cutoff=5.0,
        shift=True,
    )
    sgc_lj = SemiGrandCanonical(
        alloy,
        lj,
        500.0,
        chemical_potentials={29: 0.0, 28: 0.1},
        moves=[TransmutationMove([29, 28])],
        rng=13,
    )
    r_lj = sgc_lj.run(20)
    assert r_lj.current_energy == pytest.approx(
        lj.energy(r_lj.current_atoms), abs=1e-10
    )

    # 5. ForceBiasMove supports FixCartesian and rejects FixBondLength;
    # MonteCarlo.__init__ merges initial energy+forces evaluation.
    a_fc = Atoms("Ar2", positions=[[0, 0, 0], [3.5, 0, 0]])
    a_fc.set_constraint(FixCartesian(0, mask=[True, True, False]))
    calls: list[tuple[str, ...]] = []

    class _CountingHarmonic(Harmonic):
        def evaluate(self, atoms, *, properties=("energy",), method=None):
            calls.append(tuple(properties))
            return super().evaluate(atoms, properties=properties, method=method)

    fb = ForceBiasMove(delta=0.1, acceptance="metropolis")
    mc_fb = NVT(a_fc, _CountingHarmonic(), 300.0, moves=[fb], rng=2)
    assert calls == [("energy", "forces")]
    r_fb = mc_fb.run(10)
    np.testing.assert_allclose(r_fb.current_atoms.positions[0, :2], [0.0, 0.0])

    a_bad = Atoms("Ar2", positions=[[0, 0, 0], [3.5, 0, 0]])
    a_bad.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="FixBondLength"):
        NVT(a_bad, Harmonic(), 300.0, moves=[fb], rng=2).run(1)


def test_mc_molecule_detailed_balance_guards_and_triclinic_force_bias() -> None:
    from typing import Any

    from ase.constraints import FixCartesian

    from arrayff.mc import (
        ForceBiasMove,
        GrandCanonical,
        MoleculeInsertDeleteMove,
        NVT,
        thermal_de_broglie,
    )
    from arrayff.models.base import Capabilities, PotentialBase

    class _Zero(PotentialBase):
        capabilities = Capabilities(
            analytic_forces=True, analytic_stress=False
        )

        def __init__(self) -> None:
            super().__init__(backend="numpy")

        def evaluate(
            self,
            atoms: Atoms,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ) -> dict[str, Any]:
            del method
            out: dict[str, Any] = {}
            if "energy" in properties:
                out["energy"] = 0.0
            if "forces" in properties:
                out["forces"] = np.zeros((len(atoms), 3), dtype=float)
            return out

    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    with pytest.raises(ValueError, match="both be provided"):
        MoleculeInsertDeleteMove(co, proposal_sampler=lambda a, r: (co, 0.0))

    # Default GrandCanonical leaves de_broglie=1.0 for InsertDeleteMove, while
    # MoleculeInsertDeleteMove uses physical thermal_de_broglie unless explicit.
    box = Atoms(cell=[10.0, 10.0, 10.0], pbc=True)
    mid = MoleculeInsertDeleteMove(co, chemical_potential=-0.2)
    gcmc_default = GrandCanonical(
        box, _Zero(), 300.0, -0.2, elements=[6], moves=[mid], rng=0
    )
    assert gcmc_default.de_broglie == 1.0
    assert mid._resolve_lam(gcmc_default) == pytest.approx(
        thermal_de_broglie(mid.template_mass, 300.0)
    )
    gcmc_default.de_broglie = 0.75
    assert mid._resolve_lam(gcmc_default) == pytest.approx(0.75)

    # z_bounds filters deletion candidates by unwrapped COM and preserves
    # FixCartesian constraints on remaining atoms.
    slab = Atoms(
        "CuCOCO",
        positions=[
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [2.0, 2.0, 3.15],
            [5.0, 5.0, 6.0],
            [5.0, 5.0, 7.15],
        ],
        cell=[10.0, 10.0, 12.0],
        pbc=[True, True, False],
    )
    slab.new_array("mol-id", np.array([0, 1, 1, 2, 2], dtype=np.int64))
    slab.set_constraint(FixCartesian(0, mask=[True, True, False]))
    mid_z = MoleculeInsertDeleteMove(
        co, z_bounds=(5.0, 9.0), chemical_potential=-0.2
    )
    groups = mid_z._molecule_groups(slab)
    assert [gid for gid, _ in groups] == [2]
    trial = mid_z._delete(slab, np.random.default_rng(0), groups)
    assert trial is not None
    assert len(slab) == 3
    assert any(isinstance(c, FixCartesian) for c in slab.constraints)

    # ForceBiasMove on a triclinic cell with partial FixCartesian must not
    # teleport the fixed Cartesian axes when the free axis crosses boundary.
    triclinic = Atoms(
        "Ar",
        positions=[[1.0, 1.0, 9.95]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [3.0, 0.0, 10.0]],
        pbc=True,
    )
    triclinic.set_constraint(FixCartesian(0, mask=[True, True, False]))
    fb = ForceBiasMove(delta=0.2, acceptance="metropolis")
    nvt = NVT(triclinic, _Zero(), 300.0, moves=[fb], rng=1)
    nvt.run(50)
    np.testing.assert_allclose(nvt.atoms.positions[0, :2], [1.0, 1.0])
    assert abs(float(nvt.atoms.positions[0, 2]) - 9.95) < 5.0


def test_force_bias_uniform_preserves_non_cartesian_constraints() -> None:
    from typing import Any

    from ase.constraints import FixBondLengths

    from arrayff.mc import ForceBiasMove, NVT
    from arrayff.models.base import Capabilities, PotentialBase

    class _Zero(PotentialBase):
        capabilities = Capabilities(
            analytic_forces=True, analytic_stress=False
        )

        def __init__(self) -> None:
            super().__init__(backend="numpy")

        def evaluate(
            self,
            atoms: Atoms,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ) -> dict[str, Any]:
            del method
            out: dict[str, Any] = {}
            if "energy" in properties:
                out["energy"] = 0.0
            if "forces" in properties:
                out["forces"] = np.zeros((len(atoms), 3), dtype=float)
            return out

    mol = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.15, 0.0, 0.0]])
    d0 = float(np.linalg.norm(mol.positions[1] - mol.positions[0]))
    mol.set_constraint(FixBondLengths([[0, 1]]))
    fb = ForceBiasMove(delta=0.2, acceptance="uniform")
    nvt = NVT(mol, _Zero(), 300.0, moves=[fb], rng=3)
    nvt.run(20)
    d_final = float(
        np.linalg.norm(nvt.atoms.positions[1] - nvt.atoms.positions[0])
    )
    assert d_final == pytest.approx(d0, abs=1e-6)
