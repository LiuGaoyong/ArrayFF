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

DATA = Path(__file__).parent / "data"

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
    result = tf.run(3000, n_equil=500)
    assert np.isclose(result.mean_energy, expected, rtol=0.15)
    masses = atoms.get_masses()
    step = 0.05 / 3.0 * np.sqrt(np.pi * masses.min() / (2.0 * kB * temperature))
    assert result.time[-1] == pytest.approx(step * (3000 + 500))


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
    import shutil
    import subprocess

    from ase.build import bulk

    from arrayff.mc import TimeStampedMove
    from arrayff.models.eam.eam import EAM

    lammps = shutil.which("lmp_serial")
    if lammps is None:
        pytest.skip("lmp_serial is not installed")
    potential = (DATA / "eam" / "Cu_zhou.eam.alloy").as_posix()
    crystal = bulk("Cu", "fcc", a=3.615, cubic=True)
    # This setfl file stores Cu as Z=1; the table itself is the Zhou Cu EAM.
    crystal.numbers[:] = 1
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
    from arrayff.models.eam.eam import EAM
    from arrayff.models.pairwise.lj import LennardJones
    from arrayff.models.uf.uf3 import UF3

    uf3 = Path(__file__).parent / "data" / "uf3" / "Nb.uf3"
    eam = (DATA / "eam" / "CuNi.eam.alloy").as_posix()
    copper = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    copper.rattle(0.05, seed=1)
    niobium = bulk("Nb", "bcc", a=3.3, cubic=True).repeat((2, 2, 2))
    niobium.rattle(0.05, seed=2)
    alloy = copper.copy()
    alloy.numbers[:4] = 28
    cases = [
        (LennardJones(sigma=2.5, epsilon=0.1, cutoff=6.0), copper),
        (EMT(), copper),
        (EAM(eam), alloy),
        (UF3(uf3), niobium),
    ]
    library = (DATA / "meam" / "library.meam").as_posix()
    if Path(library).exists():
        from arrayff.models.meam import MEAM
        meam = (DATA / "meam" / "Cu.meam").as_posix()
        large = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((3, 3, 3))
        large.rattle(0.05, seed=4)
        cases.append((MEAM(library, meam, ("Cu",)), large))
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

    from arrayff.mc import DisplacementMove, LocalEnergy
    from arrayff.models import EMT
    from arrayff.models.eam.eam import EAM

    eam = (DATA / "eam" / "CuNi.eam.alloy").as_posix()
    # Large enough that the cluster stays below ``max_fraction``.
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((8, 8, 8))
    atoms.rattle(0.05, seed=3)
    cases = [EMT(), EAM(eam)]
    library = (DATA / "meam" / "library.meam").as_posix()
    if Path(library).exists():
        from arrayff.models.meam import MEAM

        meam = (DATA / "meam" / "Cu.meam").as_posix()
        cases.append(MEAM(library, meam, ("Cu",)))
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
    potential = EMT()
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
