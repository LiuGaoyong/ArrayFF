"""Tests for keep_compiled, batched composites/NequIP, Committee, Trainer."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models import CommitteePotential, LennardJones, PowerRepulsion


def _cu_frames(n: int = 3) -> list[Atoms]:
    frames = []
    for s in range(n):
        a = bulk("Cu", "fcc", a=3.6 + 0.02 * s, cubic=True)
        a.rattle(0.05, seed=s + 1)
        frames.append(a)
    return frames


def test_clear_cache_keep_compiled_preserves_evaluator_cache():
    pot = LennardJones(sigma=2.3, epsilon=0.1, cutoff=5.0, backend="numpy")
    atoms = _cu_frames(1)[0]
    pot.energy(atoms)
    sentinel = object()
    pot._evaluator._cache[("dummy",)] = sentinel  # type: ignore[attr-defined]

    calc = ArrayFFCalculator(pot)
    calc.reset()
    assert pot._evaluator._cache.get(("dummy",)) is sentinel  # type: ignore[attr-defined]

    pot.clear_cache(keep_compiled=False)
    assert ("dummy",) not in pot._evaluator._cache  # type: ignore[attr-defined]


def test_composite_and_energy_shift_evaluate_batch():
    torch = pytest.importorskip("torch")
    del torch
    from arrayff.models._torch_model import EnergyShiftPotential

    frames = _cu_frames(3)
    lj = LennardJones(sigma=2.3, epsilon=0.1, cutoff=5.0, backend="numpy")
    rep = PowerRepulsion(r0=2.0, strength=0.05, cutoff=4.5, backend="numpy")
    shift = EnergyShiftPotential({29: -1.5}, backend="numpy")
    combo = lj + rep + shift
    assert combo.capabilities.batched is True

    batch = combo.evaluate_batch(
        frames, properties=("energy", "forces", "stress", "energies")
    )
    single = [
        combo.evaluate(a, properties=("energy", "forces", "stress", "energies"))
        for a in frames
    ]
    np.testing.assert_allclose(
        batch["energy"], [r["energy"] for r in single], atol=1e-12
    )
    np.testing.assert_allclose(
        batch["forces"],
        np.concatenate([r["forces"] for r in single], axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        batch["stress"],
        np.stack([r["stress"] for r in single], axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        batch["energies"],
        np.concatenate([r["energies"] for r in single], axis=0),
        atol=1e-12,
    )


def test_nequip_evaluate_batch_matches_single():
    pytest.importorskip("torch")
    from arrayff.models.external import NequIP
    from tests.test_external_nequip import _StubNequIPNet, _si_crystal

    frames = [_si_crystal(seed=10), _si_crystal(seed=11)]
    pot = NequIP(_StubNequIPNet(), r_max=4.5, species=[14])
    batch = pot.evaluate_batch(
        frames, properties=("energy", "forces", "stress", "energies")
    )
    singles = [
        pot.evaluate(a, properties=("energy", "forces", "stress", "energies"))
        for a in frames
    ]
    np.testing.assert_allclose(
        batch["energy"], [r["energy"] for r in singles], atol=1e-12
    )
    np.testing.assert_allclose(
        batch["forces"],
        np.concatenate([r["forces"] for r in singles], axis=0),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        batch["stress"],
        np.stack([r["stress"] for r in singles], axis=0),
        atol=1e-10,
    )


def test_committee_potential_uncertainty_ood_and_ase():
    frames = _cu_frames(2)
    m1 = LennardJones(sigma=2.30, epsilon=0.10, cutoff=5.0, backend="numpy")
    m2 = LennardJones(sigma=2.35, epsilon=0.12, cutoff=5.0, backend="numpy")
    m3 = LennardJones(sigma=2.25, epsilon=0.08, cutoff=5.0, backend="numpy")

    ood_events: list[float] = []
    comm = CommitteePotential(
        [m1, m2, m3],
        uncertainty_threshold=1e-6,
        on_ood=lambda _a, res: ood_events.append(float(res["max_force_std"])),
    )
    res = comm.evaluate(frames[0], properties=("energy", "forces", "stress"))
    e_members = [m.energy(frames[0]) for m in (m1, m2, m3)]
    assert res["energy"] == pytest.approx(float(np.mean(e_members)), rel=1e-12)
    assert res["energy_std"] == pytest.approx(
        float(np.std(e_members)), rel=1e-12
    )
    assert res["max_force_std"] > 0.0
    assert len(ood_events) == 1

    # Batch evaluation matches single evaluation
    b = comm.evaluate_batch(frames, properties=("energy", "forces"))
    assert b["energy"].shape == (2,)
    assert b["energy_std"].shape == (2,)
    assert b["max_force_std"].shape == (2,)
    assert b["energy"][0] == pytest.approx(res["energy"], rel=1e-12)
    assert b["max_force_std"][0] == pytest.approx(
        res["max_force_std"], rel=1e-12
    )

    # ASE calculator exposes force_uncertainty & energy_uncertainty
    a = frames[0].copy()
    a.calc = ArrayFFCalculator(comm)
    _ = a.get_potential_energy()
    _ = a.get_forces()
    assert a.calc.results["force_uncertainty"] == pytest.approx(
        res["max_force_std"], rel=1e-12
    )
    assert a.calc.results["energy_uncertainty"] == pytest.approx(
        res["energy_std"], rel=1e-12
    )


def test_trainer_in_memory_and_weighted_references(tmp_path):
    pytest.importorskip("torch")
    import io

    from arrayff.cli.config import build_config
    from arrayff.train import Reference, Trainer

    true_lo = LennardJones(sigma=2.25, epsilon=0.20, cutoff=5.5, shift=True)
    true_hi = LennardJones(sigma=2.45, epsilon=0.40, cutoff=5.5, shift=True)
    frames = _cu_frames(2)

    # Give frame 0 (true_lo) 100x weight vs frame 1 (true_hi)
    refs_lo_heavy = [
        Reference(
            frames[0],
            true_lo.energy(frames[0]),
            true_lo.energy_and_forces(frames[0])[1],
            None,
            weight=100.0,
        ),
        Reference(
            frames[1],
            true_hi.energy(frames[1]),
            true_hi.energy_and_forces(frames[1])[1],
            None,
            weight=1.0,
        ),
    ]
    cfg = build_config(
        flags={
            "model.spec": "lj",
            "model.species": [29],
            "data.train": "in_memory_placeholder.xyz",
            "train.epochs": 5,
            "train.batch_size": 2,
            "train.lr": 1e-2,
            "output.dir": str(tmp_path / "run"),
        },
        overrides=["data.valid_fraction=0.0"],
    )
    summary = Trainer(
        cfg, train_structures=refs_lo_heavy, stream=io.StringIO()
    ).fit()
    assert summary["epoch"] == 5
    assert np.isfinite(summary["best"])


def test_committee_evaluate_batch_averages_charges() -> None:
    from typing import Any

    from arrayff.models.base import Capabilities, PotentialBase

    class _ChargedDummyPotential(PotentialBase):
        supports_charges = True
        capabilities = Capabilities(
            analytic_forces=True,
            analytic_stress=False,
            produces_charges=True,
            batched=True,
        )

        def __init__(self, charge_scale: float) -> None:
            super().__init__(backend="numpy")
            self.charge_scale = float(charge_scale)

        def evaluate(
            self,
            atoms: Atoms,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ) -> dict[str, Any]:
            del method
            n = len(atoms)
            out: dict[str, Any] = {}
            if "energy" in properties:
                out["energy"] = float(self.charge_scale * n)
            if "forces" in properties:
                out["forces"] = np.zeros((n, 3), dtype=float)
            if "charges" in properties:
                q = np.full(n, self.charge_scale, dtype=float)
                q[-1] = -float(np.sum(q[:-1])) if n > 1 else 0.0
                out["charges"] = q
            return out

        def evaluate_batch(
            self,
            atoms_list: Any,
            *,
            properties: tuple[str, ...] = ("energy",),
            method: str | None = None,
        ) -> dict[str, np.ndarray]:
            del method
            frames = [
                self.evaluate(a, properties=properties) for a in atoms_list
            ]
            out: dict[str, np.ndarray] = {}
            if "energy" in properties:
                out["energy"] = np.array(
                    [r["energy"] for r in frames], dtype=float
                )
            if "forces" in properties:
                out["forces"] = np.concatenate(
                    [r["forces"] for r in frames], axis=0
                )
            if "charges" in properties:
                out["charges"] = np.concatenate(
                    [r["charges"] for r in frames], axis=0
                )
            return out

    comm = CommitteePotential(
        [_ChargedDummyPotential(0.2), _ChargedDummyPotential(0.6)]
    )
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    batch = comm.evaluate_batch([h2, h2], properties=("energy", "charges"))
    assert "charges" in batch
    np.testing.assert_allclose(batch["charges"], [0.4, -0.4, 0.4, -0.4])
