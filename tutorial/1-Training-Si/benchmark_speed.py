"""Benchmark energy and force evaluation speed on Si supercells (64/216/512 atoms)."""

from __future__ import annotations

import json
import pathlib
import statistics
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import bulk

from arrayff.train import model_from_checkpoint

DEFAULT_REPEATS = ((2, 2, 2), (3, 3, 3), (4, 4, 4))  # 64, 216, 512 atoms


def make_si_supercells(
    repeats: Sequence[tuple[int, int, int]] = DEFAULT_REPEATS,
    seed: int = 0,
) -> dict[int, Atoms]:
    """Create rattled diamond-Si supercells keyed by atom count."""
    base = bulk("Si", "diamond", a=5.43, cubic=True)
    cells: dict[int, Atoms] = {}
    for rep in repeats:
        atoms = base.repeat(rep)
        atoms.rattle(0.05, seed=seed)
        cells[len(atoms)] = atoms
    return cells


def _time_call(
    fn: Any,
    atoms: Atoms,
    *,
    repeats: int = 5,
    jitter: float = 1e-3,
) -> float:
    """Warm up once, then return median wall-clock time in ms over ``repeats``."""
    rng = np.random.default_rng(123)
    work = atoms.copy()
    t0 = time.perf_counter()
    fn(work)
    first_ms = (time.perf_counter() - t0) * 1e3

    n_runs = 3 if first_ms > 100.0 else repeats
    times: list[float] = []
    for _ in range(n_runs):
        step = atoms.copy()
        step.positions = atoms.positions + rng.normal(
            scale=jitter, size=atoms.positions.shape
        )
        start = time.perf_counter()
        fn(step)
        times.append((time.perf_counter() - start) * 1e3)
    return float(statistics.median(times))


def benchmark_potential(
    potential: Any,
    supercells: Mapping[int, Atoms],
    *,
    repeats: int = 5,
) -> dict[str, float]:
    """Measure median energy and energy+forces wall time (ms) per supercell size."""
    timings: dict[str, float] = {}
    for n_atoms, atoms in sorted(supercells.items()):
        potential.clear_cache()
        timings[f"E_{n_atoms}"] = _time_call(
            potential.energy, atoms, repeats=repeats
        )
        potential.clear_cache()
        timings[f"F_{n_atoms}"] = _time_call(
            potential.energy_and_forces, atoms, repeats=repeats
        )
    return timings


def benchmark_checkpoints(
    checkpoints: Mapping[str, str | pathlib.Path],
    *,
    supercells: Mapping[int, Atoms] | None = None,
    repeats: int = 5,
    out_json: str | pathlib.Path | None = None,
) -> dict[str, dict[str, float]]:
    """Load each checkpoint via ``model_from_checkpoint`` and benchmark its potential."""
    cells = supercells if supercells is not None else make_si_supercells()
    summary: dict[str, dict[str, float]] = {}
    for name, ckpt_path in checkpoints.items():
        path = pathlib.Path(ckpt_path)
        if not path.is_file():
            continue
        model, _ = model_from_checkpoint(path)
        model.eval()
        pot = model.to_potential()
        summary[name] = benchmark_potential(pot, cells, repeats=repeats)
    if out_json is not None:
        target = pathlib.Path(out_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent
    runs = here / "runs"
    names = [
        "lj_scratch",
        "lj_finetune",
        "eam_scratch",
        "eam_finetune",
        "uf2_scratch",
        "uf3_scratch",
        "uf3_finetune",
        "uf3_qeq_scratch",
        "uf3_qeq_lj_scratch",
        "reaxff_scratch",
        "reaxff_finetune",
        "nequip_scratch",
        "nequip_finetune",
    ]
    ckpts = {n: runs / n / "best.pt" for n in names}
    data = benchmark_checkpoints(ckpts, out_json=runs / "speed_benchmark.json")
    print(json.dumps(data, indent=2))
