"""Shared simulation, analysis, and plotting module for the Cu(001) tfMC tutorial.

Reproduces Mees et al., Phys. Rev. B 85, 134301 (2012) (Table I, Fig. 3,
Fig. 5, Fig. 6, and Table II) using two built-in Cu EAM potentials:
  1. ``Cu_mishin1.eam.alloy`` (Mishin 2001, E_hop = 0.506 eV)
  2. ``Cu_zhou.eam.alloy``    (Zhou 2001,   E_hop = 0.431 eV)

Run once from the repository root or tutorial directory:
    python run_diffusion.py --workers 8 --force

Both ``tfMC.ipynb`` (English) and ``tfMC_zh.ipynb`` (Chinese) load the saved
results from ``results/`` and reuse the plotting/table helpers defined here.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from ase import Atom, Atoms, units
from ase.build import bulk
from ase.constraints import FixAtoms, FixedLine
from ase.filters import UnitCellFilter
from ase.md.langevin import Langevin
from ase.optimize import LBFGS

from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.mc import NVT, TimeStampedMove
from arrayff.mc.force_bias import _mean_timestep
from arrayff.models.base import PotentialBase
from arrayff.models.eam.eam import EAM

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
ASE_TIME_TO_S = 1.0 / (1e15 * units.fs)

# Built-in Cu EAM potentials to benchmark side by side.
POTENTIALS: dict[str, dict[str, Any]] = {
    "mishin": {
        "file": "Cu_mishin1.eam.alloy",
        "label": "Mishin (2001) EAM",
        "element_map": {1: 29},
        "skin": 1.2,
        "fig5_temp": 750.0,
        "fig5_steps": 40_000,
    },
    "zhou": {
        "file": "Cu_zhou.eam.alloy",
        "label": "Zhou (2001) EAM",
        "element_map": {1: 29},
        "skin": 1.2,
        "fig5_temp": 700.0,
        "fig5_steps": 25_000,
    },
}

# Simulation parameters
TST_TEMPS = [500.0, 600.0, 750.0, 1000.0]
TST_STEPS = 100_000

FIG5_DELTA = 0.10
FIG5_EQUIL = 500
FIG5_STRIDE = 10

TFMC_TEMPS = [700.0, 775.0, 850.0, 925.0, 1000.0]
TFMC_DELTA = 0.10
TFMC_REPS = 4
TFMC_EQUIL = 500
TFMC_STEPS = 10_000
TFMC_STRIDE = 10

MD_TEMPS = [800.0, 900.0, 1000.0]
MD_DT_FS = 3.0
MD_REPS = 4
MD_EQUIL = 800
MD_STEPS = 10_000
MD_STRIDE = 10

BOOTSTRAP_SAMPLES = 1000

# Literature reference values from Mees et al. (2012), Table II (Refs. 26, 31-35)
TABLE_II_LITERATURE: list[tuple[str, float, float]] = [
    ("Mees et al. (2012) [MD]", 0.52, 52.5),
    ("Mees et al. (2012) [tfMC]", 0.48, 14.7),
    ("Kong (2008)", 0.51, 35.8),
    ("Yildirim (2007)", 0.50, 13.0),
    ("Yildirim (2006)", 0.51, 7.5),
    ("Kurpick (2001)", 0.44, 15.4),
    ("Boisvert (1997)", 0.49, 20.0),
    ("Evangelakis (1996)", 0.43, 20.9),
]


# ---------------------------------------------------------------------------
# 1. 1D analytical benchmark (PDF Table I & Fig. 3)
# ---------------------------------------------------------------------------
def _tst_rate_1d(temp: float, r_period: float = 1.0, barrier: float = 0.25, mass: float = 60.0) -> float:
    beta = 1.0 / (units.kB * temp)
    grid = np.linspace(-0.5 * r_period, 0.5 * r_period, 4001)
    u = 0.5 * barrier * (1.0 - np.cos(2.0 * np.pi * grid / r_period))
    z_part = float(np.trapezoid(np.exp(-beta * u), grid))
    return float(
        np.sqrt(2.0 * units.kB * temp / (np.pi * mass))
        * np.exp(-beta * barrier)
        / z_part
        / ASE_TIME_TO_S
    )


def run_1d_benchmark() -> dict[str, Any]:
    """Verify PDF Table I timesteps and Fig. 3 1D sinusoidal TST crossing rates."""
    masses = [1.0, 50.0, 100.0, 150.0, 200.0]
    temps_t1 = [200, 300, 400, 500, 600, 700]
    table_i = {
        str(int(m)): [
            round(float(_mean_timestep(0.12, m, 1.0 / (units.kB * t)) / units.fs), 2)
            for t in temps_t1
        ]
        for m in masses
    }

    r_1d, q_1d, m_1d, delta_1d = 1.0, 0.25, 60.0, 0.10

    class Sinusoid1D(PotentialBase):
        def __init__(self) -> None:
            super().__init__(backend="numpy")

        def evaluate(self, atoms, *, properties=("energy",), method=None):
            x = float(atoms.positions[0, 0])
            e = 0.5 * q_1d * (1.0 - np.cos(2.0 * np.pi * x / r_1d))
            out: dict[str, Any] = {"energy": float(e)}
            if "forces" in properties:
                fx = -q_1d * (np.pi / r_1d) * np.sin(2.0 * np.pi * x / r_1d)
                out["forces"] = np.array([[fx, 0.0, 0.0]])
            return out

    rows = []
    for idx, temp in enumerate(TST_TEMPS):
        a1 = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
        a1.set_masses([m_1d])
        mc = NVT(a1, Sinusoid1D(), temp, moves=[TimeStampedMove(delta_1d)], rng=10 + idx)
        crossings, prev_well = 0, 0
        for _ in mc.irun(TST_STEPS):
            well = int(np.floor((mc.atoms.positions[0, 0] + 0.5 * r_1d) / r_1d))
            if well != prev_well:
                crossings += abs(well - prev_well)
                prev_well = well
        ks = float(crossings / (mc.time * ASE_TIME_TO_S))
        kt = _tst_rate_1d(temp, r_1d, q_1d, m_1d)
        rows.append({"T": temp, "k_tfmc": ks, "k_tst": kt, "ratio": ks / kt})

    return {"table_i_temps": temps_t1, "table_i": table_i, "fig3": rows}


# ---------------------------------------------------------------------------
# 2. Cu(001) slab builder & static hopping barrier
# ---------------------------------------------------------------------------
def build_cu001_slab(pot_file: str, element_map: dict[int, int], skin: float = 1.2) -> dict[str, Any]:
    """Relax bulk fcc Cu, construct 6-layer Cu(001) + adatom, and compute E_hop."""
    eam = EAM(pot_file, element_map=element_map, skin=skin)
    calc = ArrayFFCalculator(eam)

    cu_bulk = bulk("Cu", "fcc", a=3.615, cubic=True)
    cu_bulk.calc = calc
    LBFGS(UnitCellFilter(cu_bulk), logfile=None).run(fmax=1e-4)  # type: ignore
    a0 = float(cu_bulk.cell.lengths()[0])
    r_nn = float(a0 / np.sqrt(2.0))

    slab = bulk("Cu", "fcc", a=a0, cubic=True) * (4, 4, 3)
    slab.cell.array[2, 2] = 30.0
    slab.pbc = [True, True, True]

    z_min = float(slab.positions[:, 2].min())
    z_top = float(slab.positions[:, 2].max())
    bottom_mask = slab.positions[:, 2] < z_min + 0.5
    assert int(bottom_mask.sum()) == 32

    def relax_at(x: float, y: float, fix_xy: bool) -> tuple[Atoms, float]:
        atoms = slab.copy()
        atoms.append(Atom("Cu", position=(x, y, z_top + 0.5 * a0)))
        mask = np.append(bottom_mask, False)
        cons: list[Any] = [FixAtoms(mask=mask)]
        if fix_xy:
            cons.append(FixedLine(len(atoms) - 1, direction=[0, 0, 1]))
        atoms.set_constraint(cons)
        atoms.calc = calc
        LBFGS(atoms, logfile=None).run(fmax=1e-4)  # type: ignore
        return atoms, float(atoms.get_potential_energy())

    adatom_slab, e_hollow = relax_at(0.0, 0.0, fix_xy=False)
    _, e_bridge = relax_at(0.25 * a0, 0.25 * a0, fix_xy=True)
    e_hop = e_bridge - e_hollow

    fixed_mask = np.append(bottom_mask, False)
    adatom_slab.set_constraint(FixAtoms(mask=fixed_mask))

    hollow_sites = []
    for ix in range(4):
        for iy in range(4):
            hollow_sites.append((ix * a0, iy * a0))
            hollow_sites.append(((ix + 0.5) * a0, (iy + 0.5) * a0))

    return {
        "atoms": adatom_slab,
        "a0": a0,
        "R_nn": r_nn,
        "cutoff": float(eam.cutoff),
        "e_hollow": e_hollow,
        "e_bridge": e_bridge,
        "e_hop": e_hop,
        "fixed_indices": np.where(fixed_mask)[0],
        "adatom_index": len(adatom_slab) - 1,
        "cell_xy": np.diag(adatom_slab.cell.array)[:2].copy(),
        "hollow_sites": np.array(hollow_sites, dtype=float),
    }


# ---------------------------------------------------------------------------
# 3. Robust trajectory analysis (fixed hysteresis exchange detector)
# ---------------------------------------------------------------------------
def extract_hopping_segments(
    positions: np.ndarray,
    initial_adatom_idx: int,
    box_xy: np.ndarray,
    *,
    z_margin: float = 0.5,
    min_persist: int = 5,
    min_seg_len: int = 25,
) -> tuple[list[np.ndarray], int]:
    """Split (F, N, 3) trajectory into pure surface-hopping segments.

    A genuine exchange / concerted push-out event is declared only when another
    atom stays more than ``z_margin`` Angstrom above the active adatom for at
    least ``min_persist`` consecutive frames. Single-frame thermal fluctuations
    therefore do not fragment the trajectory.
    """
    n_frames = len(positions)
    active = int(initial_adatom_idx)
    seg_start = 0
    candidate: int | None = None
    persist_count = 0
    cand_start = 0
    raw_segments: list[tuple[int, int, int]] = []
    n_exchanges = 0

    for k in range(n_frames):
        z = positions[k, :, 2]
        top = int(np.argmax(z))
        if top != active and (z[top] - z[active]) > z_margin:
            if top == candidate:
                persist_count += 1
            else:
                candidate = top
                cand_start = k
                persist_count = 1
            if persist_count >= min_persist:
                if cand_start - seg_start >= min_seg_len:
                    raw_segments.append((active, seg_start, cand_start))
                active = top
                seg_start = k + 1
                candidate = None
                persist_count = 0
                n_exchanges += 1
        else:
            candidate = None
            persist_count = 0

    if n_frames - seg_start >= min_seg_len:
        raw_segments.append((active, seg_start, n_frames))
    if not raw_segments:
        raw_segments = [(initial_adatom_idx, 0, n_frames)]

    unwrapped_segs: list[np.ndarray] = []
    for atom_id, lo, hi in raw_segments:
        xy = positions[lo:hi, atom_id, :2].astype(float, copy=True)
        unw = np.empty_like(xy)
        unw[0] = xy[0]
        for i in range(1, len(xy)):
            dr = xy[i] - xy[i - 1]
            dr -= np.round(dr / box_xy) * box_xy
            unw[i] = unw[i - 1] + dr
        unwrapped_segs.append(unw)
    return unwrapped_segs, n_exchanges


def _nearest_hollow_site(xy: np.ndarray, sites: np.ndarray, box_xy: np.ndarray) -> int:
    diff = sites - xy[None, :]
    diff -= np.round(diff / box_xy[None, :]) * box_xy[None, :]
    return int(np.argmin(np.sum(diff * diff, axis=1)))


def identify_jumps(
    unwrapped_xy: np.ndarray,
    wrapped_xy: np.ndarray,
    sites: np.ndarray,
    box_xy: np.ndarray,
    min_dwell: int = 3,
) -> list[tuple[int, int]]:
    """Return ``[(frame_idx, site_id), ...]`` for confirmed hollow-to-hollow hops."""
    site_seq = [_nearest_hollow_site(xy, sites, box_xy) for xy in wrapped_xy]
    confirmed = site_seq[0]
    jumps: list[tuple[int, int]] = []
    cand = None
    dwell = 0
    for k, s in enumerate(site_seq):
        if s == confirmed:
            cand = None
            dwell = 0
        else:
            if s == cand:
                dwell += 1
            else:
                cand = s
                dwell = 1
            if dwell >= min_dwell:
                confirmed = s
                jumps.append((k, s))
                cand = None
                dwell = 0
    return jumps


def bootstrap_rate_constant(
    segments: list[np.ndarray],
    dt_frame_s: float,
    jump_dist_r: float,
    is_tfmc: bool,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Compute D (Eq. 29), k (Eq. 30), and 95% bootstrap CI (Ref. 36)."""
    max_len = max(len(s) for s in segments)
    max_lag = max(8, min(max_len // 2, 160))
    lo = max(2, int(0.20 * max_lag))
    hi = max(lo + 4, int(0.80 * max_lag))
    lags_s = np.arange(lo, hi) * dt_frame_s

    lag_samples: list[np.ndarray] = []
    for lag in range(lo, hi):
        sq_list = [
            np.sum((seg[lag:] - seg[:-lag]) ** 2, axis=1)
            for seg in segments
            if len(seg) > lag
        ]
        lag_samples.append(np.concatenate(sq_list) if sq_list else np.array([0.0]))

    denom = (0.5 * jump_dist_r) ** 2 if is_tfmc else jump_dist_r**2

    def fit_k(msd_vals: np.ndarray) -> float:
        slope, _ = np.polyfit(lags_s, msd_vals, 1)
        if slope <= 0.0:
            slope = float(np.dot(lags_s, msd_vals) / np.dot(lags_s, lags_s))
        d_val = max(float(slope) / 4.0, 1e-12)
        return 4.0 * d_val / denom

    msd_mean = np.array([float(np.mean(s)) for s in lag_samples])
    k_mean = fit_k(msd_mean)

    rng = np.random.default_rng(seed)
    boot_k = []
    for _ in range(n_boot):
        msd_b = np.array(
            [float(np.mean(rng.choice(s, size=len(s), replace=True))) for s in lag_samples]
        )
        kb = fit_k(msd_b)
        if kb > 1e5:
            boot_k.append(kb)
    boot_ln = np.log(np.array(boot_k)) if boot_k else np.array([np.log(k_mean)])
    return k_mean, float(np.log(k_mean)), float(np.percentile(boot_ln, 2.5)), float(np.percentile(boot_ln, 97.5))


def fit_arrhenius(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Fit ln(k) = ln(nu0) - Ea / (kB * T) (Eq. 31); return (Ea [eV], nu0 [THz])."""
    ts = np.array([r["T"] for r in rows], dtype=float)
    lnks = np.array([r["ln_k"] for r in rows], dtype=float)
    slope, intercept = np.polyfit(1.0 / (units.kB * ts), lnks, 1)
    return -float(slope), float(np.exp(intercept) * 1e-12)


# ---------------------------------------------------------------------------
# 4. Top-level picklable worker functions for ProcessPoolExecutor
# ---------------------------------------------------------------------------
def _make_atoms_from_payload(payload: dict[str, Any]) -> Atoms:
    atoms = Atoms(
        numbers=payload["numbers"],
        positions=payload["positions"],
        cell=payload["cell"],
        pbc=[True, True, True],
    )
    atoms.set_constraint(FixAtoms(indices=payload["fixed_indices"]))
    return atoms


def _worker_fig5(task: dict[str, Any]) -> dict[str, Any]:
    atoms = _make_atoms_from_payload(task["slab"])
    fixed_idx = np.asarray(task["slab"]["fixed_indices"], dtype=int)
    initial_fixed = atoms.positions[fixed_idx].copy()
    adatom_idx = int(task["slab"]["adatom_index"])
    cell_xy = np.asarray(task["slab"]["cell_xy"], dtype=float)
    hollow_sites = np.asarray(task["slab"]["hollow_sites"], dtype=float)

    pot = EAM(task["pot_file"], element_map=task["element_map"], skin=task["skin"])
    mc = NVT(atoms, pot, task["temp"], moves=[TimeStampedMove(FIG5_DELTA)], rng=task["seed"])
    t0 = time.perf_counter()
    res = mc.run(task["steps"], n_equil=FIG5_EQUIL, record_interval=FIG5_STRIDE, record_atoms=True)
    elapsed = time.perf_counter() - t0

    max_fixed_disp = float(np.max(np.abs(res.current_atoms.positions[fixed_idx] - initial_fixed)))
    assert max_fixed_disp == 0.0, f"Fixed bottom layer moved by {max_fixed_disp} A!"

    positions = np.array([f.positions for f in res.atoms_history], dtype=float)
    segs, n_ex = extract_hopping_segments(positions, adatom_idx, cell_xy)
    # Use the longest pure-hopping segment for clean Fig. 5 visualization
    wrapped_xy = positions[:, adatom_idx, :2]
    unw = np.empty_like(wrapped_xy)
    unw[0] = wrapped_xy[0]
    for k in range(1, len(wrapped_xy)):
        dr = wrapped_xy[k] - wrapped_xy[k - 1]
        dr -= np.round(dr / cell_xy) * cell_xy
        unw[k] = unw[k - 1] + dr

    times_ps = (res.time - res.time[0]) / (1000.0 * units.fs)
    jumps = identify_jumps(unw, wrapped_xy, hollow_sites, cell_xy)
    dt_fs = float((res.time[-1] - res.time[0]) / task["steps"] / units.fs)

    return {
        "kind": "fig5",
        "pot_key": task["pot_key"],
        "temp": task["temp"],
        "steps": task["steps"],
        "dt_fs": dt_fs,
        "elapsed_s": elapsed,
        "max_fixed_disp": max_fixed_disp,
        "n_exchanges": n_ex,
        "unwrapped_xy": unw,
        "times_ps": times_ps,
        "jumps": np.array(jumps, dtype=int) if jumps else np.empty((0, 2), dtype=int),
    }


def _worker_tfmc(task: dict[str, Any]) -> dict[str, Any]:
    atoms = _make_atoms_from_payload(task["slab"])
    adatom_idx = int(task["slab"]["adatom_index"])
    cell_xy = np.asarray(task["slab"]["cell_xy"], dtype=float)
    pot = EAM(task["pot_file"], element_map=task["element_map"], skin=task["skin"])
    mc = NVT(atoms, pot, task["temp"], moves=[TimeStampedMove(TFMC_DELTA)], rng=task["seed"])
    res = mc.run(task["steps"], n_equil=TFMC_EQUIL, record_interval=TFMC_STRIDE, record_atoms=True)
    positions = np.array([f.positions for f in res.atoms_history], dtype=float)
    segs, n_ex = extract_hopping_segments(positions, adatom_idx, cell_xy)
    dt_frame_s = float((res.time[1] - res.time[0]) * ASE_TIME_TO_S)
    return {
        "kind": "tfmc",
        "pot_key": task["pot_key"],
        "temp": task["temp"],
        "dt_frame_s": dt_frame_s,
        "segments": segs,
        "n_exchanges": n_ex,
        "mean_energy": float(res.mean_energy),
    }


def _worker_md(task: dict[str, Any]) -> dict[str, Any]:
    atoms = _make_atoms_from_payload(task["slab"])
    fixed_idx = np.asarray(task["slab"]["fixed_indices"], dtype=int)
    adatom_idx = int(task["slab"]["adatom_index"])
    cell_xy = np.asarray(task["slab"]["cell_xy"], dtype=float)
    pot = EAM(task["pot_file"], element_map=task["element_map"], skin=task["skin"])
    atoms.calc = ArrayFFCalculator(pot)

    rng_vel = np.random.default_rng(task["seed"])
    masses = atoms.get_masses()[:, None]
    vel = rng_vel.normal(0.0, np.sqrt(units.kB * task["temp"] / masses), size=(len(atoms), 3))
    vel[fixed_idx] = 0.0
    atoms.set_velocities(vel)

    dyn = Langevin(
        atoms,
        timestep=MD_DT_FS * units.fs,
        temperature_K=task["temp"],
        friction=0.005 / units.fs,
        fixcm=False,
        rng=np.random.default_rng(task["seed"] + 10_000),
    )
    dyn.run(MD_EQUIL)
    pos_list, pe_list = [], []
    for _ in range(0, task["steps"], MD_STRIDE):
        dyn.run(MD_STRIDE)
        pos_list.append(atoms.positions.copy())
        pe_list.append(float(atoms.get_potential_energy()))
    positions = np.array(pos_list, dtype=float)
    segs, n_ex = extract_hopping_segments(positions, adatom_idx, cell_xy)
    dt_frame_s = MD_DT_FS * MD_STRIDE * 1e-15
    return {
        "kind": "md",
        "pot_key": task["pot_key"],
        "temp": task["temp"],
        "dt_frame_s": dt_frame_s,
        "segments": segs,
        "n_exchanges": n_ex,
        "mean_energy": float(np.mean(pe_list)),
    }


# ---------------------------------------------------------------------------
# 5. Orchestrator: run all simulations once and save to results/
# ---------------------------------------------------------------------------
def run_all(workers: int | None = None, force: bool = False, results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Run all benchmarks in parallel and write summary.json + fig5 npz files."""
    summary_path = results_dir / "summary.json"
    if summary_path.exists() and not force:
        return load_results(results_dir)["summary"]

    results_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers or min(os.cpu_count() or 4, 8)
    t_start = time.perf_counter()

    print("Step 1/3: Running 1D analytical benchmark (PDF Table I & Fig. 3)...", flush=True)
    bench_1d = run_1d_benchmark()

    print("Step 2/3: Relaxing Cu(001) slabs & static hopping barriers for both EAMs...", flush=True)
    slabs: dict[str, dict[str, Any]] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for key, cfg in POTENTIALS.items():
        info = build_cu001_slab(cfg["file"], cfg["element_map"], cfg["skin"])
        slabs[key] = info
        atoms = info["atoms"]
        payloads[key] = {
            "numbers": atoms.numbers.copy(),
            "positions": atoms.positions.copy(),
            "cell": atoms.cell.array.copy(),
            "fixed_indices": info["fixed_indices"],
            "adatom_index": info["adatom_index"],
            "cell_xy": info["cell_xy"],
            "hollow_sites": info["hollow_sites"],
        }
        print(
            f"  [{key}] {cfg['file']}: rc={info['cutoff']:.3f} A, "
            f"a0={info['a0']:.6f} A, R={info['R_nn']:.4f} A, E_hop={info['e_hop']:.4f} eV",
            flush=True,
        )

    # Assemble parallel task queue
    fig5_tasks, tfmc_tasks, md_tasks = [], [], []
    for p_idx, (key, cfg) in enumerate(POTENTIALS.items()):
        fig5_tasks.append({
            "pot_key": key,
            "pot_file": cfg["file"],
            "element_map": cfg["element_map"],
            "skin": cfg["skin"],
            "slab": payloads[key],
            "temp": cfg["fig5_temp"],
            "steps": cfg["fig5_steps"],
            "seed": 500 + 100 * p_idx,
        })
        for t_idx, temp in enumerate(TFMC_TEMPS):
            for rep in range(TFMC_REPS):
                tfmc_tasks.append({
                    "pot_key": key,
                    "pot_file": cfg["file"],
                    "element_map": cfg["element_map"],
                    "skin": cfg["skin"],
                    "slab": payloads[key],
                    "temp": temp,
                    "steps": TFMC_STEPS,
                    "seed": 1000 + 500 * p_idx + 20 * t_idx + rep,
                })
        for t_idx, temp in enumerate(MD_TEMPS):
            for rep in range(MD_REPS):
                md_tasks.append({
                    "pot_key": key,
                    "pot_file": cfg["file"],
                    "element_map": cfg["element_map"],
                    "skin": cfg["skin"],
                    "slab": payloads[key],
                    "temp": temp,
                    "steps": MD_STEPS,
                    "seed": 5000 + 500 * p_idx + 20 * t_idx + rep,
                })

    total_tasks = len(fig5_tasks) + len(tfmc_tasks) + len(md_tasks)
    print(
        f"Step 3/3: Dispatching {total_tasks} tasks across {n_workers} worker processes...",
        flush=True,
    )

    fig5_out: dict[str, dict[str, Any]] = {}
    tfmc_grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    md_grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}

    done = 0
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = (
            [pool.submit(_worker_fig5, t) for t in fig5_tasks]
            + [pool.submit(_worker_tfmc, t) for t in tfmc_tasks]
            + [pool.submit(_worker_md, t) for t in md_tasks]
        )
        for fut in cf.as_completed(futures):
            res = fut.result()
            done += 1
            kind = res["kind"]
            if kind == "fig5":
                fig5_out[res["pot_key"]] = res
                print(
                    f"  [{done:2d}/{total_tasks}] FIG.5 {res['pot_key']} T={res['temp']:.0f}K: "
                    f"{len(res['jumps'])} jumps, fixed_disp={res['max_fixed_disp']:.1e} A ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
            elif kind == "tfmc":
                tfmc_grouped.setdefault((res["pot_key"], res["temp"]), []).append(res)
            else:
                md_grouped.setdefault((res["pot_key"], res["temp"]), []).append(res)
            if done % 10 == 0 or done == total_tasks:
                print(
                    f"  Progress: {done}/{total_tasks} tasks finished ({time.perf_counter() - t_start:.1f}s elapsed)",
                    flush=True,
                )

    # Aggregate results per potential
    pot_summaries: dict[str, Any] = {}
    for p_idx, (key, cfg) in enumerate(POTENTIALS.items()):
        info = slabs[key]
        f5 = fig5_out[key]
        np.savez_compressed(
            results_dir / f"{key}_fig5.npz",
            unwrapped_xy=f5["unwrapped_xy"],
            times_ps=f5["times_ps"],
            jumps=f5["jumps"],
        )

        tfmc_rows = []
        for t_idx, temp in enumerate(TFMC_TEMPS):
            reps = tfmc_grouped[(key, temp)]
            all_segs = [s for r in reps for s in r["segments"]]
            dt_frame_s = reps[0]["dt_frame_s"]
            k_val, lnk, ci_lo, ci_hi = bootstrap_rate_constant(
                all_segs, dt_frame_s, info["R_nn"], is_tfmc=True,
                n_boot=BOOTSTRAP_SAMPLES, seed=7000 + 100 * p_idx + t_idx,
            )
            tfmc_rows.append({
                "T": temp,
                "dt_fs": dt_frame_s / TFMC_STRIDE * 1e15,
                "k_hz": k_val,
                "ln_k": lnk,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "n_exchanges": int(sum(r["n_exchanges"] for r in reps)),
                "n_segments": len(all_segs),
                "mean_energy": float(np.mean([r["mean_energy"] for r in reps])),
            })

        md_rows = []
        for t_idx, temp in enumerate(MD_TEMPS):
            reps = md_grouped[(key, temp)]
            all_segs = [s for r in reps for s in r["segments"]]
            dt_frame_s = reps[0]["dt_frame_s"]
            k_val, lnk, ci_lo, ci_hi = bootstrap_rate_constant(
                all_segs, dt_frame_s, info["R_nn"], is_tfmc=False,
                n_boot=BOOTSTRAP_SAMPLES, seed=8000 + 100 * p_idx + t_idx,
            )
            md_rows.append({
                "T": temp,
                "dt_fs": MD_DT_FS,
                "k_hz": k_val,
                "ln_k": lnk,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "n_exchanges": int(sum(r["n_exchanges"] for r in reps)),
                "n_segments": len(all_segs),
                "mean_energy": float(np.mean([r["mean_energy"] for r in reps])),
            })

        ea_tfmc, nu0_tfmc = fit_arrhenius(tfmc_rows)
        ea_md, nu0_md = fit_arrhenius(md_rows)

        pot_summaries[key] = {
            "file": cfg["file"],
            "label": cfg["label"],
            "cutoff": info["cutoff"],
            "a0": info["a0"],
            "R_nn": info["R_nn"],
            "e_hop": info["e_hop"],
            "fig5": {
                "temp": f5["temp"],
                "steps": f5["steps"],
                "dt_fs": f5["dt_fs"],
                "total_ps": float(f5["times_ps"][-1]),
                "n_jumps": int(len(f5["jumps"])),
                "n_exchanges": int(f5["n_exchanges"]),
                "max_fixed_disp": f5["max_fixed_disp"],
            },
            "tfmc": {"rows": tfmc_rows, "Ea": ea_tfmc, "nu0_thz": nu0_tfmc},
            "md": {"rows": md_rows, "Ea": ea_md, "nu0_thz": nu0_md},
        }

    summary = {
        "benchmark_1d": bench_1d,
        "potentials": pot_summaries,
        "config": {
            "tfmc_reps": TFMC_REPS,
            "tfmc_steps_per_rep": TFMC_STEPS,
            "md_reps": MD_REPS,
            "md_steps_per_rep": MD_STEPS,
            "md_dt_fs": MD_DT_FS,
            "workers": n_workers,
            "wall_time_s": round(time.perf_counter() - t_start, 1),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved all results to {results_dir} in {summary['config']['wall_time_s']} s.", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 6. Shared loading, printing, and plotting helpers for EN & ZH notebooks
# ---------------------------------------------------------------------------
def load_results(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Load precomputed results (running ``run_all`` automatically if absent)."""
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        run_all(results_dir=results_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fig5_data = {}
    for key in POTENTIALS:
        npz = np.load(results_dir / f"{key}_fig5.npz")
        fig5_data[key] = {k: npz[k] for k in npz.files}
    return {"summary": summary, "fig5": fig5_data}


def print_table_i(summary: dict[str, Any]) -> None:
    b1 = summary["benchmark_1d"]
    temps = b1["table_i_temps"]
    print("PDF Table I check (Delta = 0.12 A, <dt> in fs):")
    header = "m_min \\ T | " + " | ".join(f"{t:5d} K" for t in temps)
    print(header)
    print("-" * len(header))
    for m_str, vals in b1["table_i"].items():
        print(f"{int(m_str):6d} u  | " + " | ".join(f"{v:6.2f} " for v in vals))


def plot_1d_benchmark(summary: dict[str, Any]) -> None:
    rows = summary["benchmark_1d"]["fig3"]
    print("\nPDF Fig. 3 check (1D sinusoid, R=1 A, Q=0.25 eV, m=60 u, Delta=0.10 A):")
    for r in rows:
        print(
            f"  T={r['T']:6.1f} K: k_tfMC={r['k_tfmc']:.3e} Hz, "
            f"k_TST={r['k_tst']:.3e} Hz, ratio={r['ratio']:.3f}"
        )
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    t_grid = np.linspace(450.0, 1100.0, 100)
    ax.plot(
        1.0 / t_grid,
        [np.log(_tst_rate_1d(t)) for t in t_grid],
        "k--",
        lw=1.6,
        label="Analytical TST (Eq. 28)",
    )
    ax.plot(
        [1.0 / r["T"] for r in rows],
        [np.log(r["k_tfmc"]) for r in rows],
        "D",
        ms=7,
        mfc="none",
        mew=1.8,
        color="C0",
        label="ArrayFF tfMC (Eq. 11 & 26)",
    )
    ax.set_xlabel(r"$1/T\ [\mathrm{K}^{-1}]$")
    ax.set_ylabel(r"$\ln(k)\ [\ln(\mathrm{Hz})]$")
    ax.set_title("1D Sinusoidal Benchmark (Mees et al. 2012, Fig. 3)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_fig5_dual(data: dict[str, Any]) -> None:
    """Side-by-side PDF FIG. 5 trajectories for Mishin and Zhou Cu EAMs."""
    summary = data["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    for ax, key in zip(axes, ("mishin", "zhou")):
        p = summary["potentials"][key]
        f5_meta = p["fig5"]
        assert f5_meta["max_fixed_disp"] == 0.0
        f5 = data["fig5"][key]
        unw = f5["unwrapped_xy"]
        times_ps = f5["times_ps"]
        jumps = f5["jumps"]

        sc = ax.scatter(
            unw[:, 0], unw[:, 1], c=times_ps, cmap="turbo",
            s=10, alpha=0.8, edgecolors="none",
        )
        prev_xy = unw[0]
        site_labels: dict[int, list[str]] = {}
        for j_num, (f_idx, site_id) in enumerate(jumps, start=1):
            cur_xy = unw[int(f_idx)]
            ax.annotate(
                "",
                xy=cur_xy,
                xytext=prev_xy,
                arrowprops=dict(arrowstyle="->", color="black", lw=1.1, shrinkA=5, shrinkB=5),
            )
            site_labels.setdefault(int(site_id), []).append(str(j_num))
            prev_xy = cur_xy

        placed = set()
        for f_idx, site_id in jumps:
            sid = int(site_id)
            if sid in placed:
                continue
            placed.add(sid)
            pos = unw[int(f_idx)]
            label = ",".join(site_labels[sid][:4])
            if len(site_labels[sid]) > 4:
                label += ",..."
            ax.text(
                pos[0] + 0.3,
                pos[1] + 0.3,
                label,
                fontsize=8.5,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.75),
            )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("tfMC time (ps)")
        ax.set_xlabel(r"x-coord. [$\mathrm{\AA}$]")
        ax.set_ylabel(r"y-coord. [$\mathrm{\AA}$]")
        ax.set_title(
            f"{p['label']} | T={f5_meta['temp']:.0f} K, "
            f"{f5_meta['total_ps']:.0f} ps ({f5_meta['n_jumps']} jumps)"
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_fig6_dual(summary: dict[str, Any]) -> None:
    """Side-by-side PDF FIG. 6 Arrhenius plots for Mishin and Zhou Cu EAMs."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)
    inv_t_line = np.linspace(0.00095, 0.00175, 120)
    t_line = 1.0 / inv_t_line
    linestyles = ["-", "--", ":", "-.", (0, (3, 1, 1, 1)), (0, (5, 2))]

    for ax, key in zip(axes, ("mishin", "zhou")):
        p = summary["potentials"][key]
        for (label, ea_ref, nu_ref), ls in zip(TABLE_II_LITERATURE[2:], linestyles):
            lnk_ref = np.log(nu_ref * 1e12) - ea_ref / (units.kB * t_line)
            ax.plot(inv_t_line, lnk_ref, ls=ls, lw=1.1, alpha=0.72, label=label)

        # tfMC points + fit
        tf_rows = p["tfmc"]["rows"]
        t_tf = np.array([r["T"] for r in tf_rows])
        lnk_tf = np.array([r["ln_k"] for r in tf_rows])
        err_tf = np.vstack([
            lnk_tf - np.array([r["ci_lo"] for r in tf_rows]),
            np.array([r["ci_hi"] for r in tf_rows]) - lnk_tf,
        ])
        ea_tf, nu_tf = p["tfmc"]["Ea"], p["tfmc"]["nu0_thz"]
        ax.errorbar(
            1.0 / t_tf, lnk_tf, yerr=np.maximum(err_tf, 0.0),
            fmt="D", ms=7, mfc="none", mew=1.8, capsize=3, color="C0",
            label=f"tfMC ($E_a={ea_tf:.2f}$ eV, $\\nu_0={nu_tf:.1f}$ THz)",
        )
        ax.plot(
            inv_t_line, np.log(nu_tf * 1e12) - ea_tf / (units.kB * t_line),
            color="C0", lw=1.6, alpha=0.85,
        )

        # MD points + fit
        md_rows = p["md"]["rows"]
        t_md = np.array([r["T"] for r in md_rows])
        lnk_md = np.array([r["ln_k"] for r in md_rows])
        err_md = np.vstack([
            lnk_md - np.array([r["ci_lo"] for r in md_rows]),
            np.array([r["ci_hi"] for r in md_rows]) - lnk_md,
        ])
        ea_md, nu_md = p["md"]["Ea"], p["md"]["nu0_thz"]
        ax.errorbar(
            1.0 / t_md, lnk_md, yerr=np.maximum(err_md, 0.0),
            fmt="o", ms=7, mfc="none", mew=1.8, capsize=3, color="C3",
            label=f"MD ($E_a={ea_md:.2f}$ eV, $\\nu_0={nu_md:.1f}$ THz)",
        )
        ax.plot(
            inv_t_line, np.log(nu_md * 1e12) - ea_md / (units.kB * t_line),
            color="C3", lw=1.4, ls="--", alpha=0.85,
        )

        ax.set_xlim(0.00095, 0.00175)
        ax.set_ylim(19.0, 27.5)
        ax.set_xlabel(r"$1/T\ [1/\mathrm{K}]$")
        ax.set_title(f"{p['label']} (static $E_{{\\mathrm{{hop}}}}={p['e_hop']:.3f}$ eV)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, loc="lower left")

    axes[0].set_ylabel(r"$\ln(k)\ [\ln(\mathrm{Hz})]$")
    fig.suptitle("Cu(001) Adatom Hopping Rate Constant: tfMC vs MD & Literature (PDF Fig. 6)", y=1.01)
    plt.tight_layout()
    plt.show()


def print_table_ii(summary: dict[str, Any]) -> None:
    """Print PDF TABLE II comparison for both Cu EAMs and literature."""
    print("TABLE II Comparison: Activation Barrier Ea (eV) and Frequency Factor nu0 (THz)")
    print(f"{'Source':<36} | {'Ea (eV)':>8} | {'nu0 (THz)':>10}")
    print("-" * 62)
    for key in ("mishin", "zhou"):
        p = summary["potentials"][key]
        print(f"{'This work (' + p['label'] + ', MD)':<36} | {p['md']['Ea']:8.2f} | {p['md']['nu0_thz']:10.1f}")
        print(f"{'This work (' + p['label'] + ', tfMC)':<36} | {p['tfmc']['Ea']:8.2f} | {p['tfmc']['nu0_thz']:10.1f}")
        print(f"{'  static hopping barrier (' + key + ')':<36} | {p['e_hop']:8.2f} | {'-':>10}")
    print("-" * 62)
    for src, ea_ref, nu_ref in TABLE_II_LITERATURE:
        print(f"{src:<36} | {ea_ref:8.2f} | {nu_ref:10.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cu(001) tfMC vs MD diffusion benchmarks.")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 8))
    parser.add_argument("--force", action="store_true", help="Re-run even if results/ exists.")
    args = parser.parse_args()
    summary = run_all(workers=args.workers, force=args.force)
    print()
    print_table_ii(summary)


if __name__ == "__main__":
    main()
