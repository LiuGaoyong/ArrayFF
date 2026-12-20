"""Shared simulation, analysis, and plotting module for the Hybrid GCMC-MD tutorial.

Inspired by Wang et al., "Operando Cluster Catalysis via Coupled Surface-Subsurface
Dynamics", J. Am. Chem. Soc. 2025, 147, 42972-42983 (DOI: 10.1021/jacs.5c15920,
SI Sections 1.3-1.5).

Benchmarks two surface-subsurface catalytic model systems:
  1. System A: Ni(111) + H using built-in ``NiAlH_jea.eam.alloy`` at three sizes
     (64, 400, and 1,936 Ni atoms).
  2. System B: Pd(111) + C + H using ``NequIP-OAM-S-0.1.nequip.pth`` at two sizes
     (36 Pd atoms and paper-scale 400 Pd atoms, p(10x10)x4).

Run once to compute and cache all results under ``results/``:
    python run_gcmc_md.py --workers 8 --force

Both ``GCMC_MD.ipynb`` (English) and ``GCMC_MD_zh.ipynb`` (Chinese) load the
cached results and reuse the plotting helpers below.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

# Prevent BLAS/OpenMP thread oversubscription across worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
from ase import Atom, Atoms, units
from ase.build import fcc111
from ase.constraints import FixAtoms
from ase.md.langevin import Langevin
from ase.optimize import LBFGS

from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.mc import (
    DisplacementMove,
    GrandCanonical,
    InsertDeleteMove,
    thermal_de_broglie,
)
from arrayff.models.eam.eam import EAM

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DEFAULT_NEQUIP_MODEL = (
    Path.home() / ".local" / "nequip-oam-0.1" / "NequIP-OAM-S-0.1.nequip.pth"
)

TEMPERATURE = 373.0  # Reaction temperature from Wang et al. (JACS 2025)
NI_EAM = "NiAlH_jea.eam.alloy"
NI_EAM_SKIN = 1.0

# System A (Ni(111) + H) settings
NI_ISOTHERM_MUS = [-2.95, -2.75, -2.60, -2.45, -2.30, -2.15, -2.00, -1.85]
NI_ISOTHERM_EQUIL = 800
NI_ISOTHERM_STEPS = 1_500
NI_MU_HYBRID = -2.10  # Coupled surface + subsurface regime

NI_SCALES: list[dict[str, Any]] = [
    {"key": "ni_64", "size": (4, 4, 4), "cycles": 6, "gcmc": 600, "md": 1_000},
    {"key": "ni_400", "size": (10, 10, 4), "cycles": 5, "gcmc": 600, "md": 500},
    {"key": "ni_1936", "size": (22, 22, 4), "cycles": 4, "gcmc": 600, "md": 250},
]

# System B (Pd(111) + C + H with NequIP-OAM-S) settings
PD_MU_C = -6.80  # Above unrelaxed surface C (~-7.77 eV) so C adsorbs & incorporates into sub (-8.42 eV)
PD_MU_H = -3.45  # Drives surface H adsorption (-3.80 eV)
PD_SCALES: list[dict[str, Any]] = [
    {"key": "pd_36", "size": (3, 3, 4), "cycles": 5, "gcmc": 200, "md": 600},
    {"key": "pd_400", "size": (10, 10, 4), "cycles": 4, "gcmc": 200, "md": 300},
]


# ---------------------------------------------------------------------------
# Helpers: slab construction, layer analysis, Langevin MD
# ---------------------------------------------------------------------------
def _make_fcc111(symbol: str, size: tuple[int, int, int], a: float, vacuum: float = 10.0) -> tuple[Atoms, np.ndarray, np.ndarray]:
    slab = fcc111(symbol, size=size, a=a, vacuum=vacuum)
    slab.pbc = [True, True, True]
    z_min = float(slab.positions[:, 2].min())
    bottom = slab.positions[:, 2] < z_min + 0.5
    slab.set_constraint(FixAtoms(mask=bottom))
    layer_z = np.sort(np.unique(np.round(slab.positions[:, 2], 2)))
    return slab, np.where(bottom)[0], layer_z


def _run_langevin_md(
    atoms: Atoms,
    potential: Any,
    temperature: float,
    steps: int,
    *,
    dt_fs: float = 1.0,
    friction: float = 0.01,
    seed: int = 0,
) -> Atoms:
    """Run NVT Langevin MD while keeping FixAtoms pinned."""
    work = atoms.copy()
    work.calc = ArrayFFCalculator(potential)
    fixed = np.zeros(len(work), dtype=bool)
    for c in work.constraints:
        if isinstance(c, FixAtoms):
            fixed[c.get_indices()] = True
    rng = np.random.default_rng(seed)
    masses = work.get_masses()[:, None]
    vel = rng.normal(0.0, np.sqrt(units.kB * temperature / masses), size=(len(work), 3))
    vel[fixed] = 0.0
    work.set_velocities(vel)
    dyn = Langevin(
        work,
        timestep=dt_fs * units.fs,
        temperature_K=temperature,
        friction=friction / units.fs,
        fixcm=False,
        rng=np.random.default_rng(seed + 10_000),
    )
    dyn.run(steps)
    return work


def _metal_layer_metrics(
    atoms: Atoms,
    metal_z: int,
    n_per_layer: int,
    d12_clean: float,
    z_top_clean: float,
    cn_cutoff: float,
) -> dict[str, Any]:
    """Compute top-layer spacing expansion, height roughness, and coordination."""
    m_pos = atoms.positions[atoms.numbers == metal_z]
    order = np.argsort(m_pos[:, 2])
    top = m_pos[order[-n_per_layer:]]
    sub = m_pos[order[-2 * n_per_layer : -n_per_layer]]
    d12 = float(top[:, 2].mean() - sub[:, 2].mean())
    d12_pct = 100.0 * (d12 - d12_clean) / d12_clean
    dz = top[:, 2] - z_top_clean

    # Coordination numbers of top-layer metal atoms with all metal atoms (PBC xy)
    cell_xy = atoms.cell.array[:2, :2]
    inv_xy = np.linalg.inv(cell_xy)
    cns = []
    for p in top:
        diff = m_pos - p[None, :]
        frac = diff[:, :2] @ inv_xy
        frac -= np.round(frac)
        diff[:, :2] = frac @ cell_xy
        dist = np.linalg.norm(diff, axis=1)
        cns.append(int(np.sum((dist > 0.1) & (dist < cn_cutoff))))

    return {
        "d12": d12,
        "d12_pct": d12_pct,
        "sigma_z": float(np.std(top[:, 2])),
        "dz_max": float(np.max(dz)),
        "cn_mean": float(np.mean(cns)),
        "top_xy": top[:, :2].copy(),
        "top_dz": dz.copy(),
        "top_cn": np.array(cns, dtype=int),
    }


def _count_surf_sub(atoms: Atoms, z_num: int, z_split: float) -> tuple[int, int]:
    zs = atoms.positions[atoms.numbers == z_num, 2]
    n_surf = int(np.sum(zs > z_split))
    n_sub = int(np.sum(zs <= z_split))
    return n_surf, n_sub


# ---------------------------------------------------------------------------
# System A: Ni(111) + H (NiAlH_jea.eam.alloy)
# ---------------------------------------------------------------------------
def compute_ni_static() -> dict[str, Any]:
    eam = EAM(NI_EAM, skin=NI_EAM_SKIN)
    calc = ArrayFFCalculator(eam)
    slab, fixed_idx, _ = _make_fcc111("Ni", (4, 4, 4), a=3.52, vacuum=10.0)
    slab.calc = calc
    LBFGS(slab, logfile=None).run(fmax=1e-3)  # type: ignore
    e_clean = float(slab.get_potential_energy())
    zs = np.sort(np.unique(np.round(slab.positions[:, 2], 2)))

    top_pos = slab.positions[slab.positions[:, 2] > zs[-1] - 0.2]
    p0 = top_pos[0]
    hollow_xy = top_pos[np.argsort(np.linalg.norm(top_pos - p0, axis=1))[:3]].mean(axis=0)[:2]

    sites = {}
    for name, z_init in [
        ("surface_hollow", zs[-1] + 1.0),
        ("subsurface_1", 0.5 * (zs[-1] + zs[-2])),
        ("subsurface_2", 0.5 * (zs[-2] + zs[-3])),
    ]:
        s = slab.copy()
        s.append(Atom("H", position=(hollow_xy[0], hollow_xy[1], z_init)))
        s.set_constraint(FixAtoms(indices=fixed_idx))
        s.calc = calc
        LBFGS(s, logfile=None).run(fmax=1e-3)  # type: ignore
        sites[name] = {
            "E_bind": float(s.get_potential_energy()) - e_clean,
            "z_final": float(s.positions[-1, 2]),
        }
    return {
        "e_clean_64": e_clean,
        "layer_z": [float(v) for v in zs],
        "d12_clean": float(zs[-1] - zs[-2]),
        "sites": sites,
    }


def _worker_ni_isotherm(task: dict[str, Any]) -> dict[str, Any]:
    mu_h = float(task["mu_h"])
    slab, fixed_idx, zs = _make_fcc111("Ni", (4, 4, 4), a=3.52, vacuum=10.0)
    eam = EAM(NI_EAM, skin=NI_EAM_SKIN)
    slab.calc = ArrayFFCalculator(eam)
    LBFGS(slab, logfile=None).run(fmax=1e-3)  # type: ignore
    zs = np.sort(np.unique(np.round(slab.positions[:, 2], 2)))
    z_bounds = (float(zs[-3] + 0.2), float(zs[-1] + 2.2))
    z_split = float(zs[-1] - 0.1)
    lam_h = thermal_de_broglie(1.00794, TEMPERATURE)

    moves = [
        DisplacementMove(0.15, weight=0.4),
        InsertDeleteMove([1], z_bounds=z_bounds, chemical_potential=mu_h, de_broglie=lam_h, weight=0.6),
    ]
    mc = GrandCanonical(
        slab, eam, TEMPERATURE, mu_h, elements=[1], de_broglie=lam_h, moves=moves, rng=task["seed"]
    )
    res = mc.run(NI_ISOTHERM_STEPS, n_equil=NI_ISOTHERM_EQUIL, record_interval=25, record_atoms=True)
    n_surf = [ _count_surf_sub(f, 1, z_split)[0] for f in res.atoms_history ]
    n_sub = [ _count_surf_sub(f, 1, z_split)[1] for f in res.atoms_history ]
    n_top = 16.0
    return {
        "kind": "ni_iso",
        "mu_h": mu_h,
        "theta_surf": float(np.mean(n_surf) / n_top),
        "theta_surf_std": float(np.std(n_surf) / n_top),
        "theta_sub": float(np.mean(n_sub) / n_top),
        "theta_sub_std": float(np.std(n_sub) / n_top),
        "mean_energy": float(res.mean_energy),
    }


def _worker_ni_scale(task: dict[str, Any]) -> dict[str, Any]:
    key = task["key"]
    size = tuple(task["size"])
    n_cycles = int(task["cycles"])
    gcmc_steps = int(task["gcmc"])
    md_steps = int(task["md"])
    pure_gcmc = bool(task.get("pure_gcmc", False))

    t0 = time.perf_counter()
    slab, fixed_idx, _ = _make_fcc111("Ni", size, a=3.52, vacuum=10.0)
    eam = EAM(NI_EAM, skin=NI_EAM_SKIN)
    # Relax clean slab slightly for baseline d12
    slab.calc = ArrayFFCalculator(eam)
    LBFGS(slab, logfile=None).run(fmax=5e-3)  # type: ignore
    e_clean = float(slab.get_potential_energy())
    n_ni = len(slab)
    n_top = size[0] * size[1]
    pinned_init = slab.positions[fixed_idx].copy()

    m_pos = slab.positions
    order = np.argsort(m_pos[:, 2])
    z_top_clean = float(m_pos[order[-n_top:], 2].mean())
    z_sub_clean = float(m_pos[order[-2 * n_top : -n_top], 2].mean())
    z_sub2_clean = float(m_pos[order[-3 * n_top : -2 * n_top], 2].mean())
    d12_clean = z_top_clean - z_sub_clean
    z_bounds = (z_sub2_clean + 0.2, z_top_clean + 2.2)
    z_split = z_top_clean - 0.1
    lam_h = thermal_de_broglie(1.00794, TEMPERATURE)

    current = slab.copy()
    history = []
    for cyc in range(1, n_cycles + 1):
        moves = [
            DisplacementMove(0.15, weight=0.4),
            InsertDeleteMove(
                [1],
                z_bounds=z_bounds,
                chemical_potential=NI_MU_HYBRID,
                de_broglie=lam_h,
                weight=0.6,
            ),
        ]
        mc = GrandCanonical(
            current,
            eam,
            TEMPERATURE,
            NI_MU_HYBRID,
            elements=[1],
            de_broglie=lam_h,
            moves=moves,
            rng=task["seed"] + 31 * cyc,
        )
        res = mc.run(gcmc_steps)
        current = res.current_atoms
        if not pure_gcmc and md_steps > 0:
            current = _run_langevin_md(
                current, eam, TEMPERATURE, md_steps, dt_fs=1.0, seed=task["seed"] + 100 * cyc
            )
        e_now = float(eam.energy(current))
        ns, nsub = _count_surf_sub(current, 1, z_split)
        metrics = _metal_layer_metrics(current, 28, n_top, d12_clean, z_top_clean, cn_cutoff=2.85)
        history.append({
            "cycle": cyc,
            "n_surf": ns,
            "n_sub": nsub,
            "theta_surf": ns / n_top,
            "theta_sub": nsub / n_top,
            "energy": e_now,
            "dE_per_ni": (e_now - e_clean) / n_ni,
            "d12_pct": metrics["d12_pct"],
            "sigma_z": metrics["sigma_z"],
            "cn_mean": metrics["cn_mean"],
        })

    # Verify substrate integrity
    assert int(np.sum(current.numbers == 28)) == n_ni
    max_fixed_disp = float(np.max(np.abs(current.positions[fixed_idx] - pinned_init)))
    assert max_fixed_disp == 0.0, f"Fixed bottom Ni moved by {max_fixed_disp} A!"

    h_z = current.positions[current.numbers == 1, 2] - z_top_clean
    return {
        "kind": "ni_scale",
        "key": key,
        "pure_gcmc": pure_gcmc,
        "n_ni": n_ni,
        "n_top": n_top,
        "cycles": n_cycles,
        "gcmc_per_cycle": gcmc_steps,
        "md_per_cycle": 0 if pure_gcmc else md_steps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "max_fixed_disp": max_fixed_disp,
        "history": history,
        "h_z_rel": h_z,
    }


# ---------------------------------------------------------------------------
# System B: Pd(111) + C + H (NequIP-OAM-S)
# ---------------------------------------------------------------------------
def _load_nequip(model_path: Path) -> Any:
    warnings.filterwarnings("ignore", category=FutureWarning)
    from arrayff.models.external.nequip import NequIP

    return NequIP(model_path.as_posix())


def run_pd_nequip_benchmarks(model_path: Path) -> dict[str, Any]:
    """Run static Table S1 check + 36-atom and 400-atom Pd(111)+C+H Hybrid GCMC-MD."""
    pot = _load_nequip(model_path)
    calc = ArrayFFCalculator(pot)

    # B0: Static adsorption energies on p(3x3)x4 Pd(111) vs paper Table S1
    print("  [Pd] Computing static C & H binding energies on p(3x3) Pd(111)...", flush=True)
    slab3, fixed3, _ = _make_fcc111("Pd", (3, 3, 4), a=3.91, vacuum=10.0)
    slab3.calc = calc
    LBFGS(slab3, logfile=None).run(fmax=0.02)  # type: ignore
    e_clean3 = float(slab3.get_potential_energy())
    zs3 = np.sort(np.unique(np.round(slab3.positions[:, 2], 2)))
    top3 = slab3.positions[slab3.positions[:, 2] > zs3[-1] - 0.2]
    hollow3 = top3[np.argsort(np.linalg.norm(top3 - top3[0], axis=1))[:3]].mean(axis=0)[:2]

    pd_static: dict[str, Any] = {"e_clean_36": e_clean3, "sites": {}}
    for sym, name, z_init in [
        ("C", "surface_C", zs3[-1] + 1.2),
        ("C", "subsurface_C", 0.5 * (zs3[-1] + zs3[-2])),
        ("H", "surface_H", zs3[-1] + 1.0),
        ("H", "subsurface_H", 0.5 * (zs3[-1] + zs3[-2])),
    ]:
        s = slab3.copy()
        s.append(Atom(sym, position=(hollow3[0], hollow3[1], z_init)))
        s.set_constraint(FixAtoms(indices=fixed3))
        s.calc = calc
        LBFGS(s, logfile=None).run(fmax=0.02)  # type: ignore
        pd_static["sites"][name] = {
            "E_bind": float(s.get_potential_energy()) - e_clean3,
            "z_final": float(s.positions[-1, 2]),
        }
    print(
        f"  [Pd] Static: sub_C={pd_static['sites']['subsurface_C']['E_bind']:.3f} eV, "
        f"surf_C={pd_static['sites']['surface_C']['E_bind']:.3f} eV "
        f"(dE={pd_static['sites']['subsurface_C']['E_bind'] - pd_static['sites']['surface_C']['E_bind']:+.3f} eV vs paper DFT -0.60 eV)",
        flush=True,
    )

    # Clean p(3x3) MD baseline (for comparison with C+H covered surface, cf. Fig. S16)
    d12_clean3 = float(zs3[-1] - zs3[-2])
    clean_md = _run_langevin_md(slab3, pot, TEMPERATURE, 1_000, dt_fs=1.0, seed=9001)
    clean_metrics3 = _metal_layer_metrics(clean_md, 46, 9, d12_clean3, float(zs3[-1]), cn_cutoff=3.15)
    pd_static["clean_md_36"] = {
        "sigma_z": clean_metrics3["sigma_z"],
        "dz_max": clean_metrics3["dz_max"],
        "d12_pct": clean_metrics3["d12_pct"],
        "cn_mean": clean_metrics3["cn_mean"],
    }

    lam_c = thermal_de_broglie(12.011, TEMPERATURE)
    lam_h = thermal_de_broglie(1.00794, TEMPERATURE)

    scales_out: dict[str, Any] = {}
    npz_out: dict[str, dict[str, np.ndarray]] = {}

    for s_idx, cfg in enumerate(PD_SCALES):
        key = cfg["key"]
        size = tuple(cfg["size"])
        n_cycles = int(cfg["cycles"])
        gcmc_steps = int(cfg["gcmc"])
        md_steps = int(cfg["md"])
        t0 = time.perf_counter()

        slab, fixed_idx, _ = _make_fcc111("Pd", size, a=3.91, vacuum=10.0)
        n_pd = len(slab)
        n_top = size[0] * size[1]
        if size == (3, 3, 4):
            slab = slab3.copy()
        else:
            # Brief relaxation of clean 400-atom slab
            slab.calc = calc
            LBFGS(slab, logfile=None).run(fmax=0.05, steps=15)  # type: ignore
        e_clean = float(pot.energy(slab))
        pinned_init = slab.positions[fixed_idx].copy()

        m_pos = slab.positions
        order = np.argsort(m_pos[:, 2])
        z_top_clean = float(m_pos[order[-n_top:], 2].mean())
        z_sub_clean = float(m_pos[order[-2 * n_top : -n_top], 2].mean())
        d12_clean = z_top_clean - z_sub_clean
        z_bounds = (z_sub_clean + 0.3, z_top_clean + 2.2)
        z_split = z_top_clean - 0.15

        current = slab.copy()
        history = []
        print(
            f"  [Pd] Running {key} ({n_pd} Pd atoms): {n_cycles} cycles "
            f"({gcmc_steps} GCMC + {md_steps} MD steps/cycle)...",
            flush=True,
        )
        for cyc in range(1, n_cycles + 1):
            moves = [
                DisplacementMove(0.15, weight=0.4),
                InsertDeleteMove(
                    [6], z_bounds=z_bounds, chemical_potential=PD_MU_C, de_broglie=lam_c, weight=0.3
                ),
                InsertDeleteMove(
                    [1], z_bounds=z_bounds, chemical_potential=PD_MU_H, de_broglie=lam_h, weight=0.3
                ),
            ]
            mc = GrandCanonical(
                current,
                pot,
                TEMPERATURE,
                PD_MU_H,
                elements=[1],
                de_broglie=lam_h,
                moves=moves,
                rng=2000 + 500 * s_idx + 17 * cyc,
            )
            res = mc.run(gcmc_steps)
            current = _run_langevin_md(
                res.current_atoms,
                pot,
                TEMPERATURE,
                md_steps,
                dt_fs=1.0,
                seed=3000 + 500 * s_idx + 17 * cyc,
            )
            e_now = float(pot.energy(current))
            nc_surf, nc_sub = _count_surf_sub(current, 6, z_split)
            nh_surf, nh_sub = _count_surf_sub(current, 1, z_split)
            metrics = _metal_layer_metrics(current, 46, n_top, d12_clean, z_top_clean, cn_cutoff=3.15)
            history.append({
                "cycle": cyc,
                "n_c_surf": nc_surf,
                "n_c_sub": nc_sub,
                "n_h_surf": nh_surf,
                "n_h_sub": nh_sub,
                "energy": e_now,
                "d12_pct": metrics["d12_pct"],
                "sigma_z": metrics["sigma_z"],
                "dz_max": metrics["dz_max"],
                "cn_mean": metrics["cn_mean"],
            })
            print(
                f"    {key} cycle {cyc}/{n_cycles}: C(surf={nc_surf}, sub={nc_sub}), "
                f"H(surf={nh_surf}, sub={nh_sub}), d12={metrics['d12_pct']:+.2f}%, "
                f"sigma_z={metrics['sigma_z']:.3f} A, dz_max={metrics['dz_max']:+.3f} A",
                flush=True,
            )

        assert int(np.sum(current.numbers == 46)) == n_pd
        max_fixed_disp = float(np.max(np.abs(current.positions[fixed_idx] - pinned_init)))
        assert max_fixed_disp == 0.0, f"Fixed bottom Pd moved by {max_fixed_disp} A!"

        final_metrics = _metal_layer_metrics(current, 46, n_top, d12_clean, z_top_clean, cn_cutoff=3.15)
        scales_out[key] = {
            "n_pd": n_pd,
            "n_top": n_top,
            "cycles": n_cycles,
            "gcmc_per_cycle": gcmc_steps,
            "md_per_cycle": md_steps,
            "wall_s": round(time.perf_counter() - t0, 1),
            "max_fixed_disp": max_fixed_disp,
            "history": history,
        }
        npz_out[key] = {
            "top_xy": final_metrics["top_xy"],
            "top_dz": final_metrics["top_dz"],
            "top_cn": final_metrics["top_cn"],
            "c_z_rel": current.positions[current.numbers == 6, 2] - z_top_clean,
            "h_z_rel": current.positions[current.numbers == 1, 2] - z_top_clean,
        }

    return {"static": pd_static, "scales": scales_out, "npz": npz_out}


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_all(
    *,
    workers: int | None = None,
    force: bool = False,
    nequip_model: Path | None = DEFAULT_NEQUIP_MODEL,
    skip_nequip: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    summary_path = results_dir / "summary.json"
    if summary_path.exists() and not force:
        return load_results(results_dir)["summary"]

    results_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers or min(os.cpu_count() or 4, 8)
    t_start = time.perf_counter()

    print("Step 1/3: Computing Ni(111)+H static binding energies...", flush=True)
    ni_static = compute_ni_static()
    for name, info in ni_static["sites"].items():
        print(f"  Ni(111) {name:16s}: E_bind={info['E_bind']:.4f} eV, z={info['z_final']:.3f} A", flush=True)

    print(f"Step 2/3: Running Ni(111)+H isotherm (8 mu) & 3 scales (64/400/1936) on {n_workers} workers...", flush=True)
    iso_tasks = [{"mu_h": mu, "seed": 100 + i} for i, mu in enumerate(NI_ISOTHERM_MUS)]
    scale_tasks = [
        {**cfg, "seed": 500 + 100 * i, "pure_gcmc": False}
        for i, cfg in enumerate(NI_SCALES)
    ] + [
        {**NI_SCALES[0], "key": "ni_64_pure_gcmc", "seed": 900, "pure_gcmc": True}
    ]

    ni_isotherm: list[dict[str, Any]] = []
    ni_scales_out: dict[str, Any] = {}
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_worker_ni_isotherm, t) for t in iso_tasks] + [
            pool.submit(_worker_ni_scale, t) for t in scale_tasks
        ]
        for fut in cf.as_completed(futs):
            res = fut.result()
            if res["kind"] == "ni_iso":
                ni_isotherm.append({k: v for k, v in res.items() if k != "kind"})
            else:
                k = res["key"]
                np.savez_compressed(results_dir / f"{k}.npz", h_z_rel=res["h_z_rel"])
                meta = {m: v for m, v in res.items() if m not in ("kind", "h_z_rel")}
                ni_scales_out[k] = meta
                last = meta["history"][-1]
                print(
                    f"  [Ni] {k:16s} ({meta['n_ni']:4d} Ni): "
                    f"theta_surf={last['theta_surf']:.2f} ML, theta_sub={last['theta_sub']:.2f} ML, "
                    f"d12={last['d12_pct']:+.2f}%, fixed_disp={meta['max_fixed_disp']:.1e} A ({meta['wall_s']}s)",
                    flush=True,
                )
    ni_isotherm.sort(key=lambda r: r["mu_h"])

    pd_summary: dict[str, Any] | None = None
    if not skip_nequip and nequip_model is not None and Path(nequip_model).exists():
        print(f"Step 3/3: Running Pd(111)+C+H (36 & 400 Pd atoms) with {Path(nequip_model).name}...", flush=True)
        pd_res = run_pd_nequip_benchmarks(Path(nequip_model))
        for k, arrays in pd_res["npz"].items():
            np.savez_compressed(results_dir / f"{k}.npz", **arrays)
        pd_summary = {
            "model": Path(nequip_model).name,
            "mu_c": PD_MU_C,
            "mu_h": PD_MU_H,
            "static": pd_res["static"],
            "scales": pd_res["scales"],
        }
    else:
        print("Step 3/3: Skipped NequIP-OAM-S (model not found or --skip-nequip set).", flush=True)

    summary = {
        "temperature_K": TEMPERATURE,
        "ni_eam": {
            "potential": NI_EAM,
            "mu_h_hybrid": NI_MU_HYBRID,
            "static": ni_static,
            "isotherm": ni_isotherm,
            "scales": ni_scales_out,
        },
        "pd_nequip": pd_summary,
        "wall_time_s": round(time.perf_counter() - t_start, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved all GCMC-MD results to {results_dir} in {summary['wall_time_s']} s.", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Shared loading & visualization helpers for EN & ZH notebooks
# ---------------------------------------------------------------------------
def load_results(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        run_all(results_dir=results_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    npz_data: dict[str, dict[str, np.ndarray]] = {}
    for p in sorted(results_dir.glob("*.npz")):
        npz = np.load(p)
        npz_data[p.stem] = {k: npz[k] for k in npz.files}
    return {"summary": summary, "npz": npz_data}


def plot_ni_isotherm(summary: dict[str, Any]) -> None:
    iso = summary["ni_eam"]["isotherm"]
    mus = np.array([r["mu_h"] for r in iso])
    th_s = np.array([r["theta_surf"] for r in iso])
    th_sub = np.array([r["theta_sub"] for r in iso])
    st = summary["ni_eam"]["static"]["sites"]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(mus, th_s, "o-", lw=2.0, label=r"Surface H coverage $\theta_{\mathrm{surf}}$")
    ax.plot(mus, th_sub, "s-", lw=2.0, label=r"Subsurface H coverage $\theta_{\mathrm{sub}}$")
    ax.plot(mus, th_s + th_sub, "^--", lw=1.6, color="0.35", label=r"Total H ($\theta_{\mathrm{surf}}+\theta_{\mathrm{sub}}$)")
    ax.axvline(st["surface_hollow"]["E_bind"], color="C0", ls=":", alpha=0.7, label=f"Static $E_{{bind}}$(surf) = {st['surface_hollow']['E_bind']:.2f} eV")
    ax.axvline(st["subsurface_1"]["E_bind"], color="C1", ls=":", alpha=0.7, label=f"Static $E_{{bind}}$(sub1) = {st['subsurface_1']['E_bind']:.2f} eV")
    ax.set_xlabel(r"Hydrogen chemical potential $\mu_{\mathrm{H}}$ (eV)")
    ax.set_ylabel("Coverage (ML)")
    ax.set_title(f"Ni(111) + H Surface & Subsurface Adsorption Isotherm (T = {summary['temperature_K']:.0f} K)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.show()


def plot_ni_multiscale(data: dict[str, Any]) -> None:
    scales = data["summary"]["ni_eam"]["scales"]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))
    labels = [
        ("ni_64", "64 Ni (Hybrid)", "C0", "o-"),
        ("ni_400", "400 Ni (Hybrid)", "C1", "s-"),
        ("ni_1936", "1936 Ni (Hybrid)", "C2", "^-"),
        ("ni_64_pure_gcmc", "64 Ni (Pure GCMC)", "0.45", "x--"),
    ]
    for key, lbl, col, fmt in labels:
        if key not in scales:
            continue
        hist = scales[key]["history"]
        cyc = [h["cycle"] for h in hist]
        axes[0].plot(cyc, [h["theta_surf"] for h in hist], fmt, color=col, lw=1.8, label=f"{lbl} surf")
        axes[0].plot(cyc, [h["theta_sub"] for h in hist], fmt[0] + ":", color=col, lw=1.4, alpha=0.8)
        axes[1].plot(cyc, [h["d12_pct"] for h in hist], fmt, color=col, lw=1.8, label=lbl)

    axes[0].set_xlabel("Hybrid GCMC-MD Cycle")
    axes[0].set_ylabel("H Coverage (ML)")
    axes[0].set_title("Surface (solid) & Subsurface (dotted) H")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    axes[1].set_xlabel("Hybrid GCMC-MD Cycle")
    axes[1].set_ylabel(r"Top-layer spacing expansion $\Delta d_{12}$ (%)")
    axes[1].set_title("H-Induced Surface Layer Expansion")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0)

    # Vertical H density profile rho_H(z) for 400 and 1936 Ni
    for key, lbl, col in [("ni_400", "400 Ni", "C1"), ("ni_1936", "1936 Ni", "C2")]:
        if key in data["npz"] and len(data["npz"][key]["h_z_rel"]) > 0:
            axes[2].hist(
                data["npz"][key]["h_z_rel"], bins=30, range=(-3.5, 2.0),
                density=True, alpha=0.5, color=col, label=lbl,
            )
    axes[2].axvline(0.0, color="k", ls="--", lw=1.2, label="Top Ni layer (z=0)")
    axes[2].set_xlabel(r"$z_{\mathrm{H}} - z_{\mathrm{top,Ni}}$ ($\mathrm{\AA}$)")
    axes[2].set_ylabel("Probability density")
    axes[2].set_title("Vertical H Distribution (Subsurface vs Surface)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.0)

    plt.tight_layout()
    plt.show()


def plot_pd_nequip(data: dict[str, Any]) -> None:
    pd_info = data["summary"].get("pd_nequip")
    if not pd_info:
        print("NequIP-OAM-S results not available.")
        return
    scales = pd_info["scales"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel 1: Cycle evolution of C & H counts normalized by N_top
    for key, lbl, col in [("pd_36", "36 Pd p(3x3)", "C0"), ("pd_400", "400 Pd p(10x10)", "C3")]:
        if key not in scales:
            continue
        hist = scales[key]["history"]
        n_top = scales[key]["n_top"]
        cyc = [h["cycle"] for h in hist]
        axes[0].plot(cyc, [h["n_c_sub"] / n_top for h in hist], "s-", color=col, lw=2.0, label=f"{lbl} sub-C")
        axes[0].plot(cyc, [h["n_h_surf"] / n_top for h in hist], "o--", color=col, lw=1.6, label=f"{lbl} surf-H")
    axes[0].set_xlabel("Hybrid GCMC-MD Cycle")
    axes[0].set_ylabel("Coverage (ML)")
    axes[0].set_title("Pd(111) Subsurface C & Surface H Evolution")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    # Panel 2: Spatial height displacement map Delta z(x, y) of 100 top Pd atoms (p(10x10))
    if "pd_400" in data["npz"]:
        xy = data["npz"]["pd_400"]["top_xy"]
        dz = data["npz"]["pd_400"]["top_dz"]
        sc = axes[1].scatter(xy[:, 0], xy[:, 1], c=dz, cmap="coolwarm", s=55, edgecolors="k", lw=0.4)
        cbar = plt.colorbar(sc, ax=axes[1])
        cbar.set_label(r"$\Delta z(\mathrm{Pd}_{\mathrm{top}})$ ($\mathrm{\AA}$)")
        axes[1].set_xlabel(r"x ($\mathrm{\AA}$)")
        axes[1].set_ylabel(r"y ($\mathrm{\AA}$)")
        axes[1].set_title("p(10x10) Top-Layer Pd Vertical Displacement")
        axes[1].set_aspect("equal", adjustable="datalim")
        axes[1].grid(True, alpha=0.25)

        # Panel 3: Coordination number histogram of 100 top Pd atoms (cf. Fig. S13)
        cns = data["npz"]["pd_400"]["top_cn"]
        bins = np.arange(int(cns.min()) - 0.5, int(cns.max()) + 1.5, 1.0)
        axes[2].hist(cns, bins=bins, color="C3", alpha=0.75, edgecolor="k")
        axes[2].axvline(9.0, color="k", ls="--", lw=1.2, label="Pristine Pd(111) CN = 9")
        axes[2].set_xlabel(r"Pd-Pd Coordination Number CN($\mathrm{Pd}_{\mathrm{top}}$)")
        axes[2].set_ylabel("Atom Count")
        axes[2].set_title("p(10x10) Top-Layer Pd Coordination (cf. Fig. S13)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.show()


def print_summary_tables(summary: dict[str, Any]) -> None:
    print("=== System A: Ni(111) + H Multi-Scale Hybrid GCMC-MD Summary (T=373 K) ===")
    print(f"{'Run':<18} | {'N_Ni':>5} | {'theta_surf':>10} | {'theta_sub':>9} | {'d12 (%)':>8} | {'wall (s)':>8}")
    print("-" * 72)
    for key in ("ni_64", "ni_400", "ni_1936", "ni_64_pure_gcmc"):
        if key not in summary["ni_eam"]["scales"]:
            continue
        sc = summary["ni_eam"]["scales"][key]
        last = sc["history"][-1]
        print(
            f"{key:<18} | {sc['n_ni']:5d} | {last['theta_surf']:10.3f} | "
            f"{last['theta_sub']:9.3f} | {last['d12_pct']:+8.2f} | {sc['wall_s']:8.1f}"
        )

    pd_info = summary.get("pd_nequip")
    if pd_info:
        print("\n=== System B: Pd(111) + C + H (NequIP-OAM-S, T=373 K) ===")
        st = pd_info["static"]["sites"]
        print(
            f"Static E_bind: surf_C={st['surface_C']['E_bind']:.3f} eV, "
            f"sub_C={st['subsurface_C']['E_bind']:.3f} eV "
            f"(dE={st['subsurface_C']['E_bind'] - st['surface_C']['E_bind']:+.3f} eV vs paper DFT -0.60 eV)"
        )
        cm = pd_info["static"]["clean_md_36"]
        print(
            f"Clean Pd(111) 36-atom MD baseline: sigma_z={cm['sigma_z']:.3f} A, "
            f"dz_max={cm['dz_max']:+.3f} A, CN={cm['cn_mean']:.2f}"
        )
        print(
            f"{'Run':<10} | {'N_Pd':>4} | {'C(surf/sub)':>11} | {'H(surf/sub)':>11} | "
            f"{'d12 (%)':>8} | {'sigma_z':>7} | {'dz_max':>7} | {'wall(s)':>7}"
        )
        print("-" * 82)
        for key in ("pd_36", "pd_400"):
            if key not in pd_info["scales"]:
                continue
            sc = pd_info["scales"][key]
            last = sc["history"][-1]
            print(
                f"{key:<10} | {sc['n_pd']:4d} | "
                f"{last['n_c_surf']:4d}/{last['n_c_sub']:<6d} | "
                f"{last['n_h_surf']:4d}/{last['n_h_sub']:<6d} | "
                f"{last['d12_pct']:+8.2f} | {last['sigma_z']:7.3f} | "
                f"{last['dz_max']:+7.3f} | {sc['wall_s']:7.1f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid GCMC-MD benchmarks (Ni-H EAM + Pd-C-H NequIP).")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 8))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--nequip-model", type=Path, default=DEFAULT_NEQUIP_MODEL)
    parser.add_argument("--skip-nequip", action="store_true")
    args = parser.parse_args()
    summary = run_all(
        workers=args.workers,
        force=args.force,
        nequip_model=args.nequip_model,
        skip_nequip=args.skip_nequip,
    )
    print()
    print_summary_tables(summary)


if __name__ == "__main__":
    main()
