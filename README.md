# ArrayFF

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/arrayff.svg)](https://anaconda.org/conda-forge/arrayff)
[![PyPI version](https://img.shields.io/pypi/v/arrayff)](https://pypi.org/project/arrayff/)
[![PyPI Downloads](https://static.pepy.tech/badge/arrayff)](https://pepy.tech/projects/arrayff)
[![Docs](https://img.shields.io/badge/docs-EN%20%7C%20%E4%B8%AD%E6%96%87-blue)](https://liugaoyong.github.io/ArrayFF/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](src/LICENSE)

**Multi-backend differentiable interatomic force fields (NumPy, PyTorch, JAX),
ASE-native Monte Carlo sampling, geometry/transition-state optimization, and
high-throughput single-node to multi-node Slurm HPC parallelism.**

> **Documentation:** [English Docs](https://liugaoyong.github.io/ArrayFF/) · [简体中文文档](https://liugaoyong.github.io/ArrayFF/zh/) · [Changelog](CHANGELOG.md) · [Tutorials](tutorial/README.md)

ArrayFF is a pure-Python drop-in alternative to the LAMMPS potential
engine—reading standard LAMMPS parameter files directly—while providing
end-to-end differentiable **potential training** (`TorchModel` and
`arrayff train`), **additive potential composition** (`CompositePotential`,
e.g. `"lj+qeq"`, `"reaxff+d3"`, `"uf3+qeq+lj"`), **ASE-native Monte Carlo**
(`arrayff.mc`), **mixed-PBC neighbor geometry & optimization helpers**
(`arrayff.neighbors`, `arrayff.optimize`), and a **unified parallel engine**
(`arrayff.parallel`) scaling from laptops to RDMA Slurm HPC clusters.

Kernels are written once against a minimal array dispatch layer (`arrayff.core.do`):
NumPy (and optional `autograd`) run on a flat built-in dispatcher, while PyTorch
and JAX dispatch through [`autoray`](https://github.com/jcmgray/autoray).
Structural I/O uses `ase.Atoms` throughout.

## Contents

- [Install](#install)
- [Quick Start](#quick-start)
- [Models & Backend Support](#models--backend-support)
- [Monte Carlo (`arrayff.mc`)](#monte-carlo-arrayffmc)
- [Training, Export & CLI](#training-export--cli)
- [Optimization & Mixed-PBC Geometry](#optimization--mixed-pbc-geometry)
- [Parallel Execution & Slurm HPC Scaling](#parallel-execution--slurm-hpc-scaling)
- [Performance Highlights](#performance-highlights)
- [Tutorials](#tutorials)
- [Limitations](#limitations)
- [Tests & Package Layout](#tests--package-layout)

## Install

ArrayFF requires **Python >= 3.12**. Hard dependencies are `numpy`,
`scipy>=1.6`, `ase>=3.23`, `joblib>=1.3`, and `threadpoolctl>=3.2`.

```bash
# Standard user installation
pip install arrayff                  # or: uv add arrayff
conda install -c conda-forge arrayff # or: pixi add arrayff

# Add optional backends / extras as needed
pip install "arrayff[torch,jax]"     # PyTorch training + JAX+JIT inference
pip install "arrayff[builders]"      # vesin / matscipy / pymatgen / sklearn neighbors
pip install "arrayff[mpi,dask-mpi]"  # Multi-node Slurm HPC RDMA & Dask-MPI
```

From source (editable developer environment):

```bash
git clone https://github.com/LiuGaoyong/ArrayFF.git
cd ArrayFF
uv sync
```

<details>
<summary>All optional extras (from <code>pyproject.toml</code>)</summary>

| Extra | Purpose |
| --- | --- |
| `autograd` | NumPy automatic differentiation (`method="autodiff"`) |
| `autoray` | Array dispatch layer (pulled in automatically by `torch` / `jax`) |
| `torch` | PyTorch backend, GPU/MPS, `TorchModel`, and `arrayff train` |
| `jax` | JAX + `jax.jit` compiled high-throughput inference |
| `sklearn` | `scikit-learn` neighbor builder |
| `builders` | Fast neighbor builders (`vesin`, `matscipy`, `pymatgen`, `scikit-learn`) |
| `uf3`, `reaxff` | NumPy `method="autodiff"` stack (`autograd`, `autoray`) for UF3 / ReaxFF |
| `nequip` | External compiled `.nequip.pth` & `NequIPTorch` adapter |
| `deepmd` | External DeePMD-kit (`.pb`/`.pth`/`.pt2`) MLIP adapter (`DeepMD` / `DeepMDTorch`) |
| `yaml` | YAML config support for `arrayff train` |
| `parallel` | Backward-compatible alias (`joblib` + `threadpoolctl` are now hard deps) |
| `ray` | `RayExecutor` & `RayWorkerPool` (multi-node / multi-GPU actors) |
| `dask` | `DaskExecutor` & `DaskWorkerPool` |
| `dask-mpi` | Multi-node Slurm HPC `DaskMPISession` (`dask-mpi`, `mpi4py`) |
| `mpi` | Native RDMA `MPIWorkerPool` & `MPISession` (`mpi4py`) |
| `docs` | Bilingual MkDocs Material documentation toolchain |

</details>

Missing optional dependencies raise `MissingBackendError` with the exact install
command. See the full [Installation Guide](https://liugaoyong.github.io/ArrayFF/getting-started/installation/).

## Quick Start

```python
from ase.build import bulk
from arrayff import ArrayFFCalculator, build_potential

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# backend="auto" selects JAX+JIT > PyTorch+JIT > eager NumPy
calc = build_potential("emt")
energy, forces = calc.energy_and_forces(atoms)
energies = calc.energies(atoms)  # per-atom energies; sum == energy

# Drop-in ASE Calculator
atoms.calc = ArrayFFCalculator("emt")
energy = atoms.get_potential_energy()
per_atom = atoms.calc.get_property("energies", atoms)

# Additive composites via spec strings or '+'
atoms.calc = ArrayFFCalculator(
    "lj+qeq",
    lj={"sigma": 3.405, "epsilon": 0.01032, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    backend="numpy",
)
```

- **Batched evaluation**: `EMT().evaluate_batch([atoms_a, atoms_b], properties=("energy", "forces", "stress"))`
  returns `energy (B,)`, `forces (N, 3)`, and `stress (B, 3, 3)`.
- **Explicit backends & derivatives**: pass `backend="numpy" | "torch" | "jax" | "autograd"`,
  `jit=True | False`, `dtype=`, `device=`, and `method="auto" | "analytic" | "autodiff" | "finite-difference"`.
  Requesting `device="cuda"` or `"mps"` routes `backend="auto"` to PyTorch.
- **Neighbor tables**: `builder="auto"` uses `vesin` when installed (including
  mixed-PBC 2D slabs / 1D wires via orthogonal vacuum padding) and falls back to
  `scipy.spatial.KDTree`. Verlet caching (`skin=0.5` Å) reuses tables while all
  minimum-image displacements stay within `skin / 2`; additive composites share
  one short-range table at the largest cutoff.

## Models & Backend Support

ArrayFF ships **29 registered potential specs** (27 with trainable `*Torch`
modules, plus `table`/`tabulated` and `hybrid`), `CommitteePotential` (ensemble
uncertainty), `ExternalASEPotential`
(wrapping any external ASE `Calculator`), `CompositePotential`, and **143
bundled parameter files across 11 families** under `arrayff.data`
(`resolve_potential`, `list_potentials`) plus **18 curated foundation MLIP
entries** via `arrayff.data.remote` (`fetch_potential`, `arrayff fetch`). Every built-in model and `*Torch`
wrapper supports `element_map` (including non-chemical LAMMPS labels such as
`"Si1"` or `"C_g"`).

| Category | Spec (`aliases`) | Class / Torch Module | Analytic F/σ | Per-Atom E | Batched | Highlights & Validation Reference |
| --- | --- | --- | :---: | :---: | :---: | --- |
| Pairwise | `lj` (`lennard-jones`), `lj93`, `mie`, `power_repulsion`, `morse`, `buck` (`buckingham`), `zbl`, `table` (`tabulated`) | `LennardJones`, `LJ93`, `Mie`, `PowerRepulsion`, `Morse`, `Buckingham`, `ZBL` (`*Torch`), `TabulatedPair` | yes | yes | yes | OpenKIM 118-element shifted LJ, generalized `(m, n)` Mie, soft-core `PowerRepulsion` clash screening, pair tables, smooth switch, pair-scoped `ZBL(pairs=...)`, LAMMPS `pair_style table` (`LINEAR`/`SPLINE`, `R`/`RSQ`); matches LAMMPS ($<10^{-13}$ eV/atom) |
| Embedded Atom | `emt`, `eam` (`eam_fs`, `eam/fs`), `adp` | `EMT`, `EAM`, `ADP` (`*Torch`) | yes | yes | yes | ASE-exact EMT; `setfl` & Finnis-Sinclair `eam/fs` not-a-knot splines; dipole/quadrupole `.adp` |
| Bond-Order & Angular | `sw` (`stillinger-weber`), `tersoff` (`tersoff_mod`, `tersoff_zbl`), `vashishta`, `meam` | `StillingerWeber`, `Tersoff`, `Vashishta`, `MEAM` (`*Torch`) | yes | yes | yes | Multi-element `.sw`; `.tersoff` / `.tersoff.mod` / `.tersoff.modc` / `.tersoff.zbl` (Devanathan-1998 ZBL, $<10^{-14}$ eV/atom); `.vashishta`; 1NN & 2NN MEAM (`fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12`, `nn2=1`, `ialloy`, `delta(i,j)`, `zbl`, `erose_form=0\|1\|2`) |
| 2D Interlayer | `kc` (`kolmogorov-crespi`), `ilp` | `KolmogorovCrespi`, `ILP` (`*Torch`) | yes | yes | no | LAMMPS `.KC`/`.KC-full` & `.ILP` (`ilp/graphene/hbn` & tri-layer `ilp/tmd` `MoS2.ILP`/`TMD.ILP`), automatic layer/sublayer detection, closed-form local normal backpropagation |
| Basis & MLIP | `snap`, `uf2`, `uf3`, `nequip`, `deepmd` | `SNAP`, `UF2`, `UF3`, `NequIP`, `DeepMD` (`*Torch`) | yes | yes | yes | Linear/quadratic/multi-chem (`chemflag=1`) SNAP & cubic B-spline UF2/UF3 with closed-form `ridge_fit`; optional PyTorch `NequIP` (`.nequip.pth` / `NequIPGNNModel`) & `DeepMD` (`arrayff[deepmd]`) |
| Hybrid Loader | `hybrid` | `load_lammps_hybrid` (`CompositePotential`) | per-part | per-part | no | Loads LAMMPS `pair_style hybrid/overlay` scripts (combining `zbl`, `snap`, `table`, etc., incl. bundled `W_2940_2017_2_He_JW2013.snap`) |
| Reactive | `reaxff` | `ReaxFF` (`ReaxFFTorch`) | yes | no | no | Full 14-term LAMMPS `ffield` parity ($<10^{-14}$ eV/atom), `solver_method="auto"` (CSR-CG at $N \ge 1536$), `charge_response="frozen" \| "relaxed"`, 19 bundled `ffield`s |
| Dispersion | `dftd3` (`d3`) | `DFTD3` (`DFTD3Torch`) | yes | yes | yes | Grimme two-body DFT-D3 with `bj`/`bjm`/`zero`/`zerom` damping, 9 built-in presets (`pbe`, `rpbe`, `b3lyp`, `pbe0`) or custom parameters, 94-element table (`Z=1–94`), CN chain-rule analytic forces/stress |
| Electrostatics | `coul` (`coulomb`), `qeq`, `eem`, `pqeq` | `Coulomb`, `QEq`, `EEM`, `PQEq` (`*Torch`) | yes | `dsf`/`wolf` | `dsf`/`wolf` | Direct, Ewald, Smooth PME ($O(N \log N)$), Wolf/DSF; `QEq`/`EEM` default `solver_method="auto"` (dense Cholesky $<512$, PME + MINRES $\ge 512$); `PQEq` with 103-element `preset="universal"` (H–Lr, Naserifar 2017) & envelope-theorem analytic forces/stress |

- **Multi-backend & `jit=True`**: All 26 native potentials run on NumPy, PyTorch,
  and JAX (`NequIP` runs on PyTorch; `DeepMD` wraps DeePMD-kit; `hybrid` returns a `CompositePotential`).
  25 of 29 registered specs have `_auto_jit=True` (`PQEq`, `NequIP`, `deepmd`, `hybrid`,
  and `ExternalASEPotential` run with `_auto_jit=False`).
  Pair-bucketed models (`pads_pairs=True`: `LJ`, `LJ93`, `Mie`, `PowerRepulsion`, `Morse`, `Buckingham`,
  `ZBL`, `TabulatedPair`, `EMT`, `EAM`, `ADP`, `SNAP`, `UF2`/`UF3`, and
  `DFTD3`) pad edge lists to reuse compiled XLA/TorchScript kernels across
  Verlet rebuilds. For `QEq`/`EEM`, JAX `jit` supports both dense and Krylov
  (`cg`/`minres`, via `jax.lax.custom_linear_solve`) paths, while PyTorch `jit`
  compiles analytic paths.
- See the full **35-benchmark LAMMPS / ASE accuracy table**, **143 bundled files
  index**, and **derivative/JIT matrix** in the online documentation:
  [Potentials & Composites](https://liugaoyong.github.io/ArrayFF/user-guide/potentials/) ·
  [Validation & Bundled Data](https://liugaoyong.github.io/ArrayFF/user-guide/validation-and-data/).

## Monte Carlo (`arrayff.mc`)

`arrayff.mc` samplers subclass `ase.optimize.optimize.Dynamics` (`run`, `irun`,
`attach`, `trajectory=`, `logfile=`) and return an `MCRunResult`. Any external
ASE `Calculator` passed to a sampler is wrapped automatically via
`ExternalASEPotential`.

```python
from arrayff.mc import (
    NPT, NVE, NVT, DisplacementMove, ForceBiasMove,
    GrandCanonical, SwapMove, TimeStampedMove,
)

mc = NVT(atoms, "emt", temperature=300.0, max_step=0.05, rng=0, trajectory="mc.traj")
result = mc.run(5000, n_equil=1000)

NPT(atoms, "emt", 300.0, pressure=0.0)                                   # displacement + volume
NVE(atoms, "emt", demon_energy=0.1)                                      # Creutz demon
GrandCanonical(atoms, "emt", 300.0, chemical_potential=-3.0, elements=[29])
NVT(atoms, "emt", 300.0, moves=[DisplacementMove(0.05, shape="sphere"), SwapMove(distinct_species=True)])
tf = NVT(atoms, "emt", 300.0, moves=[TimeStampedMove(0.05)]).run(1000)   # tf.time in ASE time units (~10.18 fs)
```

- **`LocalEnergy` acceleration**: Single-atom displacements and swaps on
  per-atom-energy potentials evaluate only the affected local neighborhood on
  the cached neighbor table (2,048-atom Cu trial: **1.44 ms** EMT, **2.02 ms**
  MEAM, **2.75 ms** EAM on NumPy).
- **Force-bias & time-stamped MC**: `ForceBiasMove(delta, lambda_=0.5)` supports
  `"uniform"` and exact `"metropolis"` acceptance; `TimeStampedMove(delta)`
  (Mees *et al.* 2012) scales displacements by $(m_{\min}/m)^{\alpha}$
  (default `mass_exponent=0.5`, set `0.25` for Bal & Neyts curvature scaling)
  with mean timestep $\langle \Delta t \rangle = (\Delta/3)\sqrt{\pi m_{\min}/(2 k_B T)}$
  accumulated in `result.time` in ASE internal time units ($\approx 10.1805\,\text{fs}$;
  divide by `1000.0 * ase.units.fs` for ps).
- **Surface GCMC & alloy swaps**: `InsertDeleteMove` supports `FixAtoms`
  substrate protection, `z_bounds` exchange windows, and per-species
  `chemical_potential` / `thermal_de_broglie`; `SwapMove` supports
  `distinct_species`, `bonded_only`, `cutoff`, and exact Hastings factors.

See [Monte Carlo Guide](https://liugaoyong.github.io/ArrayFF/user-guide/monte-carlo/) and
[Monte Carlo Workflows](https://liugaoyong.github.io/ArrayFF/examples/monte-carlo/).

## Training, Export & CLI

`TorchModel` turns any potential spec into a differentiable `nn.Module` with
optional `frozen=`, `compile=True` (`torch.compile`), exact implicit force
sensitivity for `PQEqTorch` (`implicit=True`), and `.as_potential()` /
`.to_calculator()` conversion. `UF2`/`UF3` and `SNAP` also support closed-form
linear `ridge_fit`.

```python
from arrayff import TorchModel
from arrayff.io.export import export

model = TorchModel(
    "lj+qeq",
    species=[8, 1],
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
)
out = model([atoms_a, atoms_b])           # differentiable energy (B,) & forces (N, 3)
atoms.calc = model.to_calculator()        # export back into ASE
export(model, {"lj": "lj.json", "qeq": "qeq.json"})
```

### Parameter Export Formats (`arrayff.io.export`)

| Suffix | Content |
| --- | --- |
| `.eam.alloy` / `.setfl` / `.eam.fs` | EAM alloy `setfl` or Finnis-Sinclair (`eam/fs`) table |
| `.adp` / `.sw` / `.vashishta` | ADP, Stillinger-Weber, or Vashishta parameter file |
| `.tersoff` / `.tersoff.mod` / `.tersoff.modc` / `.tersoff.zbl` | Tersoff family parameter file |
| `.KC` / `.KC-full` / `.ILP` | Kolmogorov-Crespi / ILP interlayer parameter file |
| `.snapcoeff` / `.snap` | SNAP / Quadratic SNAP `.snapcoeff` + `.snapparam` pair |
| `.ffield` / `.reax` | ReaxFF force field |
| `.meam` / `.library` | MEAM library + `<stem>.params.meam` |
| `.uf3` | UF2/UF3 LAMMPS table |
| `.json` | UF2/UF3, LJ, LJ 9-3, Morse, Buckingham, ZBL, EMT (`read_emt_json`), DFT-D3, Coulomb, QEq, EEM, PQEq |

### Command Line Interface (`arrayff`)

ArrayFF installs five subcommands (`train`, `eval`, `export`, NumPy-only `mc`, and pretrained MLIP `fetch`):

```bash
# Train from TOML / YAML / JSON config or directly from flags (requires arrayff[torch])
arrayff train config.toml --set train.epochs=200 --set train.lr=1e-3
arrayff train --spec lj --data train.extxyz --epochs 50 --energy-shift auto
arrayff train config.toml --resume run/last.pt               # exact deterministic resume
arrayff train config.toml --init-from pretrained/best.pt     # checkpoint fine-tuning

# Evaluate & export checkpoints
arrayff eval run/best.pt --data test.extxyz --json metrics.json
arrayff export run/best.pt --out trained.ffield
arrayff export run/best.pt --out lj=lj.json --out qeq=qeq.json

# Run Metropolis Monte Carlo directly on NumPy (no PyTorch required)
arrayff mc --structure cu.xyz --potential emt --ensemble nvt -T 300 --steps 2000 --disp-shape sphere

# List and fetch pretrained foundation MLIP weights (NequIP-OAM-0.1/0.2 & DPA4-OMat24/OMol25)
arrayff fetch --list
arrayff fetch NequIP-OAM-S-0.1 --mirror cn    # or offline ARRAYFF_MODEL_DIRS=~/.local/nequip-oam-0.1
```

> **License note**: Foundation MLIP weights fetched by `arrayff fetch` remain
> subject to their upstream licenses (e.g., DPA-4 checkpoints are distributed
> under `CC-BY-NC-4.0` non-commercial terms).

See [Training & Export Guide](https://liugaoyong.github.io/ArrayFF/user-guide/training/)
(including the full Silicon training benchmark) and [CLI Reference](https://liugaoyong.github.io/ArrayFF/getting-started/cli/).

## Optimization & Mixed-PBC Geometry

- **`arrayff.optimize`**: ASE-compatible helpers accepting a `Calculator`,
  potential spec string, or factory: `call_optimization` (`LBFGS`/`BFGS`/`FIRE`/etc.
  via `irun` with `logfile`, `trajectory`, `append_trajectory`, `record_trajectory`),
  batched transition-state & pathway solvers (`BatchedNEB`, `BatchedDimer`,
  `LanczosSaddleSearch`), `call_neb` (IDPP/linear interpolation, climbing image,
  `DyNEB`), `call_dimer` / `call_dimer_displace` (automatic `FixAtoms` mask
  parsing), `call_vib`, `compute_vibrations`, and `harmonic_tst_rate`.
- **`arrayff.neighbors`**: Mixed-PBC spatial geometry layer supporting 0D/1D/2D/3D
  periodic cells: `MICKDTree` (`PeriodicImageTree`), `displacements_mic`
  (orthorhombic fast path + cached Minkowski reduction), `mic_pairs_within`,
  `mic_self_pairs_within`, `aabb_mic_candidates`, `complete_cell`, and `distance_pairs`.

```python
from arrayff.optimize import call_optimization
from arrayff.neighbors import mic_self_pairs_within

opt = call_optimization(atoms, "emt", method="LBFGS", fmax=0.01, logfile=None)
pairs = mic_self_pairs_within(opt.latest.positions, opt.latest.cell.array, opt.latest.pbc, cutoff=3.0)
```

See [Optimization & Mixed-PBC Geometry](https://liugaoyong.github.io/ArrayFF/user-guide/optimization-and-neighbors/).

## Parallel Execution & Slurm HPC Scaling

`arrayff.parallel` provides two orthogonal protocols shared across `ArrayFF`,
`GraphAtoms`, `Adsorption`, and `RxNetGen`:

- **Stateless executors (`ParallelExecutor`)**: `SerialExecutor`, `ThreadExecutor`,
  `ProcessExecutor`, `JoblibExecutor` (built-in), plus optional `DaskExecutor`,
  `RayExecutor`, and `MPIExecutor` / `MPISession`, with adaptive chunking
  (`parallel_map`, `executor_map`, `iter_ordered`).
- **Persistent worker pools (`WorkerPoolProtocol`)**: `SerialWorkerPool`,
  `LocalWorkerPool` (`epoll`/`kqueue` + protocol-5 framing + zero-copy POSIX
  `SharedArrayBundle`), native RDMA `MPIWorkerPool` / `MPIWorkerPoolSession`
  (`MPI_Isend` / MPI-3 `Mprobe`, two-level node-aware hierarchical `MPI_Bcast`,
  and transparent chunking for messages `> 1 GiB`), `DaskWorkerPool` (`dask-mpi`
  + optional `use_actors=True` 2-hop RPCs), and
  `RayWorkerPool`—all sharing O(1) cache-affinity routing (`MethodCacheSpec`,
  `BroadcastHandle`) and HPC safety guards (`detect_available_cpus()`,
  `limit_threads()`, `in_worker_process()`, `isolate_ase_mpi()`).

| Backend | Scope | Best For | Install Extra |
| --- | --- | --- | --- |
| `serial` | 1 process | Sub-second runs, debugging, inner loops | Built-in |
| `thread` | 1 node | GIL-releasing NumPy/SciPy/I/O batches | Built-in |
| `joblib` | 1 node | Stateless CPU batches (`loky` + SHM `scatter`) | Built-in |
| `multiprocessing` | 1 node | Stateful persistent workers (`LocalWorkerPool`) | Built-in |
| `mpi` | Multi-node Slurm HPC | Lowest-latency native RDMA persistent pools & SPMD maps | `arrayff[mpi]` |
| `dask-mpi` | Multi-node Slurm HPC | Dynamic multi-node Dask pools (`use_actors=True`) | `arrayff[dask-mpi]` |
| `dask` | 1–N nodes | External Dask schedulers | `arrayff[dask]` |
| `ray` | 1–N nodes / GPU | Multi-GPU actors, heterogeneous dynamic clusters | `arrayff[ray]` |

### Slurm HPC Scaling Summary (1–4 Nodes, Dual-Socket 128-Core NUMA, OpenMPI 5 + UCX RDMA)

| Backend & Topology | 1 ms Tasks (tasks/s · eff) | 10 ms Tasks (tasks/s · eff) | 100 ms (eff) | 500 ms (eff) | 80 MB Broadcast Time |
| --- | --- | --- | ---: | ---: | ---: |
| `LocalWorkerPool` (1n, 56w, `epoll`+SHM) | 42,010 · **77.0%** | 4,611 · 82.7% | **99.5%** | **99.8%** | **0.033 s** (**308.5×**) |
| `MPIWorkerPool` (1n, 63w, UCX) | 56,891 · **90.4%** | 6,217 · **98.7%** | 86.6% | **98.2%** | **0.155 s** (**23.3×**) |
| **`MPIWorkerPool` (2n, 127w, UCX RDMA)** | **75,331 · 59.6%** | **12,488 · 98.3%** | **98.3%** | **99.95%** | **0.264 s** (**91.2×** vs flat UCX) |
| **`MPIWorkerPool` (4n, 127w, UCX RDMA)** | **63,226 · 49.9%** | **12,373 · 97.4%** | **97.5%** | **99.8%** | **0.231 s** (**109.1×** vs flat UCX) |
| `DaskWorkerPool` `use_actors=True` (2n/4n, 126w) | 2,080–2,200 · 1.7–1.8% | 1,649–1,993 · 13–16% | 65.7–**83.7%** | 93.1–**97.9%** | — |
| `DaskWorkerPool` `registry` (2n/4n, 126w) | 826–875 · 0.7% | 903–927 · 7.3–7.5% | 58.1–59.7% | 92.3–94.4% | 2.60–5.91 s |

- **256-atom Cu `MEAM` real physics batch** (serial 162.8 frames/s):
  `LocalWorkerPool` (64w) reaches **5,993 frames/s** (36.8×); on 4n × 32c,
  `DaskWorkerPool` `registry` reaches 720 frames/s, `use_actors=True` doubles to
  **1,462 frames/s** (2.03×), and **`MPIWorkerPool`** reaches **4,078–4,201 frames/s**
  (**5.66×** faster than Dask registry, **2.79×** faster than Dask Actors).
- **Slurm HPC best practices**: Always pin `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
  and `worker_threads=1` (avoids 14.1× cross-NUMA contention); export `OMPI_MCA_pml=ucx`
  on OpenMPI 5 RDMA clusters (`9.23 µs` latency / `5.78 GB/s` vs `0.555 GB/s` IPoIB TCP);
  bind Dask-MPI to the high-speed interface (`--interface <iface>`).

```bash
#!/bin/bash
#SBATCH -J arrayff-hpc
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMPI_MCA_pml=ucx
mpirun -np "$SLURM_NTASKS" python my_mpi_pool_job.py
```

See [Parallel & HPC Engine](https://liugaoyong.github.io/ArrayFF/user-guide/parallel/) and
[Parallel & Slurm HPC Examples](https://liugaoyong.github.io/ArrayFF/examples/parallel-hpc/).

## Performance Highlights

`energy_and_forces()` wall times and multi-core parallel efficiency across **all
29 registered potential specs** on an 8-core Apple M2 CPU (4 Performance +
4 Efficiency cores, 16 GB unified memory; `builder="auto"` with `vesin` /
`vesin-torch`, warm Verlet cache `skin=0.5` Å with `1e-4` Å step perturbation;
27 native/composite specs in `float64` NumPy, 2 foundation MLIPs on CPU
PyTorch). **1-Core** pins all BLAS/OMP/Torch threadpools to 1 thread
(`worker_threads=1`); **2-Core**, **4-Core**, and **8-Core** report batch
speedup $S_P = T_1 / T_P$ and parallel efficiency $\eta_P = S_P / P$ across
`LocalWorkerPool(size=P, worker_threads=1)` workers:

| System | Atoms | Potential | 1-Core (ms) | 2-Core (2w · eff) | 4-Core (4w · eff) | 8-Core (8w · eff) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| FCC He (16×16×16) | 4,096 | `TabulatedPair` (`table`, `He_He_JW2013`) | 5.70 | 1.91× · 95.6% | 3.15× · 78.7% | 4.37× · 54.6% |
| FCC Cu (16×16×16) | 4,096 | `LennardJones` (`rc=6.0 Å`) | 8.18 | 1.82× · 91.2% | 2.95× · 73.7% | 2.74× · 34.2% |
| Diamond Si (8×8×8 cubic) | 4,096 | `Tersoff` (`SiC.tersoff`) | 8.54 | 1.82× · 91.1% | 3.21× · 80.2% | 3.54× · 44.2% |
| Diamond Si (8×8×8 cubic) | 4,096 | `StillingerWeber` (`Si.sw`) | 8.78 | 1.86× · 92.9% | 3.22× · 80.6% | 3.56× · 44.5% |
| FCC Cu (16×16×16) | 4,096 | `Morse` (`morse`, `rc=6.0 Å`) | 8.80 | 1.88× · 94.2% | 2.82× · 70.5% | 3.40× · 42.4% |
| FCC Cu (16×16×16) | 4,096 | `LJ93` (`lj93`, `rc=6.0 Å`) | 9.21 | 1.97× · 98.7% | 3.16× · 79.0% | 3.30× · 41.2% |
| FCC Cu (16×16×16) | 4,096 | `Buckingham` (`buck`, `rc=6.0 Å`) | 9.24 | 1.84× · 92.2% | 2.87× · 71.7% | 3.23× · 40.4% |
| FCC Cu (16×16×16) | 4,096 | `PowerRepulsion` (`power_repulsion`) | 9.62 | 1.94× · 96.8% | 3.00× · 74.9% | 3.95× · 49.4% |
| FCC Cu (16×16×16) | 4,096 | `Mie` (`mie`, `10-5`) | 10.68 | 1.88× · 94.1% | 3.30× · 82.5% | 3.41× · 42.6% |
| FCC Cu (16×16×16) | 4,096 | `EMT` | 11.46 | 1.77× · 88.7% | 2.96× · 73.9% | 3.58× · 44.8% |
| FCC Cu (16×16×16) | 4,096 | `ZBL` (`zbl`, `rc=6.0 Å`) | 11.51 | 1.89× · 94.6% | 3.09× · 77.1% | 2.95× · 36.9% |
| FCC Cu (16×16×16) | 4,096 | `EAM` (`AlCu.eam.alloy`) | 16.23 | 1.82× · 91.0% | 2.95× · 73.8% | 2.89× · 36.1% |
| Ethanol box (6×6×6) | 1,944 | `ReaxFF` (`ffield.reax.cho`, `auto` CSR-CG) | 16.69 | 1.97× · 98.6% | 3.34× · 83.5% | 4.21× · 52.6% |
| FCC Ni (16×16×8) | 2,048 | `ADP` (`Ni.adp`) | 17.77 | 1.54× · 77.2% | 1.83× · 45.8% | 1.48× · 18.5% |
| FCC Cu (16×16×8) | 2,048 | `MEAM` (`library.meam` + `Cu.meam`) | 21.97 | 1.89× · 94.5% | 2.84× · 71.0% | 2.68× · 33.5% |
| BCC Nb (10×10×10 cubic) | 2,000 | `UF2` (`uf2`, `Nb.uf3`) | 27.22 | 1.56× · 77.9% | 2.28× · 57.0% | 2.26× · 28.2% |
| Bilayer graphene (32×16) | 2,048 | `KolmogorovCrespi` (`CC.KC`) | 37.52 | 1.78× · 89.0% | 2.51× · 62.8% | 2.46× · 30.8% |
| Rocksalt NaCl (10×10×10) | 2,000 | `Coulomb` (`pme`) | 39.24 | 1.80× · 89.8% | 2.68× · 67.0% | 3.16× · 39.4% |
| Bilayer graphene (32×16) | 2,048 | `ILP` (`BNCH.ILP`) | 53.43 | 1.83× · 91.6% | 2.84× · 71.0% | 2.60× · 32.4% |
| FCC Cu (16×16×8) | 2,048 | `DFTD3` (`pbe`, BJ) | 86.72 | 1.72× · 85.9% | 2.59× · 64.8% | 2.54× · 31.7% |
| BCC Ta (10×10×10 cubic) | 2,000 | `SNAP` (`Ta06A`) | 92.31 | 1.79× · 89.5% | 2.04× · 50.9% | 1.82× · 22.7% |
| Zincblende SiC (8×8×8 cubic) | 4,096 | `Vashishta` (`vashishta`, `SiC.vashishta`) | 93.28 | 1.83× · 91.3% | 2.66× · 66.4% | 2.88× · 36.1% |
| BCC Nb (10×10×10 cubic) | 2,000 | `UF3` (`Nb.uf3`) | 111.49 | 1.81× · 90.4% | 2.93× · 73.1% | 2.76× · 34.5% |
| Water box (4×4×4) | 192 | `PQEq` (`pqeq`, `universal`)\*\* | 201.51 | 1.66× · 83.0% | 2.32× · 58.1% | 3.56× · 44.5% |
| BCC W (10×10×10 cubic) | 2,000 | `load_lammps_hybrid` (`hybrid`, `W_He_SNAP`) | 240.92 | 1.56× · 77.9% | 1.62× · 40.5% | 1.41× · 17.6% |
| FCC Cu (16×16×8) | 2,048 | `NequIP` (`NequIP-OAM-S-0.2`, PyTorch CPU)\* | 359.99 | 1.38× · 69.1%\* | 1.51× · 37.8%\* | 1.73× · 21.7%\* |
| Rocksalt NaCl (10×10×10) | 2,000 | `QEq` (`gaussian`, `auto` PME+`minres`) | 1,494.55 | 1.72× · 86.0% | 2.60× · 65.1% | 4.27× · 53.4% |
| Rocksalt NaCl (10×10×10) | 2,000 | `EEM` (`eem`, `auto` PME+`minres`) | 1,609.98 | 1.90× · 95.2% | 2.73× · 68.3% | 4.37× · 54.6% |
| FCC Cu (16×16×8) | 2,048 | `DeepMD` (`DPA4-Nano-OMat24`, PyTorch CPU)\* | 2,530.09 | 1.03× · 51.6%\* | 1.03× · 25.6%\* | 1.11× · 13.8%\* |

- **Why `2w` > `4w` > `8w` efficiency on Apple M2 (`4P + 4E` big.LITTLE)**:
  Apple M2 pairs 4 high-clocked Performance cores (P-cores) with 4 lower-power
  Efficiency cores (E-cores) behind a shared 16 GB unified-memory bus, while the
  single-core baseline $T_1$ executes on a P-core. At **2 cores (`2w`)**, both
  workers run on P-cores with generous L2 cache and memory bandwidth per core,
  achieving **77%–99%** parallel efficiency across all 27 classical potentials
  (typically **89%–99%**). At **4 cores (`4w`)**, all 4 P-cores run
  concurrently and share P-cluster L2 cache and memory bandwidth, so
  compute-dense potentials stay at **65%–84%** efficiency while
  bandwidth-heavy multi-channel spline/bispectrum kernels (`ADP`, `SNAP`,
  `hybrid`) reflect memory-bus saturation. At **8 cores (`8w`)**, work spans
  all `4P + 4E` cores: because E-cores deliver ~30%–40% of a P-core's
  per-thread throughput (lower clock speed, narrower SIMD/execution units,
  smaller cache), normalizing $\eta_8 = S_8 / 8$ against a single P-core
  baseline imposes an inherent heterogeneous upper bound
  ($\eta_8^{\max} \approx (4 + 4 r_{E/P}) / 8 \approx 65\%\text{–}70\%$ before
  memory contention). Consequently, 8-core efficiency is *necessarily* lower on
  `4P + 4E` Apple Silicon even when full-chip throughput continues to climb (up
  to **4.37×** on `TabulatedPair` and `EEM`, **4.27×** on `QEq`, and
  **4.21×** on `ReaxFF`). On homogeneous server CPUs, `LocalWorkerPool` and
  `MPIWorkerPool` reach **97%–99.95%** efficiency (see the Slurm HPC table
  above).
- **\*Foundation MLIP rows (`NequIP-OAM-S-0.2`, 5.4 MiB `float32`;
  `DPA4-Nano-OMat24`, 1.9 MiB)**: At 2,048 atoms each worker holds 2.5–4.5 GB
  RSS during force autograd (exceeding 16 GB RAM under 4–8 separate processes),
  so the 2,048-atom `2-Core`/`4-Core`/`8-Core` columns report single-frame
  PyTorch intra-op threading (`torch.set_num_threads(2/4/8)`: `260.6 / 238.1 /
  207.7 ms` for `NequIP-OAM-S-0.2` and `2,453.4 / 2,468.1 / 2,286.4 ms` for
  `DPA4-Nano-OMat24`). For non-swapping multi-process batches (64-atom FCC Cu,
  `LocalWorkerPool` with `worker_threads=1`), `NequIP-OAM-S-0.2` runs in
  `13.5 ms` (`1c`) and scales to `1.76× · 87.9%` (`2w`), `1.50× · 37.6%` (`4w`),
  and `1.72× · 21.5%` (`8w`), while `DPA4-Nano-OMat24` runs in `76.5 ms` (`1c`)
  and scales to `1.84× · 92.2%` (`2w`), `2.71× · 67.6%` (`4w`), and
  `3.32× · 41.5%` (`8w`).
- **\*\*`PQEq` row**: `PQEq(preset="universal")` solves coupled $2N$-site
  core–shell L-BFGS + Ewald polarization (`tol=1e-8`) with shell warm-starting
  on a 192-atom (`4×4×4`) periodic water box (`384` core+shell sites).

For complete 64–1,000 atom Si supercell speed comparisons (including
`NequIP-OAM-S/M/L-0.1`), single-system micro-benchmarks, and kernel optimization
details, see [Performance & Parallel Scaling](https://liugaoyong.github.io/ArrayFF/user-guide/performance/).

## Tutorials

| Tutorial | Scope |
| --- | --- |
| [`tutorial/0-Diffusion-tfMC`](tutorial/0-Diffusion-tfMC/) | Cu(001) adatom diffusion: tfMC vs. MD and TST (`EAM`, `TimeStampedMove`) |
| [`tutorial/1-Training-Si`](tutorial/1-Training-Si/) | Training & fine-tuning `LJ`, `EAM`, `UF2`, `UF3`, `uf3+qeq`, `uf3+qeq+lj`, `ReaxFF`, and `NequIP` on 64-atom Si AIMD (`arrayff train` TOML/YAML/JSON) |
| [`tutorial/2-Adsorption-GCMC-MD`](tutorial/2-Adsorption-GCMC-MD/) | Hybrid GCMC–MD for H on Ni(111) (64–1,936 Ni atoms, `EAM`) and C+H on Pd(111) (`NequIP`) |

See [`tutorial/README.md`](tutorial/README.md) or the [Tutorials Guide](https://liugaoyong.github.io/ArrayFF/examples/tutorials/).

## Limitations

- **Pairwise potentials (coincident atoms)**: overlapping atoms (`r == 0`)
  within the cutoff return `+inf` energy for diverging forms (LJ, Buckingham,
  ZBL, power repulsion) with zero force (avoiding `0/0` `NaN` forces); Monte
  Carlo energy differences between two overlapping states are `NaN`.
- **ReaxFF**: the triple-bond switch (integer), masses, hydrogen-bond types, and
  which interactions exist stay as in the initial force field during training.
  ReaxFF does not expose per-atom energies, and the ReaxFF-LG format
  (`ffield.reax.lg`) is not yet supported.
- **MEAM**: `ibar=3` is checked against autodiff only, not live LAMMPS; LAMMPS
  `mixture_ref_t` and `gsmooth_factor` are not yet implemented.
- **GCMC (`InsertDeleteMove` with `z_bounds`)**: requires `cell[0]` and
  `cell[1]` to lie in the `xy` plane (`cell[0, 2] == cell[1, 2] == 0`) and
  `z_hi - z_lo <= |cell[2, 2]|` when `pbc[2] == True` (tilted `cell[2]` and
  cross-boundary periodic windows are supported).
- **PQEq**: `relax(tol=1e-12)` is bounded by `float64` (shell gradients can
  stall around `1e-12`–`5e-12`), some clusters in strong external fields may not
  converge with defaults, and the `PQEqTorch` dense-vs-MINRES sensitivity
  threshold is hardware-dependent. The default 5-element `PQEQ_PARAMETERS` table
  is a prototype; prefer `preset="universal"` (103 elements, Naserifar 2017) or
  explicit parameters for production work.
- **DFT-D3**: implements the two-body Grimme D3 dispersion energy (`bj`, `bjm`,
  `zero`, `zerom`); the three-body Axilrod-Teller-Muto (ATM) term is not
  implemented.
- **JAX without `jit`**: per-op dispatch is 3–30× slower than NumPy; always use
  `jit=True` with `backend="jax"`.
- **EMT**: cutoff is determined by the largest `s0` in the active table, so a
  custom element subset has a smaller cutoff than ASE's full table unless
  `cutoff=` is specified.
- **`TorchModel(compile=True)`**: CPU compile time (4–50 s) pays off only over
  long runs (~1,300–5,000 calls); hitting TorchDynamo's recompile limit falls
  back to eager silently; GPUs were not benchmarked.

## Tests & Package Layout

```bash
pytest -q -m "not slow"   # fast suite (includes co-located offline LAMMPS .npz snapshots)
pytest -q -m slow         # JAX compilation & live LAMMPS checks (auto-detected)
python src/tests-benchmark/bench_lammps_accuracy.py          # offline accuracy table
python src/tests-benchmark/bench_lammps_accuracy.py --live   # live LAMMPS validation
```

| Package | Contents |
| --- | --- |
| `arrayff.core` | dispatch (`do`), autodiff, jit, `System`, B-splines, switching functions |
| `arrayff.data` | 143 bundled parameter files across 11 families (`resolve_potential`, `list_potentials`) |
| `arrayff.neighbors` | neighbor lists, mixed-PBC `MICKDTree` / `displacements_mic`, triplets/quadruplets, Verlet `NeighborCache` |
| `arrayff.models` | 29 registered specs (27 trainable `*Torch` modules, `TabulatedPair`, `hybrid`), charge models, `ExternalASEPotential`, registry, `CompositePotential` |
| `arrayff.engine` | `Evaluator` (analytic vs. autodiff split, compilation, strain stress) |
| `arrayff.io` | LAMMPS & JSON readers/writers and unified `export()` |
| `arrayff.interfaces` | `ArrayFFCalculator` (ASE), `TorchModel` (PyTorch) |
| `arrayff.train` | `Trainer`, EMA, LR schedulers, MSE/MAE/Huber & dynamic loss schedules, checkpoint fine-tuning |
| `arrayff.mc` | `NVT`, `NPT`, `NVE`, `GrandCanonical`, moves (incl. fbMC/tfMC), `LocalEnergy` |
| `arrayff.optimize` | ASE optimization (`call_optimization`), NEB (`call_neb`), dimer (`call_dimer`), vibrations (`call_vib`) |
| `arrayff.parallel` | unified executors & persistent worker pools (`serial`/`thread`/`joblib`/`multiprocessing`/`mpi`/`dask-mpi`/`dask`/`ray`) |
| `arrayff.cli` | `arrayff train` / `eval` / `export` / `mc` CLI |
