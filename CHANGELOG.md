# Changelog

All notable changes to **ArrayFF** are documented in this file.
Every released version is linked directly to its corresponding [PyPI](https://pypi.org/project/arrayff/) release and GitHub tag.

## Release Overview

| Version | Release Date | PyPI | GitHub Tag | Status |
| --- | --- | --- | --- | --- |
| `Unreleased` | TBD | — | — | In development |
| `0.3.0` | 2026-12-21 | [arrayff 0.3.0](https://pypi.org/project/arrayff/0.3.0/) | [`v0.3.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.3.0) | Published |
| `0.2.0` | 2026-12-05 | [arrayff 0.2.0](https://pypi.org/project/arrayff/0.2.0/) | [`v0.2.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.2.0) | Published |
| `0.1.0` | 2026-12-03 | [arrayff 0.1.0](https://pypi.org/project/arrayff/0.1.0/) | [`v0.1.0`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.1.0) | Published |
| `0.0.2` | 2026-11-03 | [arrayff 0.0.2](https://pypi.org/project/arrayff/0.0.2/) | [`v0.0.2`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.2) | Published |
| `0.0.1` | 2026-10-29 | [arrayff 0.0.1](https://pypi.org/project/arrayff/0.0.1/) | [`v0.0.1`](https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1) | Published |

---

## [Unreleased]

### Added
- **Unified parallel engine (`arrayff.parallel`)**: Multi-backend Future executors (`SerialExecutor`, `ThreadExecutor`, `ProcessExecutor`, `JoblibExecutor`, optional `RayExecutor`), `parallel_map`, BLAS/OpenMP/PyTorch thread pinning (`limit_threads`, `apply_thread_budget`, `thread_limit_context`), Ray runtime helpers (`RaySession`, `ensure_ray_initialized`, `ray_wait_ready`, `create_local_actor`, `compute_worker_slots`), bounded streaming reorderers (`ReorderBuffer`, `iter_ordered_joblib`, `iter_ordered_ray_pool`), persistent `RayActorPool` / `StatelessRayPool`, and POSIX `SharedArrayBundle`. Optional extras `arrayff[parallel]` and `arrayff[ray]`.
- **Unified mixed-PBC spatial neighbour layer (`arrayff.neighbors`)**: Added `MICKDTree` (`PeriodicImageTree`), `complete_cell`, `lattice_shifts`, `cartesian_lattice_shifts`, `displacements_mic` (orthorhombic fast path + cached Minkowski reduction), `mic_pairs_within`, `mic_self_pairs_within`, `aabb_mic_candidates`, and native mixed-PBC support in `distance_pairs`.
- **Grimme DFT-D3 dispersion model (`arrayff.models.dispersion.DFTD3`, `DFTD3Torch`)**: Pure multi-backend array-API implementation (`bj`, `bjm`, `zero`, `zerom` damping, closed-form analytic forces/stress including coordination-number chain-rule terms, bundled 95-element `arrayff/data/dispersion/param_dftd3.npz`), registered as `"dftd3"` / `"d3"` for direct `CompositePotential` composition (`"reaxff+d3"`, `"nequip+d3"`, `"lj+d3"`).
- **103-element universal PQEq preset & extra catalysis ReaxFF files**: Added `PQEQ_UNIVERSAL_PARAMETERS` (`PQEq(preset="universal")`, H–Lr, `lam=0.462770`) and 9 validated ReaxFF parameter files (`AgZnO.ff`, `AuCSOH.ff`, `CuCHO.ff`, `CuSCHO.ff`, `PtO.ff`, `ffield.CHOSMoNiLiBFPN`, `ffield.CeO`, `ffield.reax.CH.ci`, `ffield.reax.NiYSZCHO`) under `arrayff/data/reaxff/` (ReaxFF-LG format `ffield.reax.lg` deferred pending LG parser support).
- **Monte Carlo & CLI enhancements**: Added `arrayff mc` CLI subcommand (NumPy-only, no PyTorch required), spherical `DisplacementMove(..., shape="sphere")`, enhanced `SwapMove` (`distinct_species`, `cutoff`, `bonded_only`, `FixAtoms` protection, exact Hastings `log_bias`), and automatic `ExternalASEPotential` wrapping for arbitrary ASE `Calculator`s passed to `MonteCarlo` samplers.

### Changed / Improved
- Upgraded `arrayff.optimize.call_optimization` to use `optimizer.irun` with configurable `logfile`, `trajectory`, `append_trajectory`, and `record_trajectory=False` (avoiding per-step `Atoms.copy()`).

---

## [0.3.0] - 2026-12-21

- **PyPI**: <https://pypi.org/project/arrayff/0.3.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.3.0>

### Added
- **New potentials**: Buckingham, ZBL, EAM/FS (`eam.fs`), Stillinger–Weber (SW), Tersoff, ADP, Vashishta, 2NN-MEAM, 2D interlayer potentials (ILP & Kolmogorov–Crespi), SNAP, and external NequIP adapter (`NequIP` / `NequIPTorch`).
- **Built-in potential data library**: Packaged standard EAM, MEAM, ReaxFF, UF3, SW, Tersoff, ADP, Vashishta, ILP/KC, and SNAP parameter files under `arrayff.data` with automatic name resolution.
- **Unified `element_map` parameter**: Supported across `Potential` and tabulated/library models (`EAM`, `MEAM`, `UF3`, `ReaxFF`, and their `Torch` wrappers) to map potential file indices/labels onto real atomic numbers.
- **Monte Carlo enhancements**:
  - Aligned `TimeStampedMove` (tfMC) with Mees et al. (*Phys. Rev. B* 85, 134301, 2012) Eqs. (11), (23)–(26) and added ASE `FixAtoms` constraint support.
  - Enhanced `GrandCanonical`, `InsertDeleteMove`, and `DisplacementMove` for surface/subsurface GCMC (`FixAtoms` substrate protection, `z_bounds` exchange region, per-move `chemical_potential` / `de_broglie` for multi-species exchange) and added `thermal_de_broglie`.
- **Tutorials**: Added `tutorial/0-Diffusion-tfMC/` (Cu(001) tfMC vs MD), `tutorial/1-Training-Si/` (multi-model training), and `tutorial/2-Adsorption-GCMC-MD/` (Hybrid GCMC–MD on Ni(111)+H and Pd(111)+C+H).

### Changed / Improved
- Significant performance, neighbor-list, and JIT compilation improvements across models and backends.
- Charge equilibration model fixes and comprehensive test coverage.

---

## [0.2.0] - 2026-12-05

- **PyPI**: <https://pypi.org/project/arrayff/0.2.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.2.0>

### Changed
- Major architecture refactor (`Evaluator`, unified `Potential` kernel interface, `CompositePotential`, `NeighborCache`, `TorchModel` / `arrayff.train`, and `arrayff` CLI).
- Added ReaxFF, MEAM, UF3/UF2, QEq/EEM/PQEq, and Monte Carlo samplers (`NVT`, `NPT`, `NVE`, `GrandCanonical`, force-bias/tfMC).
- Compatibility updates for PyTorch 2.13 on Linux and CI hardening.

---

## [0.1.0] - 2026-12-03

- **PyPI**: <https://pypi.org/project/arrayff/0.1.0/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.1.0>

### Changed
- Compatibility updates for ASE 3.30, expanded optimization tests, dependency updates, and code-quality improvements.

---

## [0.0.2] - 2026-11-03

- **PyPI**: <https://pypi.org/project/arrayff/0.0.2/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.2>

### Added
- ASE helper utilities, expanded unit tests, and updated README documentation.

---

## [0.0.1] - 2026-10-29

- **PyPI**: <https://pypi.org/project/arrayff/0.0.1/>
- **GitHub**: <https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1>

### Added
- Initial multi-backend (`NumPy`, `autograd`, `PyTorch`, `JAX`) force-field framework with pairwise potentials, stress tensor calculation, Verlet neighbor skin, and GitHub Actions CI.

[0.3.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.0.2...v0.1.0
[0.0.2]: https://github.com/LiuGaoyong/ArrayFF/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/LiuGaoyong/ArrayFF/releases/tag/v0.0.1
