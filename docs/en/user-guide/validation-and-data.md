# Validation, Bundled Potentials & Limitations

Every built-in potential in ArrayFF is validated against an external reference
(LAMMPS `lmp_serial`, ASE, or `NequIPCalculator`) and/or automatic
differentiation and finite differences for energies, forces, and stress.

## 1. Accuracy vs. Reference Standards (Energy MAE & Force RMSE)

Evaluated in `float64` (`backend="numpy"`) across rattled and mildly strained
multi-frame structures by `src/tests-benchmark/bench_lammps_accuracy.py`
against LAMMPS (`lmp_serial`), `ase.calculators.emt.EMT`,
`nequip.integrations.ase.NequIPCalculator`, and `method="autodiff"` for charge
models without an independent external energy/force style:

| Model | Variant / File | System (Frames) | Reference | Energy MAE (eV/atom) | Force RMSE (eV/Å) | Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| `lj` | shifted `lj/cut` | Ar FCC 32 atoms (5) | LAMMPS `lj/cut` | 1.14e-16 | 4.46e-16 | |
| `lj93` | `GeneralizedLJ(9, 3)` | Ar FCC 32 atoms (5) | LAMMPS `mie/cut` (9,3) | 1.39e-16 | 2.42e-16 | |
| `morse` | shifted `Morse` | Ar FCC 32 atoms (5) | LAMMPS `morse` | 1.33e-16 | 5.43e-16 | |
| `buck` | pair table `Buckingham` | NaCl 64 atoms (5) | LAMMPS `buck` | 2.66e-16 | 5.05e-15 | |
| `zbl` | `ZBL(1.0, 2.2)` | Dense SiC 8 atoms (5) | LAMMPS `zbl` | 3.30e-14 | 5.28e-14 | |
| `eam` (alloy) | `Cu_zhou.eam.alloy` | Cu FCC 32 atoms (5) | LAMMPS `eam/alloy` | 8.70e-15 | 1.17e-12 | |
| `eam` (alloy) | `AlCu.eam.alloy` | AlCu FCC 32 atoms (5) | LAMMPS `eam/alloy` | 9.87e-04 | 5.60e-03 | coarse `drho=1.04` grid (not-a-knot vs LAMMPS 5-pt spline) |
| `eam` (FS) | `AlFe_mm.eam.fs` | AlFe BCC 16 atoms (5) | LAMMPS `eam/fs` | 1.92e-11 | 3.75e-07 | |
| `adp` | `AlCu.adp` | AlCu FCC 32 atoms (5) | LAMMPS `adp` | 3.59e-12 | 4.01e-08 | |
| `sw` | `Si.sw` | Si diamond 64 atoms (5) | LAMMPS `sw` | 5.68e-15 | 2.13e-14 | |
| `sw` (multi) | `GaN.sw` | GaN wurtzite 32 atoms (5) | LAMMPS `sw` | 8.53e-15 | 2.68e-14 | |
| `tersoff` | `SiC.tersoff` | SiC zincblende 64 atoms (5) | LAMMPS `tersoff` | 8.35e-15 | 1.08e-13 | |
| `tersoff` (mod) | `Si.tersoff.mod` | Si diamond 64 atoms (5) | LAMMPS `tersoff/mod` | 3.02e-15 | 2.36e-14 | |
| `tersoff` (zbl) | `SiC.tersoff.zbl` | SiC zincblende 64 atoms (5) | LAMMPS `tersoff/zbl` | 1.14e-08 | 1.56e-07 | |
| `vashishta` | `SiC.vashishta` | SiC zincblende 64 atoms (5) | LAMMPS `vashishta` | 1.46e-14 | 3.25e-14 | |
| `meam` (1NN) | `library.meam` + `Cu.meam` | Cu FCC 32 atoms (5) | LAMMPS `meam` | 5.56e-11 | 1.84e-08 | |
| `meam` (2NN) | `library_2nn` + `MoCoNi...` | MoCo B2 16 atoms (5) | LAMMPS `meam` | 8.24e-11 | 2.37e-08 | |
| `kc` (`full`) | `CC.KC-full` | Bilayer graphene 16 atoms (5) | LAMMPS `kolmogorov/crespi/full` | 1.04e-16 | 6.94e-16 | |
| `kc` (`z`) | `CC.KC` | Bilayer graphene 16 atoms (5) | LAMMPS `kolmogorov/crespi/z` | 4.89e-17 | 8.63e-16 | |
| `ilp` | `BNCH.ILP` | Bilayer graphene 16 atoms (5) | LAMMPS `ilp/graphene/hbn` | 1.84e-16 | 4.93e-16 | |
| `snap` (linear) | `Cu_Zuo_JPCA2020` | Cu FCC 32 atoms (5) | LAMMPS `snap` | 9.24e-15 | 7.35e-15 | |
| `snap` (quad) | `Si_Zuo_JPCA2020.quadratic` | Si diamond 8 atoms (5) | LAMMPS `snap` | 4.26e-15 | 7.60e-15 | |
| `snap` (chem) | `InP_JCPA2020` (`chemflag=1`) | InP zincblende 8 atoms (5) | LAMMPS `snap` | 3.38e-15 | 1.00e-10 | |
| `coul` (`direct`) | cluster `direct` | Na4Cl4 cluster 8 atoms (5) | LAMMPS `coul/cut` | 3.11e-15 | 1.30e-15 | |
| `coul` (`ewald`) | periodic `ewald` | NaCl 64 atoms (5) | LAMMPS `coul/long` (ewald) | 7.30e-07 | 4.42e-07 | `ewald_accuracy=1e-8` |
| `coul` (`pme`) | Smooth PME (`h=0.35 Å`) | NaCl 64 atoms (5) | LAMMPS `coul/long` (ewald) | 1.88e-05 | 1.38e-04 | cubic B-spline FFT grid error |
| `coul` (`dsf`) | damped shifted force | NaCl 64 atoms (5) | LAMMPS `coul/dsf` | 1.49e-06 | 6.46e-08 | LAMMPS `coul/dsf` uses A&S polynomial `erfc` (~1.5e-7) |
| `coul` (`wolf`) | Wolf (`alpha=0.2`) | NaCl 64 atoms (5) | LAMMPS `coul/wolf` (E) / `Autodiff` (F) | 6.75e-15 | 5.94e-16 | LAMMPS `coul/wolf` uses non-conservative force; F vs Autodiff |
| `uf2` | `Nb.uf3` | Nb BCC 16 atoms (5) | LAMMPS `uf3 2` | 2.65e-12 | 3.20e-14 | |
| `uf3` | `Nb.uf3` | Nb BCC 16 atoms (5) | LAMMPS `uf3 3` | 2.98e-12 | 1.50e-13 | |
| `reaxff` | `ffield.reax.cho` | C/H/O molecules + box (10) | LAMMPS `reaxff` + `qeq/reaxff` | 3.44e-15 | 8.06e-14 | all 14 terms & charges match to 1e-9 |
| `emt` | 7 FCC metals | Cu/Ag/Au/Ni/Al/Pd/Pt (7) | ASE `EMT` | 4.28e-16 | 6.76e-15 | |
| `nequip` | `NequIPGNNModel` | Si diamond 8 atoms (5) | `NequIPCalculator` | 3.47e-18 | 2.05e-16 | |
| `qeq` | Gaussian Ewald / shielded | NaCl 8 atoms (5) / (H2O)2 (5) | `Autodiff` + LAMMPS `qeq/shielded` | 2.66e-15 | 2.80e-15 | stress RMSE 2.24e-16 eV/Å³; charge MAE vs LAMMPS 2.87e-15 e |
| `eem` | Gaussian Ewald / shielded | NaCl 8 atoms (5) / (H2O)2 (5) | `Autodiff` + LAMMPS `qeq/shielded` | 2.66e-15 | 2.80e-15 | stress RMSE 2.24e-16 eV/Å³; charge MAE vs LAMMPS 2.87e-15 e |
| `pqeq` | periodic core-shell Ewald | H2O box 6 atoms (5) | `Autodiff` (analytic vs autodiff) | 5.80e-14 | 1.59e-12 | stress RMSE 3.44e-15 eV/Å³ |

In addition, `DFTD3` (`bj`/`bjm`/`zero`/`zerom`) is verified against
`method="autodiff"` and finite differences for forces and stress across
clusters and periodic cells, `Tersoff` (`tersoff/mod/c`, `Si.tersoff.modc`)
and 2NN `MEAM` $L1_2$ / `delta(i,j)` / `ialloy=1` are verified against live
LAMMPS, and Monte Carlo samplers are verified against equipartition, ideal-gas
$\langle V \rangle$ / $\langle N \rangle$, NVE energy conservation, and LAMMPS
`fix tfmc`.

### Reproducing Offline & Live LAMMPS Verification

```bash
python src/tests-benchmark/bench_lammps_accuracy.py          # offline .npz snapshots
python src/tests-benchmark/bench_lammps_accuracy.py --live   # live LAMMPS binary
pytest -q -m "not slow"                                      # fast suite + offline snapshots
pytest -q -m slow                                            # JAX JIT + live LAMMPS
```

## 2. Bundled Potential Parameter Library (`arrayff.data`)

ArrayFF ships **141 validated parameter files across 11 families** under
`src/arrayff/data/`. File-based potentials resolve exact filenames or
unambiguous stems automatically, or you can query them programmatically:

```python
from arrayff.data import available_kinds, list_potentials, resolve_potential

print("Families:", available_kinds())
print("ReaxFF files:", list_potentials("reaxff"))
path = resolve_potential("Cu_zhou.eam.alloy", "eam")
```

| Family (`kind`) | Files | Examples |
| --- | ---: | --- |
| `adp` | 2 | `AlCu.adp`, `Ni.adp` |
| `dispersion` | 1 | `param_dftd3.npz` (94-element `Z=1–94` Grimme DFT-D3 table) |
| `eam` | 21 | `Cu_zhou.eam.alloy`, `Cu_mishin1.eam.alloy`, `AlCu.eam.alloy`, `AlFe_mm.eam.fs`, `NiAlH_jea.eam.alloy`, `CuAgAuNiPdPt..._Zhou04.eam.alloy` |
| `interlayer` | 11 | `CC.KC`, `CC.KC-full`, `BNCH.ILP`, `BNC_MBD_bulk.ILP`, `CHAu.ILP` |
| `meam` | 9 | `library.meam`, `Cu.meam`, `Ni.meam`, `AlSiMgCuFe.meam`, `MoCoNiVFeAlCr_2nn.meam` |
| `reaxff` | 19 | `ffield.reax.cho`, `ffield.reax.ZnOH`, `AgZnO.ff`, `AuCSOH.ff`, `CuCHO.ff`, `CuSCHO.ff`, `PtO.ff`, `ffield.CeO`, `ffield.reax.NiYSZCHO` |
| `snap` | 54 | `Ta06A`, `Cu_Zuo_JPCA2020`, `Si_Zuo_JPCA2020` (linear & quadratic), `InP_JCPA2020`, `WBe_Wood_PRB2019` |
| `sw` | 4 | `Si.sw`, `GaN.sw`, `CdTe.sw`, `CdTeZnSeHgS0.sw` |
| `tersoff` | 14 | `Si.tersoff`, `Si.tersoff.mod`, `Si.tersoff.modc`, `SiC.tersoff`, `SiC.tersoff.zbl`, `SiC_1990.tersoff`, `BNC.tersoff`, `GaN.tersoff` |
| `uf3` | 1 | `Nb.uf3` |
| `vashishta` | 5 | `SiC.vashishta`, `InP.vashishta`, `SiO.1990.vashishta`, `SiO.1994.vashishta`, `SiO.1997.vashishta` |

## 3. Known Limitations

- **ReaxFF**: the triple-bond switch (integer), masses, hydrogen-bond types,
  and active interaction pairs stay fixed as in the initial `ffield` during
  training. ReaxFF does not expose per-atom energies, and the ReaxFF-LG format
  (`ffield.reax.lg`) is not supported yet. For force-matching training of
  charge parameters (`chi`, `eta`, `gamma`) in `ReaxFFTorch`, enable
  `charge_response="relaxed"`.
- **MEAM**: `ibar=3` is checked against `method="autodiff"` only, not live
  LAMMPS; LAMMPS short-range `zbl`, `erose_form=1`, `mixture_ref_t`, and
  `gsmooth_factor` are not yet implemented.
- **ILP**: currently implements the single-atomic-layer `ilp/graphene/hbn`
  layer-detection and 3-neighbor normal construction; tri-layer TMD potentials
  (`MoS2.ILP`, `TMD.ILP`, requiring `ilp/tmd` 6-neighbor sublayer normals) are
  not yet supported.
- **GCMC (`InsertDeleteMove` with `z_bounds`)**: requires laterally orthogonal
  cells (`cell[0, 2] == cell[1, 2] == 0`) and `z_bounds` strictly inside
  `[0, L_z)` (or `pbc[2] == False`).
- **Composite spec kwargs**: per-component option dicts in `build_potential` /
  `ArrayFFCalculator` / `TorchModel` require canonical registered names (e.g.,
  `dftd3={...}`, not alias `d3={...}`).
- **DFT-D3**: implements two-body Grimme D3 dispersion (`bj`, `bjm`, `zero`,
  `zerom`); the three-body Axilrod-Teller-Muto (ATM) term is not implemented.
- **PQEq**: `relax(tol=1e-12)` is limited by `float64` precision (shell
  gradients can stall between `1e-12` and `5e-12`); some clusters in strong
  external fields do not converge with defaults; the `PQEqTorch` dense vs.
  MINRES sensitivity threshold (`implicit_dense_max_size=128`) is
  hardware-dependent. Prefer `preset="universal"` (103 elements, Naserifar
  2017) or explicit parameters over the 5-element prototype `preset="default"`.
- **Electrostatics boundary conditions**: Ewald/PME solvers in `QEq`, `EEM`,
  and `PQEq` support 0D clusters and 3D periodic cells; mixed 1D/2D periodic
  boundary conditions are not supported for charge equilibration.
- **JAX without `jit`**: per-op dispatch is 3–30× slower than NumPy; always
  pair `backend="jax"` with `jit=True`.
- **EMT**: the cutoff is determined by the largest `s0` in the active table, so
  a custom subset of elements has a smaller cutoff than ASE's full table unless
  `cutoff=` is passed explicitly.
- **`TorchModel(compile=True)`**: CPU compilation latency (4–50 s) only pays
  off over long runs; hitting TorchDynamo's recompile limit falls back to eager
  silently; GPU speedups have not been benchmarked.
