# Potentials & Composites

ArrayFF implements **29 registered potential specs** (26 with trainable
`*Torch` modules, plus `table`/`tabulated`, `hybrid`, and `deepmd`), `ExternalASEPotential`
for arbitrary ASE calculators, `CompositePotential` for additive composition,
and **143 bundled parameter files across 11 families** under `arrayff.data`.

## Built-In Potential Families

| Category | Spec (`aliases`) | Class / Torch Module | NumPy / Torch / JAX | Analytic F/σ | Per-Atom E | Batched | Key Features |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| Pairwise | `lj` (`lennard-jones`), `lj93`, `mie`, `power_repulsion`, `morse`, `buck` (`buckingham`), `zbl`, `table` (`tabulated`) | `LennardJones`, `LJ93`, `Mie`, `PowerRepulsion`, `Morse`, `Buckingham`, `ZBL` (`*Torch`), `TabulatedPair` | yes / yes / yes | yes | yes | yes | OpenKIM 118-element shifted LJ, generalized `(m, n)` Mie, soft-core `PowerRepulsion`, pair tables, smooth switching, pair-scoped `ZBL(pairs=...)`, LAMMPS `pair_style table` (`LINEAR`/`SPLINE`, `R`/`RSQ`) |
| Embedded Atom | `emt`, `eam` (`eam_fs`, `eam/fs`), `adp` | `EMT`, `EAM`, `ADP` (`*Torch`) | yes / yes / yes | yes | yes | yes | ASE-exact EMT, `eam/alloy` (`setfl`), Finnis-Sinclair `eam/fs`, dipole/quadrupole `.adp` |
| Bond-Order & Angular | `sw` (`stillinger-weber`), `tersoff` (`tersoff_mod`, `tersoff_zbl`), `vashishta`, `meam` | `StillingerWeber`, `Tersoff`, `Vashishta`, `MEAM` (`*Torch`) | yes / yes / yes | yes | yes | yes | Multi-element `.sw`; `.tersoff`, `.tersoff.mod`, `.tersoff.modc`, `.tersoff.zbl` (Devanathan-1998 ZBL); `.vashishta`; 1NN & 2NN MEAM (`fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12`, `nn2=1`, `ialloy`, `delta(i,j)`, `zbl`, `erose_form=0\|1\|2`) |
| 2D Interlayer | `kc` (`kolmogorov-crespi`), `ilp` | `KolmogorovCrespi`, `ILP` (`*Torch`) | yes / yes / yes | yes | yes | no | LAMMPS `.KC`/`.KC-full` & `.ILP` (`ilp/graphene/hbn` & tri-layer `ilp/tmd` `MoS2.ILP`/`TMD.ILP`), automatic layer/sublayer detection & analytic normal backprop |
| Basis & MLIP | `snap`, `uf2`, `uf3` | `SNAP`, `UF2`, `UF3` (`*Torch`) | yes / yes / yes | yes | yes | yes | Linear/quadratic/multi-chem (`chemflag=1`) SNAP (`ignore_missing=True` for partial hybrid scripts) & clamped B-spline UF2/UF3, both with closed-form `ridge_fit` |
| Hybrid Loader | `hybrid` | `load_lammps_hybrid` (`CompositePotential`) | yes / yes / yes | per-part | per-part | no | Parses LAMMPS `pair_style hybrid/overlay` scripts combining `zbl`, `snap`, `table`, etc. (including `W_2940_2017_2_He_JW2013.snap`) |
| External MLIP / ASE | `nequip`, `deepmd`, `ExternalASEPotential` | `NequIP`, `DeepMD` (`*Torch`), `ExternalASEPotential` | `torch` / `deepmd` / `numpy` | yes | yes | `NequIP`: yes | Compiled `.nequip.pth` / `NequIPGNNModel` (`arrayff[nequip]`), DeePMD-kit `.pb`/`.pth`/`.pt2` (`arrayff[deepmd]`), and any external ASE `Calculator` via detached `Atoms` buffers |
| Reactive | `reaxff` | `ReaxFF` (`ReaxFFTorch`) | yes / yes / yes | yes | no | no | Full 14-term LAMMPS `ffield` parity, `solver_method="auto"` (CSR-CG at $N \ge 1536$), `charge_response="frozen" \| "relaxed"` |
| Dispersion | `dftd3` (`d3`) | `DFTD3` (`DFTD3Torch`) | yes / yes / yes | yes | yes | yes | Grimme **two-body** DFT-D3 with `bj`/`bjm`/`zero`/`zerom` damping, 9 built-in presets, 94-element table (`Z=1–94`), CN chain-rule forces/stress |
| Electrostatics | `coul` (`coulomb`), `qeq`, `eem`, `pqeq` | `Coulomb`, `QEq`, `EEM`, `PQEq` (`*Torch`) | yes / yes / yes | yes | `dsf`/`wolf` | `dsf`/`wolf` | Direct, Ewald, Smooth PME ($O(N \log N)$), Wolf/DSF; `QEq`/`EEM` `solver_method="auto"` (PME + MINRES at $N \ge 512$); `PQEq(preset="universal")` 103 elements |

## Highlights by Potential Family

### Grimme Two-Body Dispersion (`DFTD3` / `d3`)

`DFTD3` implements two-body Grimme DFT-D3 dispersion with coordination-number
(CN) interpolation of $C_6$ coefficients, smooth cutoffs, and closed-form
analytic forces and stress (including all CN chain-rule terms).

- **Damping variants**: `"bj"` (default), `"bjm"`, `"zero"`, `"zerom"`.
- **Built-in `(damping, functional)` presets** (`D3_FUNCTIONALS`):
  - `"bj"`: `pbe`, `rpbe`, `b3lyp`, `pbe0`
  - `"bjm"`: `pbe`
  - `"zero"`: `pbe`, `rpbe`, `b3lyp`
  - `"zerom"`: `pbe`
- Other DFT functionals are supported by passing explicit `s6`, `s8`, `a1`,
  `a2` (for `bj`/`bjm`) or `s6`, `s8`, `rs6`, `rs8`, `alp` (for `zero`/`zerom`).
- Bundled 94-element (`Z=1–94`, H–Pu) reference data:
  `arrayff/data/dispersion/param_dftd3.npz`. Note that three-body
  Axilrod-Teller-Muto (ATM) dispersion is not implemented.

### Electrostatics & Charge Equilibration (`Coulomb`, `QEq`, `EEM`, `PQEq`)

- **Fixed charges (`Coulomb` / `coul`)**: per-element mapping or
  `atoms.get_initial_charges()`, supporting `direct`, `ewald`, `pme`
  (single-FFT `fixed_charge_lattice`), `wolf`, and `dsf` (`coul/dsf`, with
  per-atom energies and `evaluate_batch`).
- **QEq & EEM (`QEq`, `EEM`)**:
  - Kernels: `"shielded"` (default), `"gaussian"` (recommended for periodic
    Ewald/PME), `"point"`, `ReaxFFShieldedKernel`, `PairGaussianKernel`.
  - Solvers: `solver="auto"` chooses `PMESolver` ($O(N \log N)$ cubic B-spline
    + 3D `rfftn`/`irfftn`) when `len(atoms) >= pme_threshold` (default `512`)
    with an iterative charge solver, and `EwaldSolver` otherwise.
  - Charge solve: `solver_method="auto"` (default) uses dense Cholesky + Schur
    complement for $N < 512$ and switches to projected Jacobi-preconditioned
    `"minres"` (paired with `PMESolver` on periodic cells) for $N \ge 512$;
    explicit `"dense"`, `"cg"`, and `"minres"` are also available.
  - `charge_response="frozen"` (Hellmann-Feynman, default) or `"relaxed"`
    give identical forces for `QEq`/`EEM`.
- **Polarizable QEq (`PQEq`)**:
  - Core–shell Gaussian electrostatics (Naserifar *et al.* 2017; Kwon *et al.*
    2018) with harmonic core–shell springs, uniform external `field` support on
    clusters, envelope-theorem analytic forces/stress, `solver_method="auto"`
    (cached Cholesky on the N-site core–core block), and default
    `ewald_accuracy=1e-10`.
  - Pass **`PQEq(preset="universal")`** for the 103-element universal table
    (`PQEQ_UNIVERSAL_PARAMETERS`, H–Lr, `lam=0.462770`) or pass explicit
    per-element `chi`, `J`, `radius`, `spring`, `charge`. The 5-element
    `preset="default"` (`PQEQ_PARAMETERS`) is a lightweight prototype table.

### ReaxFF (`ReaxFF`)

Full 14-term LAMMPS `ffield` implementation supporting built-in QEq/EEM
(`charges="qeq"` / `"eem"`, `solver_method="auto"` switching to $O(N)$
upper-triangular SciPy-CSR CG at `cg_threshold=1536`) or external charge models
(`charges="none"`, e.g. `"reaxff+qeq"`). `charge_response="frozen"` (default)
matches LAMMPS `fix qeq/reaxff`; `charge_response="relaxed"` adds the adjoint
charge-response force matching exact finite differences of the total energy.

## Additive Composition (`CompositePotential`) & `element_map`

Combine any potentials via `+` or `build_potential("spec1+spec2")`:

- Energies, forces, and stresses sum automatically; charges come from the
  charge component.
- Short-range models share one `NeighborCache`; charge models and ReaxFF retain
  their own tables.
- Dispersion (`dftd3`/`d3`) and electrostatics (`qeq`, `eem`, `pqeq`, `coul`)
  compose seamlessly with classical, reactive (`"reaxff+d3"`), or external
  ASE/`NequIP` potentials (`"nequip+d3"`). `ExternalASEPotential` is marked
  backend-agnostic so it composes cleanly inside any composite.
- Per-component keyword dictionaries passed to `build_potential`,
  `ArrayFFCalculator`, `TorchModel`, or `export_targets` accept both canonical
  registered names and registered aliases (e.g., `dftd3={...}` or `d3={...}`,
  `buck={...}` or `buckingham={...}`, `coul={...}` or `coulomb={...}`); passing
  both a canonical name and its alias for the same component raises
  `ValueError`.
- Every built-in potential and `*Torch` module supports `element_map` to map
  non-chemical LAMMPS labels (e.g. `"Si1"`, `"Si(D)"`, `"C_g"`) onto atomic
  numbers.

See [Potential Models Examples](../examples/models.md) and
[Validation & Bundled Data](validation-and-data.md).
