# Potentials & Composites

ArrayFF implements over 20 interatomic potentials with LAMMPS-compatible file
readers, bundled parameter libraries (`arrayff.data`), closed-form analytic
forces/stress, automatic differentiation parity, and PyTorch trainable wrappers.

## Built-In Potential Families

| Category | Spec Names | Key Features |
| --- | --- | --- |
| Pairwise | `lj`, `lj93`, `morse`, `buck`, `zbl` | OpenKIM 118-element shifted LJ, pair tables, smooth switching |
| Embedded Atom | `emt`, `eam`, `adp` | ASE-exact EMT, `eam/alloy` (`setfl`), Finnis-Sinclair `eam/fs`, dipole/quadrupole ADP |
| Bond-Order & Angular | `sw`, `tersoff`, `vashishta`, `meam` | Multi-element SW, Tersoff (`mod`/`zbl`), Vashishta, 1NN & 2NN MEAM |
| 2D Interlayer | `kc`, `ilp` | `kolmogorov/crespi/full`/`z` and `ilp/graphene/hbn` with analytic normal backprop |
| Basis & MLIP | `snap`, `uf2`, `uf3`, `nequip` | Linear/quadratic/chem SNAP (`ridge_fit`), clamped B-spline UF2/UF3, external NequIP |
| Reactive | `reaxff` | Full 14-term LAMMPS `ffield` parity, `auto` dense/CSR-CG QEq, frozen/relaxed forces |
| Dispersion | `dftd3` / `d3` | Grimme D3 (`bj`/`bjm`/`zero`/`zerom`) + optional ATM 3-body, 95-element tables |
| Electrostatics | `coul`, `qeq`, `eem`, `pqeq` | Direct, Ewald, Smooth PME ($O(N \log N)$), Wolf/DSF, `auto` Cholesky/MINRES, 103-element universal PQEq |

## Additive Composition (`CompositePotential`)

Combine any potentials via `+` or `build_potential("spec1+spec2")`:

- Energies, forces, and stresses sum automatically.
- Short-range models share one `NeighborCache`.
- Dispersion (`dftd3`) and electrostatics (`qeq`, `eem`, `pqeq`, `coul`) compose
  seamlessly with classical, reactive (`reaxff+d3`), or external ASE/NequIP
  potentials (`nequip+d3`).
- Non-chemical LAMMPS species labels (e.g. `"Si1"`, `"C_g"`) are supported via
  `element_map`.

See [Potential Models Examples](../examples/models.md) for runnable snippets.
