# Monte Carlo Sampling (`arrayff.mc`)

`arrayff.mc` provides canonical, isobaric, microcanonical, grand-canonical, and
force-bias Monte Carlo samplers integrated directly with ASE `Atoms`,
constraints (`FixAtoms`), and trajectories.

## Ensembles & Samplers

- **`NVT`**: Canonical Metropolis sampling (displacement, swap, force-bias, or
  time-stamped moves).
- **`NPT`**: Isothermal–isobaric sampling combining atomic moves with
  logarithmic volume scaling (`VolumeMove`).
- **`NVE`**: Microcanonical Creutz demon sampling (`demon_energy`).
- **`GrandCanonical` (GCMC)**: Open-system adsorption/desorption with
  `InsertDeleteMove`, `z_bounds` exchange windows, per-species
  `chemical_potential` / `thermal_de_broglie`, and substrate protection via
  `FixAtoms`.

## Local Energy Acceleration (`LocalEnergy`)

For single-atom `DisplacementMove` and `SwapMove` trials on potentials that
provide per-atom energies (`LJ`, `EMT`, `EAM`, `MEAM`, `SW`, `Tersoff`, `SNAP`,
`UF3`, `DFTD3`, etc.), `LocalEnergy` evaluates only the affected local cluster
on the cached neighbor list:

- On a 2,048-atom Cu supercell (NumPy), one MC trial takes **1.44 ms** (EMT),
  **2.02 ms** (MEAM), or **2.75 ms** (EAM).
- Automatically falls back to full-cell evaluation when the moved neighborhood
  exceeds half the system size.

## Force-Bias (fbMC) & Time-Stamped MC (tfMC)

- **`ForceBiasMove(delta, lambda_=0.5)`** implements Neyts & Bogaerts (2013)
  collective force-biased displacements with either `"uniform"` or exact
  `"metropolis"` acceptance, reusing accepted forces for the next proposal.
- **`TimeStampedMove(delta)`** implements Mees *et al.* (2012) tfMC with
  mass-scaled displacements $(m_{\min}/m)^{1/4}$ and physical time accumulation
  recorded in `result.time`.

See [Monte Carlo Workflows](../examples/monte-carlo.md) for complete examples.
