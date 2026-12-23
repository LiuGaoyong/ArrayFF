# Monte Carlo Sampling (`arrayff.mc`)

`arrayff.mc` provides canonical, isobaric, microcanonical, grand-canonical, and
force-bias Monte Carlo samplers integrated directly with ASE `Atoms`,
constraints (`FixAtoms`), trajectories, and any built-in or external ASE
calculator.

## Ensembles & Samplers

All samplers subclass `ase.optimize.optimize.Dynamics` (`run()`, `irun()`,
`attach()`, `trajectory=`, `logfile=`) and return an `MCRunResult` containing
sampled energies, volumes, atom counts, acceptance ratios, and (for tfMC)
simulated elapsed times.

- **`NVT`**: Canonical Metropolis sampling (displacement, swap, force-bias, or
  time-stamped moves).
- **`NPT`**: Isothermal–isobaric sampling combining atomic moves with
  logarithmic volume scaling (`VolumeMove`; requires 3D periodic boundaries).
- **`NVE`**: Microcanonical Creutz demon sampling (`demon_energy`).
- **`GrandCanonical` (GCMC)**: Open-system adsorption/desorption with
  `InsertDeleteMove`, `z_bounds` exchange windows (including tilted cells),
  total-cell `min_n`/`max_n` invariants, per-species `chemical_potential` /
  `thermal_de_broglie`, and substrate protection via `FixAtoms`.

Passing any external ASE `Calculator` wraps it automatically in
`ExternalASEPotential` with a detached work buffer so internal calculator
caches are preserved.

## Trial Moves

- **`DisplacementMove`**: Cubic (`shape="cube"`, default) or spherical
  (`shape="sphere"`) single-atom trial displacements respecting `FixAtoms`.
- **`SwapMove`**: Chemical species swaps supporting `distinct_species=True`,
  distance `cutoff`, `bonded_only=True` (heteronuclear neighbor pairs),
  `FixAtoms` protection, and exact Hastings `log_bias` factors.
- **`VolumeMove`** & **`InsertDeleteMove`**: Preserve `FixAtoms`, `masses`,
  `initial_charges`, custom per-atom arrays, and exact atom ordering across
  accepted and rejected trials.

## Local Energy Acceleration (`LocalEnergy`)

For single-atom `DisplacementMove` and `SwapMove` trials on potentials that
provide per-atom energies (`LJ`, `EMT`, `EAM`, `MEAM`, `SW`, `Tersoff`, `SNAP`,
`UF3`, `DFTD3`, etc.), `LocalEnergy` evaluates only the affected local cluster
on the cached neighbor list:

- On a 2,048-atom Cu supercell (NumPy), one MC trial takes **1.44 ms** (EMT),
  **2.02 ms** (MEAM), or **2.75 ms** (EAM).
- Automatically falls back to full-cell evaluation when the moved neighborhood
  exceeds half the system size, or for composition-dependent `EMT(asap_cutoff=True)`.

## Force-Bias (fbMC) & Time-Stamped MC (tfMC)

- **`ForceBiasMove(delta, lambda_=0.5)`** implements Neyts & Bogaerts (2013)
  collective force-biased displacements with either `"uniform"` or exact
  `"metropolis"` acceptance, reusing accepted forces for the next proposal.
- **`TimeStampedMove(delta, mass_exponent=0.5)`** implements Mees *et al.*
  (2012) tfMC (Eqs. 11 and 23–26) with mass-scaled maximum displacements
  $\Delta_i = \Delta (m_{\min}/m_i)^{\alpha}$ (default `mass_exponent=0.5`;
  set `mass_exponent=0.25` for Bal & Neyts harmonic-curvature scaling) and
  mean physical timestep
  $\langle \Delta t \rangle = (\Delta / 3) \sqrt{\pi m_{\min} / (2 k_B T)}$
  accumulated in `result.time` in **ASE internal time units**
  ($\text{\AA}\sqrt{\text{u}/\text{eV}} \approx 10.1805\,\text{fs}$; divide by
  `1000.0 * ase.units.fs` to convert to picoseconds) and rolled back cleanly on
  rejected Metropolis trials.

See [Monte Carlo Workflows](../examples/monte-carlo.md) and
[Research Tutorials](../examples/tutorials.md) for runnable examples and
Cu(001) tfMC / Ni(111) GCMC–MD studies.
