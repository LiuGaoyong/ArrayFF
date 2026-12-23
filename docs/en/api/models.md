# Potentials & ASE Interface

## Registry & Spec Builder

::: arrayff.models.registry
    options:
      members:
        - available_potentials
        - build_potential
        - canonical_name
        - get_potential
        - parse_spec
        - register_potential

## Base, Composite, Hybrid & External Adapters

::: arrayff.models.base.Potential
::: arrayff.models.composite.CompositePotential
::: arrayff.models.hybrid.load_lammps_hybrid
::: arrayff.models.external.base.ExternalASEPotential
::: arrayff.models.external.nequip.NequIP

## ASE Calculator

::: arrayff.interfaces.ase.ArrayFFCalculator

## Pairwise Potentials

::: arrayff.models.pairwise.lj.LennardJones
::: arrayff.models.pairwise.lj93.LennardJones93
::: arrayff.models.pairwise.morse.Morse
::: arrayff.models.pairwise.buck.Buckingham
::: arrayff.models.pairwise.zbl.ZBL
::: arrayff.models.pairwise.table.TabulatedPair

## Embedded-Atom, Bond-Order & Angular Potentials

::: arrayff.models.emt.emt.EMT
::: arrayff.models.eam.eam.EAM
::: arrayff.models.adp.adp.ADP
::: arrayff.models.sw.StillingerWeber
::: arrayff.models.tersoff.Tersoff
::: arrayff.models.vashishta.vashishta.Vashishta
::: arrayff.models.meam.meam.MEAM

## 2D Interlayer, Basis, Reactive & Dispersion Potentials

::: arrayff.models.interlayer.kc.KolmogorovCrespi
::: arrayff.models.interlayer.ilp.ILP
::: arrayff.models.snap.snap.SNAP
::: arrayff.models.snap.fit.ridge_fit
::: arrayff.models.uf.uf3.UF2
::: arrayff.models.uf.uf3.UF3
::: arrayff.models.uf.fit
    options:
      members:
        - ridge_fit
        - template
::: arrayff.models.reaxff.ReaxFF
::: arrayff.models.dispersion.DFTD3

## Charge & Electrostatic Models

::: arrayff.models.electrostatics.fixed.Coulomb
::: arrayff.models.electrostatics.QEq
::: arrayff.models.electrostatics.EEM
::: arrayff.models.electrostatics.PQEq
