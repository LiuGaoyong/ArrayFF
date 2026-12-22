# Potentials & ASE Interface

## Registry & Spec Builder

::: arrayff.models.registry
    options:
      members:
        - available_potentials
        - build_potential
        - get_potential
        - parse_spec
        - register_potential

## Base & Composite Potentials

::: arrayff.models.base.Potential
::: arrayff.models.composite.CompositePotential

## ASE Calculator

::: arrayff.interfaces.ase.ArrayFFCalculator

## Representative Short-Range, Many-Body & Dispersion Models

::: arrayff.models.pairwise.lj.LennardJones
::: arrayff.models.pairwise.morse.Morse
::: arrayff.models.pairwise.buck.Buckingham
::: arrayff.models.pairwise.zbl.ZBL
::: arrayff.models.emt.emt.EMT
::: arrayff.models.eam.eam.EAM
::: arrayff.models.meam.meam.MEAM
::: arrayff.models.sw.StillingerWeber
::: arrayff.models.tersoff.Tersoff
::: arrayff.models.reaxff.ReaxFF
::: arrayff.models.dispersion.DFTD3

## Charge & Electrostatic Models

::: arrayff.models.electrostatics.fixed.Coulomb
::: arrayff.models.electrostatics.QEq
::: arrayff.models.electrostatics.EEM
::: arrayff.models.electrostatics.PQEq
