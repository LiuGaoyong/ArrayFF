# Monte Carlo (`arrayff.mc`)

## Samplers

::: arrayff.mc.samplers
    options:
      members:
        - MonteCarlo
        - NVT
        - NPT
        - NVE
        - GrandCanonical

## Trial Moves

::: arrayff.mc.moves
    options:
      members:
        - DisplacementMove
        - SwapMove
        - VolumeMove
        - InsertDeleteMove
        - thermal_de_broglie

## Force-Bias & Time-Stamped Moves

::: arrayff.mc.force_bias
    options:
      members:
        - ForceBiasMove
        - TimeStampedMove

## Local Energy & Observables

::: arrayff.mc.local.LocalEnergy
::: arrayff.mc.observables.MCRunResult
