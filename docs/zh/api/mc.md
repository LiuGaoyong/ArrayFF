# 蒙特卡洛模块（`arrayff.mc`）

## 系综采样器

::: arrayff.mc.samplers
    options:
      members:
        - MonteCarlo
        - NVT
        - NPT
        - NVE
        - GrandCanonical

## 基础采样移动

::: arrayff.mc.moves
    options:
      members:
        - DisplacementMove
        - SwapMove
        - VolumeMove
        - InsertDeleteMove
        - thermal_de_broglie

## 力偏置（fbMC）与时间戳（tfMC）移动

::: arrayff.mc.force_bias
    options:
      members:
        - ForceBiasMove
        - TimeStampedMove

## 局域能量加速与观测量结果

::: arrayff.mc.local.LocalEnergy
::: arrayff.mc.observables.MCRunResult
