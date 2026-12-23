# 蒙特卡洛采样（`arrayff.mc`）

`arrayff.mc` 提供正则、等温等压、微正则、巨正则以及力偏置/时间戳蒙特卡洛采样器，与 ASE `Atoms`、`FixAtoms` 约束、轨迹格式及任意内置或外部 ASE 计算器原生集成。

## 支持系综与采样器

所有采样器均继承自 `ase.optimize.optimize.Dynamics`（`run()`、`irun()`、`attach()`、`trajectory=`、`logfile=`），运行后返回包含能量、体积、原子数、接受率及（tfMC）物理模拟时间的 `MCRunResult`。

- **`NVT`**：正则系综 Metropolis 采样（支持单原子位移、化学交换、力偏置与时间戳移动）。
- **`NPT`**：等温等压系综采样（原子移动与对数体积试探 `VolumeMove`，要求三维周期边界）。
- **`NVE`**：微正则系综 Creutz demon 采样（`demon_energy`）。
- **`GrandCanonical`（GCMC）**：开放体系表面吸脱附采样，支持 `InsertDeleteMove`、`z_bounds` 垂直交换窗口（兼容倾斜晶胞）、全胞 `min_n`/`max_n` 边界约束、多物种独立 `chemical_potential` / `thermal_de_broglie`，并通过 ASE `FixAtoms` 保护基底原子。

直接传入任意第三方 ASE `Calculator` 时，采样器会自动使用 `ExternalASEPotential` 包装并维护独立缓冲结构，避免破坏外部计算器内部缓存。

## 试探移动（Trial Moves）

- **`DisplacementMove`**：支持立方（`shape="cube"`，默认）与球形（`shape="sphere"`）单原子位移，自动遵循 `FixAtoms` 约束。
- **`SwapMove`**：支持 `distinct_species=True`、对截断距离 `cutoff`、`bonded_only=True`（异种近邻成键原子对交换）、`FixAtoms` 保护及精确的 Hastings `log_bias` 因子。
- **`VolumeMove`** 与 **`InsertDeleteMove`**：在接收或拒绝试探全过程中严格保持 `FixAtoms`、`masses`、`initial_charges`、自定义逐原子数组与原子顺序不变。

## 局域能量加速（`LocalEnergy`）

对于支持逐原子能量的势函数（`LJ`、`EMT`、`EAM`、`MEAM`、`SW`、`Tersoff`、`SNAP`、`UF3`、`DFTD3` 等），单原子 `DisplacementMove` 与 `SwapMove` 会自动通过 `LocalEnergy` 仅重算缓存近邻表上受影响的局域原子簇：

- 2,048 原子 Cu 超胞（NumPy）单步 MC 仅需 **1.44 ms**（EMT）、**2.02 ms**（MEAM）或 **2.75 ms**（EAM）；
- 当受影响局域邻域超过体系总原子数的一半，或使用依赖组分的 `EMT(asap_cutoff=True)` 时，自动回退至整胞求值。

## 力偏置（fbMC）与时间戳蒙特卡洛（tfMC）

- **`ForceBiasMove(delta, lambda_=0.5)`**：实现 Neyts & Bogaerts (2013) 集体力偏置移动，支持 `"uniform"` 与严格细致平衡 `"metropolis"` 接受准则，并复用已接受步的受力用于下一步提议；
- **`TimeStampedMove(delta, mass_exponent=0.5)`**：实现 Mees *et al.* (2012) tfMC 算法（Eqs. 11, 23–26），按质量标度最大位移 $\Delta_i = \Delta (m_{\min}/m_i)^{\alpha}$（默认 `mass_exponent=0.5`；设为 `0.25` 对应 Bal & Neyts 谐振曲率标度），并按平均物理步长 $\langle \Delta t \rangle = (\Delta / 3) \sqrt{\pi m_{\min} / (2 k_B T)}$ 在 `result.time` 中以 **ASE 内部时间单位**（$\text{\AA}\sqrt{\text{u}/\text{eV}} \approx 10.1805\,\text{fs}$；除以 `1000.0 * ase.units.fs` 即换算为皮秒 `ps`）累积物理模拟时间（Metropolis 拒绝步自动回滚时间）。

具体可运行示例与 Cu(001) tfMC / Ni(111) GCMC–MD 算例请参见 [蒙特卡洛示例](../examples/monte-carlo.md) 与 [科研完整教程](../examples/tutorials.md)。
