# 势函数与组合势

ArrayFF 内置 **29 种注册势规格**（其中 26 种提供可训练 `*Torch` 模块，另含 `table`/`tabulated` 查表对势、`hybrid` 混合脚本加载器与 `deepmd` 接口）、支持任意外部 ASE 计算器的 `ExternalASEPotential`、加和组合框架 `CompositePotential`，以及位于 `arrayff.data` 中的 **11 家族共 143 个内置标准势文件**。

## 内置势函数族总览

| 类别 | 注册名称（含别名） | 类与可训练模块 | NumPy / Torch / JAX | 解析力/应力 | 逐原子能量 | 批处理 | 核心特性 |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| 对势（Pairwise） | `lj`（`lennard-jones`）、`lj93`、`mie`、`power_repulsion`、`morse`、`buck`（`buckingham`）、`zbl`、`table`（`tabulated`） | `LennardJones`、`LJ93`、`Mie`、`PowerRepulsion`、`Morse`、`Buckingham`、`ZBL`（`*Torch`）、`TabulatedPair` | 是 / 是 / 是 | 是 | 是 | 是 | OpenKIM 118 元素通用 LJ、广义 `(m, n)` Mie 势、软核 `PowerRepulsion` 位阻筛查势、显式原子对表、平滑截断切换、指定元素对 `ZBL(pairs=...)`、LAMMPS `pair_style table`（`LINEAR`/`SPLINE`、`R`/`RSQ`） |
| 嵌入原子势 | `emt`、`eam`（`eam_fs`、`eam/fs`）、`adp` | `EMT`、`EAM`、`ADP`（`*Torch`） | 是 / 是 / 是 | 是 | 是 | 是 | 与 ASE 精确对齐的 EMT、`eam/alloy`（`setfl`）、Finnis-Sinclair `eam/fs`、偶极/四极 `.adp` |
| 键序与角向多体势 | `sw`（`stillinger-weber`）、`tersoff`（`tersoff_mod`、`tersoff_zbl`）、`vashishta`、`meam` | `StillingerWeber`、`Tersoff`、`Vashishta`、`MEAM`（`*Torch`） | 是 / 是 / 是 | 是 | 是 | 是 | 多元素 `.sw`；`.tersoff`/`.tersoff.mod`/`.tersoff.modc`/`.tersoff.zbl`（Devanathan-1998 ZBL 常数）；`.vashishta`；1NN & 2NN MEAM（`fcc`/`bcc`/`hcp`/`dia`/`sc`/`dim`/`b1`/`b2`/`l12`、`nn2=1`、`ialloy`、`delta(i,j)`、`zbl`、`erose_form=0\|1\|2`） |
| 二维层间范德华势 | `kc`（`kolmogorov-crespi`）、`ilp` | `KolmogorovCrespi`、`ILP`（`*Torch`） | 是 / 是 / 是 | 是 | 是 | 否 | LAMMPS `.KC`/`.KC-full` 与 `.ILP`（`ilp/graphene/hbn` 及三原子层 `ilp/tmd` 如 `MoS2.ILP`/`TMD.ILP`），自动分层/亚层推断与法向解析反传 |
| 基组与样条势 | `snap`、`uf2`、`uf3` | `SNAP`、`UF2`、`UF3`（`*Torch`） | 是 / 是 / 是 | 是 | 是 | 是 | 线性/二次/多化学（`chemflag=1`）SNAP（支持 `ignore_missing=True` 用于混合势子集）与三次 B 样条 UF2/UF3，均支持闭式 `ridge_fit` |
| 混合势加载器 | `hybrid` | `load_lammps_hybrid`（`CompositePotential`） | 是 / 是 / 是 | 按子势 | 按子势 | 否 | 解析 LAMMPS `pair_style hybrid/overlay` 势脚本（组合 `zbl`、`snap`、`table` 等，含内置 `W_2940_2017_2_He_JW2013.snap`） |
| 外部 MLIP / ASE | `nequip`、`deepmd`、`ExternalASEPotential` | `NequIP`、`DeepMD`（`*Torch`）、`ExternalASEPotential` | `torch` / `deepmd` / `numpy` | 是 | 是 | `NequIP`: 是 | 编译版 `.nequip.pth` / `NequIPGNNModel`（`arrayff[nequip]`）、DeePMD-kit `.pb`/`.pth`/`.pt2`（`arrayff[deepmd]`）及任意外部 ASE 计算器 |
| 反应力场 | `reaxff` | `ReaxFF`（`ReaxFFTorch`） | 是 / 是 / 是 | 是 | 否 | 否 | 完整 14 项 LAMMPS `ffield` 对齐，`solver_method="auto"`（$N \ge 1536$ 自动切 CSR-CG），`charge_response="frozen" \| "relaxed"` |
| 色散校正 | `dftd3`（`d3`） | `DFTD3`（`DFTD3Torch`） | 是 / 是 / 是 | 是 | 是 | 是 | Grimme **两体** DFT-D3（`bj`/`bjm`/`zero`/`zerom` 四种阻尼、9 组内置预设、94 元素表 `Z=1–94`、含配位数链式解析力/应力） |
| 静电与电荷平衡 | `coul`（`coulomb`）、`qeq`、`eem`、`pqeq` | `Coulomb`、`QEq`、`EEM`、`PQEq`（`*Torch`） | 是 / 是 / 是 | 是 | `dsf`/`wolf` | `dsf`/`wolf` | Direct、Ewald、光滑 PME（$O(N \log N)$）、Wolf/DSF；`QEq`/`EEM` 默认 `solver_method="auto"`（$N \ge 512$ 切 PME+MINRES）；`PQEq(preset="universal")` 103 元素 |

## 重点势函数说明

### Grimme 两体色散校正（`DFTD3` / `d3`）

`DFTD3` 实现两体 Grimme DFT-D3 色散校正，包含配位数（CN）相关的 $C_6$ 插值、平滑截断切换以及含配位数链式求导的闭式解析力与应力：

- **阻尼形式**：`"bj"`（默认）、`"bjm"`、`"zero"`、`"zerom"`。
- **内置 `(damping, functional)` 预设**（`D3_FUNCTIONALS`）：
  - `"bj"`：`pbe`、`rpbe`、`b3lyp`、`pbe0`
  - `"bjm"`：`pbe`
  - `"zero"`：`pbe`、`rpbe`、`b3lyp`
  - `"zerom"`：`pbe`
- 其他泛函可直接传入显式参数 `s6`、`s8`、`a1`、`a2`（用于 `bj`/`bjm`）或 `s6`、`s8`、`rs6`、`rs8`、`alp`（用于 `zero`/`zerom`）。
- 内置 94 元素（`Z=1–94`，H–Pu）参考数据：`arrayff/data/dispersion/param_dftd3.npz`。注意当前不包含三体 Axilrod-Teller-Muto（ATM）项。

### 静电与电荷平衡（`Coulomb`、`QEq`、`EEM`、`PQEq`）

- **固定电荷（`Coulomb` / `coul`）**：支持按元素字典或 `atoms.get_initial_charges()` 指定电荷，提供 `direct`、`ewald`、`pme`（单次 FFT `fixed_charge_lattice`）、`wolf` 与 `dsf`（`coul/dsf` 支持逐原子能量与 `evaluate_batch`）。
- **QEq 与 EEM（`QEq`、`EEM`）**：
  - 核函数：`"shielded"`（默认）、`"gaussian"`（周期 Ewald/PME 推荐）、`"point"`、`ReaxFFShieldedKernel`、`PairGaussianKernel`。
  - 求解器：`solver="auto"` 在周期体系 `len(atoms) >= pme_threshold`（默认 `512`）且使用迭代电荷求解器时自动选用 `PMESolver`（$O(N \log N)$ 三次 B 样条 + 3D `rfftn`/`irfftn`），否则选用 `EwaldSolver`。
  - 线性求解：`solver_method="auto"`（默认）对 $N < 512$ 使用稠密 Cholesky + Schur 补，对 $N \ge 512$ 自动切换至投影 Jacobi 预处理 `"minres"`（周期体系联动 `PMESolver`）；亦可显式指定 `"dense"`、`"cg"` 或 `"minres"`。
  - `charge_response="frozen"`（Hellmann-Feynman，默认）与 `"relaxed"` 在 `QEq`/`EEM` 下给出一致受力。
- **可极化电荷平衡（`PQEq`）**：
  - 实现核-壳高斯模型（Naserifar *et al.* 2017；Kwon *et al.* 2018），支持团簇外加匀强电场 `field`、包络定理闭式解析力/应力、`solver_method="auto"`（N 格点核-核块缓存 Cholesky 分解）以及默认 `ewald_accuracy=1e-10`。
  - 生产计算推荐使用 **`PQEq(preset="universal")`**（103 元素 H–Lr 通用表 `PQEQ_UNIVERSAL_PARAMETERS`，`lam=0.462770`）或显式指定 `chi`、`J`、`radius`、`spring`、`charge`；默认 5 元素 `preset="default"`（`PQEQ_PARAMETERS`）仅作原型参考。

### 反应力场（`ReaxFF`）

完整实现 14 项 LAMMPS `ffield` 能量与解析导数，支持内置 QEq/EEM（`charges="qeq"` / `"eem"`，`solver_method="auto"` 在 `cg_threshold=1536` 及以上自动切至 $O(N)$ 上三角 SciPy-CSR CG）或外挂电荷模型（`charges="none"`，如 `"reaxff+qeq"`）。`charge_response="frozen"`（默认）与 LAMMPS `fix qeq/reaxff` 保持一致；`charge_response="relaxed"` 额外求解一次伴随方程，使受力与总能有限差分完全一致。

## 加和组合势（`CompositePotential`）与 `element_map`

通过 `+` 运算符或 `build_potential("spec1+spec2")` 任意叠加势函数：

- 能量、受力与应力自动累加，电荷由电荷子模型输出；
- 短程子模型自动共享同一张 `NeighborCache`，电荷模型与 ReaxFF 维护独立近邻表；
- 色散校正（`dftd3`/`d3`）与电荷平衡（`qeq`、`eem`、`pqeq`、`coul`）可无缝叠加到经典势、反应力场（`"reaxff+d3"`）或外部 ASE/`NequIP` 势（`"nequip+d3"`）；`ExternalASEPotential` 为后端无关组件，可在任意组合势中自由混搭；
- 向 `build_potential`、`ArrayFFCalculator`、`TorchModel` 或 `export_targets` 传入分组件参数字典时，规范注册名与注册别名均可自动路由（如 `dftd3={...}` 或 `d3={...}`、`buck={...}` 或 `buckingham={...}`、`coul={...}` 或 `coulomb={...}`）；若同时传入同一组件的规范名与别名则抛出 `ValueError`；
- 所有内置模型及 `*Torch` 模块均支持 `element_map`，可将非标准 LAMMPS 物种标签（如 `"Si1"`、`"Si(D)"`、`"C_g"`）映射至原子序数。

具体示例与精度数据请参阅 [势函数调用示例](../examples/models.md) 与 [验证精度与内置势库](validation-and-data.md)。
