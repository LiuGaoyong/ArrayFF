# 势函数与组合势

ArrayFF 内置 20 余种经典力场、反应力场、层间范德华势、色散校正、电荷平衡与机器学习势，直接兼容标准 LAMMPS 势文件格式，提供开箱即用的内置势文件库（`arrayff.data`）、解析力/应力、自动微分对照与 PyTorch 可训练封装。

## 内置势函数族总览

| 类别 | 注册名称（Spec） | 核心特性 |
| --- | --- | --- |
| 对势（Pairwise） | `lj`、`lj93`、`morse`、`buck`、`zbl` | OpenKIM 118 元素通用 LJ、显式原子对表、平滑截断切换 |
| 嵌入原子势 | `emt`、`eam`、`adp` | 与 ASE 精确对齐的 EMT、`eam/alloy`（`setfl`）、Finnis-Sinclair `eam/fs`、偶极/四极 ADP |
| 键序与角向多体势 | `sw`、`tersoff`、`vashishta`、`meam` | 多元素 SW、Tersoff（`mod`/`zbl`）、Vashishta、1NN 与 2NN MEAM |
| 二维层间范德华势 | `kc`、`ilp` | `kolmogorov/crespi/full`/`z` 与 `ilp/graphene/hbn`，自动分层与法向解析反传 |
| 基组与机器学习势 | `snap`、`uf2`、`uf3`、`nequip` | 线性/二次/多化学 SNAP（`ridge_fit`）、三次 B 样条 UF2/UF3、外部 NequIP 适配 |
| 反应力场 | `reaxff` | 完整 14 项 LAMMPS `ffield` 精度对齐、`auto` 稠密/CSR-CG QEq、冻结/弛豫电荷力 |
| 色散校正 | `dftd3` / `d3` | Grimme D3（`bj`/`bjm`/`zero`/`zerom`）+ 可选 ATM 三体项、内置 95 元素参数表 |
| 静电与电荷平衡 | `coul`、`qeq`、`eem`、`pqeq` | Direct、Ewald、光滑 PME（$O(N \log N)$）、Wolf/DSF、`auto` Cholesky/MINRES、103 元素通用 PQEq |

## 加和组合势（`CompositePotential`）

支持通过 `+` 运算符或 `build_potential("spec1+spec2")` 任意叠加势函数：

- 能量、受力与应力自动累加；
- 短程子模型自动共享同一张 `NeighborCache`；
- 色散校正（`dftd3`）与电荷平衡（`qeq`、`eem`、`pqeq`、`coul`）可无缝叠加到经典势、反应力场（`reaxff+d3`）或外部 ASE/NequIP 势（`nequip+d3`）；
- 所有内置模型及 `*Torch` 模块均支持 `element_map`，可映射非标准化学标签（如 `"Si1"`、`"C_g"`）。

具体可运行代码请参见 [势函数调用示例](../examples/models.md)。
