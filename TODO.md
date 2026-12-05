# TODO

记录尚未实施的计划和已知限制。本文件只是设计文档，不代表已经实现。
已完成并移出本文件的项：MEAM 解析力与应力、PQEq 力对参数的隐式微分、PQEq relax 停滞。

## ReaxFF 解析力与应力

### 动机

ReaxFF 只有自动微分力。"能量加力"耗时除以"只算能量"耗时的实测倍数（float64，热缓存）：

- 乙醇（9 原子）：numpy 6.8，torch 3.9；
- 乙醇复制成 3x3x3（243 原子）：numpy 3.4，torch 2.2；
- 作为参照，MEAM 改为解析力后约为 1.4-1.5，EAM 为 1.4。

小体系的高倍数主要来自 autograd 逐个操作的 Python 开销。预计收益：numpy 下乙醇能量加力从约 7 ms
降到 2 ms 左右。

### 做法

参照 LAMMPS 和本仓库 MEAM 的做法（[src/arrayff/models/meam/meam.py](src/arrayff/models/meam/meam.py)
的 `_meam_gradient`）：先求能量对边向量的梯度 `dE/d(edge vector)`，最后统一散射成原子力和
virial。代码全部通过 `do` 写，torch 下对参数仍然可微。`method="autodiff"` 保留作对照。

分项实现（[src/arrayff/models/reaxff/](src/arrayff/models/reaxff/)）：

- 3a 回传框架：`bond_state` 额外返回校正链的偏导；累加 `dE/dBO_ij`（sigma、pi、pi-pi）和
  `dE/dDelta_i`，对应 LAMMPS 的 `Cdbo` / `CdDelta`；依次经 f1、f4、f5 回到 `BO'`，再回到边。
- 3b 键能、孤对电子、过配位、欠配位：只依赖 `BO` 和 `Delta`。
- 3c vdW 和库仑：taper 的径向导数；库仑在固定电荷下求导。
- 3d 键角、惩罚、coalition：三元组上的几何导数，加 `BO` 和 `Delta` 的贡献。
- 3e 二面角、共轭：四元组上对 `omega` 和两个夹角求导，加 `BO` 的贡献。
- 3f 氢键，然后切换 `capabilities`。

每个子阶段：已完成分项的力与 autodiff 一致到 1e-9，并对照 LAMMPS 的 `reference.npz`。
达不到精度就不切换 `capabilities`。

## 性能

- **autograd 索引取值的反向**：numpy 下 autodiff 的反向用 `np.add.at`，占 ReaxFF 力路径约 13%-18%。
  仿照 [src/arrayff/core/dispatch.py](src/arrayff/core/dispatch.py) 的 `_autograd_segment_sum`，
  给整数索引取值加一个反向用 `bincount` 的 primitive。
- **训练耗时**：ReaxFF 训练时约 70% 的时间在 torch 反向传播里；邻居表和参数表已缓存
  （`TorchModel.cache_structures`、`ReaxFFTorch._shared_tables`），本身不是瓶颈。
  要再快需要 ReaxFF 解析力，或对 `TorchModel` 的前向用 `torch.compile`。
- **jit 下力和应力仍是两次反向**：[src/arrayff/engine/evaluator.py](src/arrayff/engine/evaluator.py)
  中 `jit=True` 时 autodiff 的力和应力分开计算。
- **跑分子动力学**：MD 优先用 torch 后端加 `jit=True`，实测比 numpy 快约 2.4 倍（ReaxFF、MEAM）。
- **PQEq**：
  - relax 只在 numpy 上运行，torch 和 jax 每次调用都要来回转换数据；
  - `site_skin` 默认是 0，2N 位点邻居表每次迭代都重建。设为 0.5 时 32 原子周期胞的 relax 从
    0.114 s 降到 0.074 s，能量差约 5e-7 eV；默认值是否改成正数需要决定；
  - 应力由 18 次有限应变能量计算得到，每次都重建 Coulomb 矩阵；
  - 隐式微分（`PQEqTorch(implicit=True)`）每个结构构造稠密 `4N x 4N` Hessian 并做一次 `O(N^3)`
    求解。大结构训练应改成伴随向量加 Hessian-vector product 的 CG。

## 已知限制

- **MEAM**：`ibar=3` 和 `ibar=-5` 的 `G(Gamma)` 解析导数没有测试（库中 Cu 为 0、Ni 为 1）。
  `_meam_gradient` 与 `per_atom_energy` 是两份前向代码，改一处时要同步另一处
  （`test_analytic_forces_and_stress_match_autodiff` 会发现不一致）。
- **PQEqTorch**：`radius` 不是可训练参数。`relax(tol=1e-12)` 受 float64 限制，
  部分结构的壳层梯度停在 1e-12 到 5e-12，因此隐式微分测试选用了能收敛的结构。
- **导出**：`export` 要求只有一个可训练组件；`reaxff+qeq` 这样两个组件都可训练时，
  到训练结束导出时才报错，应在训练开始前检查。
- **EMT**：`EMTTorch` 没有可训练参数，`arrayff train --spec emt` 会报错退出。

## ReaxFFTorch 训练的固定项

`ReaxFFTorch` 在 ffield 参数空间里训练，下列量固定不动：原子质量、氢键类型；
哪些相互作用存在（键标志、有效键角、二面角、氢键）以及哪些 off-diagonal 条目覆盖混合规则，
都按初始力场确定；构建模型时作为常数读取的通用参数 `swa`、`swb`、键级截断、三键开关；
以及成键拓扑（哪些原子对可以成键）。训练时邻居表和拓扑按结构缓存，只在几何完全不变时复用，
所以参数移动较大时拓扑不会随之更新；需要时调大 `skin`，或者每隔若干步重建模型。
要让这些量也参与训练，需要把截断和拓扑改为在每次调用时重新计算。
