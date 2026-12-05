# TODO

记录尚未实施的计划和已知限制。本文件只是设计文档，不代表已经实现。
已完成并移出本文件的项：MEAM 解析力与应力、PQEq 力对参数的隐式微分、PQEq relax 停滞、
ReaxFF 解析力与应力、jit 下力和应力合为一次反向、PQEq 闭式应力与 `site_skin` 默认值、
`export` 在训练前检查、MEAM `ibar=3` / `ibar=-5` 的导数测试。

## 性能

实测（float64，热缓存，Apple M 系列，`.xj-cursor/bench_perf.py`）：

| 体系 | 路径 | 改动前 | 改动后 |
|---|---|---|---|
| ReaxFF 乙醇 9 原子，numpy | 能量+力 | 6.6 ms（7.8 倍能量） | 1.8 ms（2.0 倍） |
| ReaxFF 乙醇 243 原子，numpy | 能量+力 | 44.9 ms（2.8 倍） | 28.4 ms（1.5 倍） |
| ReaxFF 乙醇 9 原子，torch | 能量+力 | 7.0 ms（4.1 倍） | 3.2 ms（1.9 倍） |
| ReaxFF 乙醇 243 原子，torch | 能量+力 | 32.9 ms（2.1 倍） | 25.1 ms（1.6 倍） |
| ReaxFF 乙醇 9 原子，torch `jit=True` autodiff | 能量+力+应力 | 10.3 ms | 2.7 ms |
| PQEq 16 原子周期胞，numpy | 能量+力+应力 | 128 ms | 56 ms |

- **autograd 索引取值的反向**：ReaxFF 默认走解析力后不再经过 autograd。`method="autodiff"`
  下 `np.add.at` 在 243 原子乙醇上约占 18%，9 原子上约 1%。只影响对照路径，暂不做。
- **ReaxFF 小体系**：解析力路径剩下的开销主要是 `do` 分派（约 9000 次调用/次求值）。
  要再快需要合并小运算或对 numpy 路径做分派缓存。
- **训练耗时**：ReaxFF 训练时大部分时间在 torch 反向传播里；解析力让前向的力不再需要二次
  反向，但参数梯度仍要对解析表达式反传。要再快可对 `TorchModel` 的前向用 `torch.compile`。
- **跑分子动力学**：MD 优先用 torch 后端加 `jit=True`。
- **PQEq**：
  - relax 只在 numpy 上运行，torch 和 jax 每次调用都要来回转换数据；relax 现在占总耗时的
    大部分（16 原子胞约 50 ms），其中约一半是每个线搜索试点重建 2N 位点 Coulomb 矩阵；
  - 隐式微分（`PQEqTorch(implicit=True)`）每个结构构造稠密 `4N x 4N` Hessian 并做一次 `O(N^3)`
    求解。大结构训练应改成伴随向量加 Hessian-vector product 的 CG。

## 已知限制

- **ReaxFF**：解析力在固定电荷下求导（与 LAMMPS 和原 autodiff 路径相同）；电荷响应不计入力。
  `_reaxff_terms` 里各项的前向和导数写在一起，改公式时两处要同步
  （`test_analytic_terms_match_autodiff` 会发现不一致）。
- **MEAM**：`_meam_gradient` 与 `per_atom_energy` 是两份前向代码，改一处时要同步另一处
  （`test_analytic_forces_and_stress_match_autodiff` 会发现不一致）。`ibar=3` / `-5` 没有
  LAMMPS 对照，只对照了 autodiff。
- **PQEqTorch**：`radius` 不是可训练参数。`relax(tol=1e-12)` 受 float64 限制，
  部分结构的壳层梯度停在 1e-12 到 5e-12，因此隐式微分测试选用了能收敛的结构。
- **导出**：`export` 要求只有一个可训练组件（`arrayff train` 在第一轮前检查）；
  两个组件都可训练时要用 `model.component(name)` 逐个导出。
- **EMT**：`EMTTorch` 没有可训练参数，`arrayff train --spec emt` 会报错退出。

## ReaxFFTorch 训练的固定项

`ReaxFFTorch` 在 ffield 参数空间里训练，下列量固定不动：原子质量、氢键类型；
哪些相互作用存在（键标志、有效键角、二面角、氢键）以及哪些 off-diagonal 条目覆盖混合规则，
都按初始力场确定；构建模型时作为常数读取的通用参数 `swa`、`swb`、键级截断、三键开关；
以及成键拓扑（哪些原子对可以成键）。训练时邻居表和拓扑按结构缓存，只在几何完全不变时复用，
所以参数移动较大时拓扑不会随之更新；需要时调大 `skin`，或者每隔若干步重建模型。
要让这些量也参与训练，需要把截断和拓扑改为在每次调用时重新计算。
