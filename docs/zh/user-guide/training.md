# 力场训练与参数导出

ArrayFF 提供基于 PyTorch 的端到端可微分力场训练（`TorchModel`、`arrayff.train` 与 `arrayff train`）、针对 `UF2`/`UF3` 与 `SNAP` 的闭式岭回归拟合（`ridge_fit`），以及统一的参数导出接口（`arrayff.io.export`），可直接将训练结果写回原生 LAMMPS 势文件或 JSON 文件。

## 1. 可微分组合模型（`TorchModel`）

`TorchModel` 可将任意单个势函数或加和组合势封装为单个 `torch.nn.Module`（需安装 `arrayff[torch]`）：

```python
import torch
from ase.build import molecule
from arrayff import TorchModel

frames = []
for seed in range(4):
    atoms = molecule("H2O")
    atoms.center(vacuum=6.0)
    atoms.rattle(stdev=0.03, seed=seed)
    frames.append(atoms)

e_ref = torch.zeros(len(frames), dtype=torch.float64)
f_ref = torch.zeros(sum(len(a) for a in frames), 3, dtype=torch.float64)

model = TorchModel(
    "lj+qeq",
    species=[8, 1],
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
)
out = model(frames)  # energy (B,), forces (N, 3)
loss = ((out["energy"] - e_ref) ** 2).mean() + ((out["forces"] - f_ref) ** 2).mean()
loss.backward()

# 将训练后的权重直接转为独立不可变的 ASE Calculator
calc = model.to_calculator()
```

- 含 `*Torch` 模块的组件自动参与梯度更新；写入 `frozen=[...]` 的组件以固定参数在 PyTorch 后端运行。
- 受力按组件累加：提供解析力的组件直接叠加其可微解析力表达式（天然支持力匹配训练）；其余组件共享同一坐标叶子张量与逐结构应变张量，在单次反向传播中求得力与应力。
- 所有 `*Torch` 模块均遵循 `module.to(device, dtype)`、暴露标准 `nn.Module.parameters()`，并提供 `.as_potential()` 与 `.as_parameters()`。
- `TorchModel.cache_structures(...)` 在训练几何不变时复用近邻表（及 ReaxFF 成键拓扑），避免逐轮重复建表。

### 重点可训练模块说明

- **`PQEqTorch`**：可训练 `chi`、`J`、`K_s` 与高斯半径 `radius`。能量梯度由包络定理保证精确；开启 `implicit=True`（默认）时，通过求解总电荷约束下的加边 Hessian 灵敏度方程使受力与应力也对参数可微（`implicit_solver="auto"` 在 $4N \le 128$ 时用稠密求解，超出后改用无矩阵 Hessian–向量积 MINRES；设为 `implicit=False` 时受力对这些参数的梯度为零）。
- **`MEAMTorch`**：按元素训练 `alpha`、`beta`（4 项）、`t1..t3`、`esub`、`asub`、`re`、`rozero` 以及屏蔽上下界 `Cmin`/`Cmax`，保持 `ibar`、`Z` 与参考晶格固定并动态重算参考密度。
- **`ReaxFFTorch`**：直接训练 `ffield` 文件中的 `general`、`atom`、`bond`、`offdiag`、`angle`、`torsion`、`hbond` 表项；每步在 PyTorch 内重建展开表，当成键半径超出缓存 `skin` 时自动刷新拓扑与近邻表。默认 `charge_response="frozen"` 仅对电荷平衡过程中的几何距离阻断梯度，既保持与 LAMMPS `fix qeq/reaxff` 一致的 Hellmann-Feynman 受力，又能完整反传电荷参数（`chi`、`eta`、`gamma`、`swa`、`swb`）的梯度；仅当需要与总能有限差分完全一致的空间力时再切换为 `charge_response="relaxed"`。
- **`QEqTorch` / `EEMTorch`**：默认 `charge_response="frozen"` 仅阻断几何梯度，在 `TorchModel` 解析路径与 `forces_tensor()`（`method="autodiff"`）路径下均可直接保留电荷参数梯度。
- **`EMTTorch`**：对数参数化训练每元素的 7 个 EMT 参数（`E0`、`s0`、`V0`、`eta2`、`kappa`、`lambda`、`n0`，保证 `E0 < 0`），截断半径维持初始表设定。
- **`DFTD3Torch`**：可训练阻尼参数（`s6`、`s8`、`a1`、`a2` 或 `rs6`、`rs8`、`alp`），具备解析能量/力/应力梯度。
- **`NequIPTorch`**：在 `TorchModel` 与 `arrayff train` 内封装 `NequIPGNNModel`（需 `arrayff[nequip]`）。

### 使用 `TorchModel(..., compile=True)` 加速训练

传入 `compile=True`（或 `torch.compile` 参数字典）会使用 `torch.compile(dynamic=True)` 编译 `analytic` 与 `total_energy` 内核（若编译失败则发出一次 `TorchCompileWarning` 并安全回退至即时执行）：

- 首次调用即时执行，第二次触发编译（CPU 上 LJ 约 4 s，MEAM/ReaxFF 约 20–50 s），编译后无图断裂（zero graph breaks）。
- CPU float64 实测加速：LJ（108 原子）、ReaxFF（9/243 原子）与 MEAM（256 原子）前向提速 **2.5–3.2×**，单步训练提速 **2.2–2.8×**，约 1,300（MEAM）至 5,000（LJ）次调用即可摊平编译时间。

## 2. 闭式岭回归拟合（`ridge_fit`）

对于参数线性模型（`UF2`/`UF3` 三次 B 样条与线性 `SNAP`），无需 PyTorch 或迭代优化器即可通过闭式岭回归一步拟合能量、受力与应力：

```python
from arrayff.models.uf import UF3
from arrayff.models.uf.fit import ridge_fit, template

start = UF3(template(["Nb"], 0.001, 8.0, 24, r_cut_3b=4.0, n_intervals_3b=8))
model = ridge_fit(start, structures, energies, forces, stresses, alpha=1e-8)
```

线性 `SNAP` 提供对应的 `arrayff.models.snap.fit.ridge_fit` 接口。`arrayff.models.uf.fit.ridge_fit` 亦直接支持 `UF2Torch`/`UF3Torch` 模块，并在全部训练结构均为非周期体系时自动跳过应力项。

## 3. 参数导出格式 {#parameter-export-formats}

`arrayff.io.export.export(model, path)` 支持导出单个可训练模块、`TorchModel` 或普通 `Potential`：`path` 可为单文件路径（仅限单个可训练组件）、目录路径（按 `<组件名><默认后缀>` 写出每个可训练组件）或 `{组件名: 路径}` 字典。`export_targets(model, path)` 可在不落盘的前提下预检导出计划。

| 文件后缀 | 导出内容 |
| --- | --- |
| `.eam.alloy` / `.setfl` / `.eam.fs` | EAM 合金 `setfl` 或 Finnis-Sinclair（`eam/fs`）势表 |
| `.adp` | 角向依赖势（`.adp`）势表 |
| `.sw` | Stillinger-Weber 参数文件 |
| `.tersoff` / `.tersoff.mod` / `.tersoff.modc` / `.tersoff.zbl` | Tersoff 家族参数文件 |
| `.vashishta` | Vashishta 参数文件 |
| `.KC` / `.KC-full` / `.ILP` | Kolmogorov-Crespi / ILP 层间势参数文件 |
| `.snapcoeff` / `.snap` | SNAP / 二次 SNAP 的 `.snapcoeff` + `.snapparam` 成对文件 |
| `.ffield` / `.reax` | ReaxFF 反应力场文件 |
| `.meam` / `.library` | MEAM 库文件及配套 `<stem>.params.meam` |
| `.uf3` | UF2/UF3 LAMMPS 势表 |
| `.json` | UF2/UF3 系数，或 `LJ`、`LJ93`、`Morse`、`Buckingham`、`ZBL`、`EMT`（通过 `EMT(**read_emt_json(path))` 读回）、`DFTD3`、`Coulomb`、`QEq`、`EEM`、`PQEq` 参数（`read_parameters_json(path)`） |

所有格式均经测试集回读验证并精确复现训练能量；导出的 MEAM 文件同时经过 LAMMPS 原生执行校验。

## 4. 硅体系多力场训练基准（`tutorial/1-Training-Si`）

在 64 原子硅 AIMD 轨迹（`sitraj.xyz`，77 训练 / 16 验证 / 17 测试，`data.energy_shift = "auto"`，CPU）上，采用与 `mir-group/nequip-tutorial` 一致的停止准则（`max_epochs=1000`、`EarlyStopping(min_delta=1e-3, patience=20)`、`ReduceLROnPlateau(factor=0.6, patience=5, min_lr=1e-6)`）测得的测试集误差：

| 实验名称 | 模式与关键配置 | 划分 | 轮数 | 能量 MAE (eV/atom) | 受力 RMSE (eV/Å) |
| --- | --- | --- | ---: | ---: | ---: |
| `lj_scratch` | 从头训练（CPU，`energy_shift="auto"`） | 77/16/17 | 261 | 0.06087 | 0.49654 |
| `lj_finetune` | 微调（`init_from`，CPU） | 77/16/17 | 40 | 0.06038 | 0.49619 |
| `eam_scratch` | 从头训练（`nr=100, nrho=100`，CPU） | 77/16/17 | 133 | 0.00305 | 0.52551 |
| `eam_finetune` | 微调（`Cu_zhou.eam.alloy`，CPU） | 77/16/17 | 32 | 2.54058 | 6.02782 |
| `uf2_scratch` | 从头训练（`n_intervals=12`，CPU） | 77/16/17 | 111 | 0.01216 | 0.12853 |
| `uf3_scratch` | 从头训练（`2B+3B`，CPU） | 77/16/17 | 66 | 0.00103 | 0.06264 |
| `uf3_finetune` | 微调（`Nb.uf3`，CPU） | 77/16/17 | 360 | 0.00109 | 0.06689 |
| `uf3+qeq` | 组合势（`uf3` + 高斯 Ewald `qeq`，CPU） | 77/16/17 | 66 | 0.00103 | 0.06264 |
| `uf3+qeq+lj` | 组合势（`uf3` + 高斯 Ewald `qeq` + `lj`，CPU） | 77/16/17 | 74 | 0.00142 | 0.06524 |
| `reaxff_scratch` | 从头训练（CPU） | 77/16/17 | 484 | 0.00322 | 0.13976 |
| `reaxff_finetune` | 微调（`ffield.reax.cho`，CPU） | 77/16/17 | 463 | 0.05525 | 0.46240 |
| `nequip_scratch` | 从头训练（`nequip==0.19.2`，`layers=2, feat=16, l_max=1`，CPU） | 77/16/17 | 142 | 0.00135 | 0.06623 |
| `nequip_finetune` | 微调（`init_from`，`layers=2, feat=16, l_max=1`，CPU） | 77/16/17 | 21 | 0.00232 | 0.06616 |
| `nequip official` | 官方参考（`mir-group/nequip-tutorial`，更深 GPU 网络，力 RMS 缩放） | 88/11/11 | ≤1000 | 0.00110 | 0.04743 |

命令行训练与导出用法请参阅 [命令行接口（CLI）](../getting-started/cli.md)，64–1,000 原子推理速度对照请参阅 [性能与并行效率分析](performance.md)。
