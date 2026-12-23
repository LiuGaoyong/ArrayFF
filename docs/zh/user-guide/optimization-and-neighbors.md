# 结构优化与混合周期几何

ArrayFF 在 ASE 与 SciPy 之上提供两套高度协同的基础工具层：

- **`arrayff.optimize`**：面向结构弛豫、弹性带（NEB）过渡态搜索、Dimer 鞍点搜索与简谐振动频率分析的标准化封装。
- **`arrayff.neighbors`**：统一支持 0D 团簇、1D 纳米线、2D 表面板（slab）与 3D 晶体的混合周期最小镜像几何与空间检索层（`MICKDTree`、`displacements_mic`、`mic_pairs_within`、`mic_self_pairs_within`、`aabb_mic_candidates`、`complete_cell`）。

## 1. 结构弛豫、NEB、Dimer 与振动分析（`arrayff.optimize`）

所有工具函数均接受 `calc: CalculatorLike | None`——可以是 ASE `Calculator`、势函数表达式字符串（如 `"emt"`、`"lj+d3"`）、无参计算器工厂函数或 `None`（复用已挂载计算器）。

### 结构弛豫（`call_optimization`）

`call_optimization` 通过 `irun` 驱动任意 ASE 优化器（`LBFGS`、`BFGS`、`FIRE`、`GPMin`、`MDMin` 等，自动排除损坏的 `ODE12r`），返回 `OptimizationResult(lst, converged)`，其中 `.latest` 为最终弛豫结构：

```python
from ase.build import bulk
from arrayff.optimize import call_optimization

cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
cu.rattle(stdev=0.04, seed=0)

# 仅需终态时可设 record_trajectory=False 避免每步 Atoms.copy()
res = call_optimization(
    cu,
    "emt",
    method="LBFGS",
    fmax=0.01,
    max_steps=200,
    logfile=None,
    trajectory=None,
    record_trajectory=True,
)
print("是否收敛:", res.converged, "记录步数:", len(res.lst))
print("终态能量 (eV):", res.latest.get_potential_energy())
```

### 过渡态搜索（`call_neb`、`call_dimer`）与振动分析（`call_vib`）

- **`call_neb(atoms, calc, final_atoms, ...)`**：支持 `"idpp"` 或 `"linear"` 路径插值、爬坡像（`climb=True`）与动态弛豫（`DyNEB`，默认 `method4spring="improvedtangent"`，且准确求值两端固定端点），返回 `NEBResult(lst, converged, nimages)`（`.latest` 返回最终过渡态路径）。
- **`call_dimer(atoms, calc, ...)`** 与 **`call_dimer_displace(...)`**：基于 `irun` 的 ASE Dimer 鞍点搜索，`parse_mask_from_atoms=True` 时自动解析 `FixAtoms` 约束为可动原子掩码，返回 `DimerResult`。
- **`call_vib(atoms, calc, ignore_fqmin=10.0)`**：在独立临时目录内计算简谐振动频率（cm⁻¹）与简正模式，不在工作目录遗留 `vib.*.pckl` 缓存文件。

```python
from ase.build import molecule
from arrayff.optimize import call_optimization, call_vib

h2 = molecule("H2")
h2.center(vacuum=5.0)
opt = call_optimization(h2, "emt", fmax=1e-4, logfile=None)
freqs_cm, modes = call_vib(opt.latest, "emt")
print("振动频率 (cm^-1):", freqs_cm)
```

## 2. 混合周期边界空间几何（`arrayff.neighbors`）

多相催化中的 2D 周期表面板（`pbc = [True, True, False]`）、1D 纳米线、0D 团簇以及倾斜三斜晶胞均由 `arrayff.neighbors` 原生统一处理：

- **`complete_cell(cell, pbc)`**：为退化或零长度的非周期晶胞方向补全标准正交基，确保倾斜混合周期表面板下的分数坐标转换与最小镜像约化数值稳定。
- **`displacements_mic(vectors, cell, pbc)`**：精确计算最小镜像位移向量（正交晶胞走快路径，三斜晶胞复用缓存 Minkowski 约化）。
- **`MICKDTree`（`PeriodicImageTree`）**：仅沿周期方向展开镜像构建 `cKDTree`，支持任意混合周期下的截断球半径检索（`query_points` 返回最近最小镜像对，`query_all_images` 返回截断半径内全部周期镜像对）。
- **`mic_pairs_within`** 与 **`mic_self_pairs_within`**：向量化截断半径原子对搜索（`mic_pairs_within(p1, p2, ...)` 用于跨集合检索并支持零距离重合点，`mic_self_pairs_within(p, ...)` 用于同集合搜索并自动分块控内存）。
- **`aabb_mic_candidates`**：跨周期边界的包围盒（AABB）快速候选碰撞粗筛。
- **`distance_pairs(quantities, p1, p2=None, cell=None, cutoff=...)`** 与 **`neighbor_list(quantities, a, cutoff)`**：分别面向坐标数组与 ASE `Atoms` 的混合周期近邻表构建接口。

```python
import numpy as np
from ase.build import fcc111
from arrayff.neighbors import (
    MICKDTree,
    displacements_mic,
    mic_self_pairs_within,
)

slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)  # pbc = [True, True, False]
pos = slab.positions
cell = slab.cell.array
pbc = slab.pbc

# 在 2D 周期表面板上精确检索 2.8 A 内的全部原子对
i, j, dists = mic_self_pairs_within(pos, cell, pbc, cutoff=2.8)
print(f"找到 {len(i)} 对最近邻；最短键长 = {dists.min():.3f} A")

# 复用 MICKDTree 检索吸附位点附近的表面原子
tree = MICKDTree(pos, cell, pbc, cutoff=3.0)
probe = np.array([[pos[0, 0], pos[0, 1], pos[:, 2].max() + 1.8]])
q_idx, hit_idx, hit_dist = tree.query_points(probe, cutoff=3.0)
print("探针位点近邻原子索引:", hit_idx, "距离:", np.round(hit_dist, 3))

# 最小镜像位移向量
raw_vec = pos[j[:5]] - pos[i[:5]]
mic_vec = displacements_mic(raw_vec, cell, pbc)
print("最大 |MIC 向量|:", np.linalg.norm(mic_vec, axis=1).max())
```

完整接口签名请参阅 [优化、势文件库与读写 API](../api/optimize-and-data.md) 与 [近邻、训练与命令行 API](../api/neighbors-and-train.md)。
