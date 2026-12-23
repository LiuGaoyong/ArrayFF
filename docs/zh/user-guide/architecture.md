# 架构与多后端调度

ArrayFF 将**物理势内核**、**数组后端调度**、**近邻表构建**与**多核/多节点并行编排**严格解耦，使同一套纯 Python 力场代码可在 NumPy、PyTorch 与 JAX 上获得数值一致的高性能执行。

```mermaid
flowchart TB
    A["ASE Atoms / 结构轨迹"] --> B["ArrayFFCalculator / Potential / TorchModel"]
    B --> C["Evaluator（method: auto | analytic | autodiff | fd, jit）"]
    C --> D["NeighborCache 与混合周期边界 MICKDTree（vesin / scipy / matscipy）"]
    C --> E["数组内核统一派发层（arrayff.core.do / autoray）"]
    E --> F1["NumPy（+ autograd）"]
    E --> F2["PyTorch（+ torch.compile / GPU）"]
    E --> F3["JAX（+ jax.jit XLA）"]
    B --> G["arrayff.parallel（Local / Joblib / MPI RDMA / Dask-MPI / Ray）"]
```

## 纯后端无关内核

每个 `Potential` 子类的 `total_energy`（或 `per_atom_energy`）与解析求导 `analytic` 均仅通过 `arrayff.core.do` 调用数组算子，绝不硬编码 `np.*` 或 `torch.*`（由 `src/tests/test_purity.py` 自动检验）：

- 纯 NumPy 输入直接命中扁平缓存查表快路径（跳过 `autoray` 查找开销）；即时 PyTorch 使用原生 `torch.*` 与 `index_add_` 归约；
- PyTorch 与 JAX 输入经由 `autoray` 路由，原生支持 GPU/MPS 加速（`device="cuda"` / `"mps"`）、`torch.compile` 与 `jax.jit`；
- 中心化 `active_indices` 在即时 NumPy 与即时 PyTorch 路径上先过滤 Verlet 缓冲皮层外的原子对与三体，同时在 JAX、`autograd`、`torch.func` 与 `torch.compile` 下严格维持静态张量形状。

## 默认后端选择策略（`backend="auto"`）

| 已安装依赖栈 | `backend="auto"` 默认后端 | 默认 `jit` |
| --- | --- | --- |
| `jax` + `autoray` | `jax`（默认开启 float64） | `True`（对 `_auto_jit=True` 模型） |
| `torch` + `autoray`（或指定 `device="cuda"`/`"mps"`） | `torch` | `True`（对 `_auto_jit=True` 模型） |
| 仅核心强制依赖（`numpy`） | `numpy` | `False`（即时执行） |

26 个内置注册势规格中有 23 个默认 `_auto_jit=True`（`PQEq`、`NequIP`、`hybrid` 与 `ExternalASEPotential` 为 `_auto_jit=False`）。对于一次性短脚本或常驻多进程 Worker 池中结构尺寸频繁变化的筛选任务，建议显式传入 `backend="numpy"` 以消除首次 JIT 编译延迟。

## 求导模式与 `jit=True` 编译支持

- **`method="auto"`**（默认）：优先使用闭式解析力/应力，缺失时自动回退至自动微分。
- **`method="analytic"`**：强制走解析求导路径，若模型不支持则抛出 `ScopeError`。
- **`method="autodiff"`**：NumPy 经 `autograd`（需 `arrayff[autograd]`）、PyTorch 经 `torch.func`、JAX 经 `jax.grad` 求导；同时请求受力与应力时，单次反向传播对原子坐标与均匀应变同时求导。
- **`method="finite-difference"`**：诊断模式，受力保持解析、仅应力改用中心有限差分验证。

| 后端 | 解析求导 | 自动微分能量+力 | 自动微分应力 |
| --- | --- | --- | --- |
| NumPy | 即时执行（静默忽略 `jit`） | 即时执行 | 即时执行 |
| PyTorch | 已编译（`torch.jit.trace`） | 编译能量内核 + `torch.autograd` | 与受力合并单次编译，单独求应力为即时 |
| JAX | 已编译（`jax.jit`） | 编译 `value_and_grad` | 与受力合并单次编译，单独求应力为即时 |

对于 `QEq`/`EEM`，JAX 下的 `jit=True` 同时支持稠密求解与 Krylov 迭代求解（`cg`/`minres`，基于 `jax.lax.custom_linear_solve`）；PyTorch 下的 `jit` 仅编译解析路径。

### 分桶边表填充（`pads_pairs=True`）

编译后内核按数组形状缓存。对势与短程多体势（`pads_pairs=True`：`LennardJones`、`LJ93`、`Morse`、`Buckingham`、`ZBL`、`TabulatedPair`、`EMT`、`EAM`、`ADP`、`SNAP`、无三体项的 `UF2`/`UF3` 以及 `DFTD3`）将边表填充至分桶长度并附加掩码，使 MD 中 Verlet 重建通常可复用同一份编译内核；`MEAM`、`ReaxFF`、三体 `UF3`、`SW`、`Tersoff`、`Vashishta` 在原子对/三体数量变化时仍会重编译。

## Verlet 近邻缓存（`NeighborCache`）核心不变量

1. 近邻表默认 `builder="auto"`（已安装 `vesin` 时优先选用，并通过正交真空填充原生支持 2D/1D 混合周期边界，否则回退至 `scipy.spatial.KDTree`；亦支持 `sklearn`、`matscipy`、`pymatgen`、`ase_kdtree`），按 `cutoff + skin`（默认 `skin=0.5` Å）构建。
2. 只要每个原子距上次建表或折返修正的最小镜像位移保持 `<= skin / 2` 即直接复用缓存（先做欧氏位移快检，>99% 的 MD 步跳过 Minkowski 约化）。
3. 坐标跨边界折返回原胞时仅原地修正周期偏移并递增 `NeighborCache.version`，无需重建近邻表；`PQEq` 壳层对表与 `CompositePotential` 派生缓存均以 `version` 作为失效键。
4. 加和组合势（`CompositePotential`）按最大截断半径共享一张短程近邻表，在最小子模型 `skin` 内复用，各子模型自行过滤自身截断半径内的原子对。
