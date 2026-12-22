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

每个 `Potential` 子类的 `total_energy`（或 `per_atom_energy`）与解析求导 `analytic` 均仅通过 `arrayff.core.do` 调用数组算子，绝不硬编码 `np.*` 或 `torch.*`：

- 纯 NumPy 输入直接命中零开销扁平查表快路径（跳过 `autoray` 分发开销）；
- PyTorch 与 JAX 输入经由 `autoray` 路由，原生支持 GPU 加速（`device="cuda"` / `"mps"`）、`torch.compile` 与 `jax.jit`；
- 对势与多体短程势启用分桶边表填充（`pads_pairs = True`），避免 MD 演化中 Verlet 近邻数微小变化引发反复 XLA 重编译。

## 默认后端选择策略（`backend="auto"`）

| 已安装依赖栈 | `backend="auto"` 默认后端 | 默认 `jit` |
| --- | --- | --- |
| `jax` + `autoray` | `jax`（默认开启 float64） | `True`（可追踪模型） |
| `torch` + `autoray`（或指定 `device="cuda"`/`"mps"`） | `torch` | `True`（可追踪模型） |
| 仅核心强制依赖（`numpy`） | `numpy` | `False`（即时执行） |

对于一次性短脚本或常驻多进程 Worker 池中结构尺寸剧烈变化的高通量筛选，建议显式传入 `backend="numpy"` 以免除首次 JIT 编译开销。

## Verlet 近邻缓存（`NeighborCache`）核心不变量

1. 近邻表按 `cutoff + skin`（默认 `skin=0.5` Å）构建；只要每个原子距上次建表或周期折返修正的最小镜像位移均 `<= skin / 2`，即直接复用缓存表。
2. 原子坐标跨边界折返回原胞时仅原地修正周期镜像偏移并递增 `NeighborCache.version`，无需重建近邻表。
3. 加和组合势（`CompositePotential`）按最大截断半径共享同一张短程近邻表，各子模型仅截取自身截断半径内的原子对。
