# ArrayFF 中文文档

**基于多数组后端（NumPy、PyTorch、JAX）的可微分原子间力场引擎，内置 ASE 原生蒙特卡洛采样、结构优化/过渡态工具与高性能超算（Slurm HPC）并行框架。**

ArrayFF 是面向 LAMMPS 势引擎的纯 Python 现代替代实现——直接读取标准 LAMMPS 势参数文件，同时原生支持端到端可微分力场训练（`TorchModel` 与 `arrayff train`）、加和组合势（如 `"lj+qeq"`、`"reaxff+d3"`、`"uf3+qeq+lj"`）、ASE 原生蒙特卡洛采样（`arrayff.mc`）、结构优化与混合周期几何工具（`arrayff.optimize`、`arrayff.neighbors`）以及覆盖单机多核至跨节点超算集群的统一并行引擎（`arrayff.parallel`）。

<div class="grid cards" markdown>

-   :material-atom-variant:{ .lg .middle } **29 种注册势规格与 143 个内置势文件**

    ---

    覆盖对势（`LJ`、`LJ93`、`Mie`、`PowerRepulsion`、`Morse`、`Buckingham`、`ZBL`、`TabulatedPair`）、多体势（`EMT`、`EAM/FS`、`ADP`、`SW`、`Tersoff`/`mod`/`modc`/`zbl`、`Vashishta`、`1NN/2NN MEAM`、`SNAP`、`UF2/UF3`）、二维层间势（`KC`、`ILP` 石墨烯/hBN 与 TMD）、反应力场（`ReaxFF`）、两体色散校正（`DFT-D3`）、电荷平衡（`Coulomb`、`QEq`、`EEM`、`PQEq`）、LAMMPS `hybrid/overlay` 加载器以及外部 ASE / `NequIP` / `DeepMD` 适配。

    [:octicons-arrow-right-24: 势函数与组合势](user-guide/potentials.md) · [:octicons-arrow-right-24: LAMMPS 精度验证](user-guide/validation-and-data.md)

-   :material-dice-multiple:{ .lg .middle } **ASE 原生蒙特卡洛与结构优化**

    ---

    内置 `NVT`、`NPT`、`NVE`、支持 `FixAtoms` 保护的表面 `GrandCanonical`（GCMC）、化学交换 `SwapMove`、力偏置 `ForceBiasMove`（fbMC）、时间戳 `TimeStampedMove`（tfMC）与 `LocalEnergy` 加速，并提供 `call_optimization`、`call_neb`、`call_dimer`、`call_vib` 与混合周期 `MICKDTree`。

    [:octicons-arrow-right-24: 蒙特卡洛示例](examples/monte-carlo.md) · [:octicons-arrow-right-24: 结构优化与 MIC 几何](user-guide/optimization-and-neighbors.md)

-   :material-server-network:{ .lg .middle } **极致单机与超算多节点并行**

    ---

    统一 `ParallelExecutor` 与 `WorkerPoolProtocol` 协议，贯通 `LocalWorkerPool`（`epoll`/`kqueue` + 零拷贝 POSIX SHM）、原生 RDMA `MPIWorkerPool`（两级节点感知层次 `MPI_Bcast`）、`DaskWorkerPool`（`dask-mpi` 与直连 Actors）、`JoblibExecutor` 及 `RayWorkerPool`。

    [:octicons-arrow-right-24: 并行与 Slurm 超算示例](examples/parallel-hpc.md) · [:octicons-arrow-right-24: 性能与并行效率](user-guide/performance.md)

-   :material-chart-line:{ .lg .middle } **可微分训练、参数导出与 CLI**

    ---

    支持使用 `TorchModel`、闭式 `ridge_fit`（UF2/UF3 与 SNAP）或 `arrayff train`（TOML/YAML/JSON）拟合任意单势或组合势，支持纯 NumPy `arrayff mc`，并可将训练结果直接导出为原生 LAMMPS 势文件。

    [:octicons-arrow-right-24: 力场训练与参数导出](user-guide/training.md) · [:octicons-arrow-right-24: 命令行接口（CLI）](getting-started/cli.md)

</div>

## 快速安装

```bash
pip install arrayff                  # 核心安装：NumPy, SciPy, ASE, joblib, threadpoolctl
pip install "arrayff[torch,jax]"     # PyTorch 训练与 JAX+JIT 加速推理
pip install "arrayff[builders]"      # vesin / matscipy / pymatgen / sklearn 高速近邻
pip install "arrayff[mpi,dask-mpi]"  # 多节点 Slurm 超算 RDMA 与 Dask-MPI
```

## 催化计算生态定位

ArrayFF 作为零内部依赖的底层底座，向上支撑完整的多相催化自动化计算工具链：

```mermaid
flowchart LR
    A["ArrayFF（势函数 · 蒙特卡洛 · 优化 · 并行引擎）"] --> B["GraphAtoms（化学键图 · 结构持久化）"]
    B --> C["Adsorption（吸附构型枚举 · 批量弛豫）"]
    C --> D["RxNetGen（反应网络自动探索 · OTF-KMC）"]
```

## 科研教程与版本变更

- 查看端到端完整科研算例（Cu(001) tfMC vs. MD 扩散动力学、硅多力场训练基准、Ni/Pd 混合 GCMC–MD 表面吸附）：[科研完整教程](examples/tutorials.md)。
- 查看全部已发布版本与 PyPI 发行记录：[GitHub Changelog](https://github.com/LiuGaoyong/ArrayFF/blob/main/CHANGELOG.md)。
