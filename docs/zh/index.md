# ArrayFF 中文文档

**基于多数组后端（NumPy、PyTorch、JAX）的可微分原子间力场引擎，内置蒙特卡洛采样与高性能超算（Slurm HPC）并行框架。**

ArrayFF 是面向 LAMMPS 势引擎的纯 Python 现代替代实现——直接读取标准 LAMMPS 势参数文件，同时原生支持端到端可微分力场训练（`TorchModel` 与 `arrayff train`）、加和组合势（如 `"lj+qeq"`、`"reaxff+d3"`、`"uf3+qeq+lj"`）、ASE 原生蒙特卡洛采样（`arrayff.mc`）以及覆盖单机多核至跨节点超算集群的统一并行引擎（`arrayff.parallel`）。

<div class="grid cards" markdown>

-   :material-atom-variant:{ .lg .middle } **20+ 经严格验证的势函数**

    ---

    涵盖对势（`LJ`、`LJ93`、`Morse`、`Buckingham`、`ZBL`）、多体势（`EMT`、`EAM/FS`、`ADP`、`SW`、`Tersoff`、`Vashishta`、`1NN/2NN MEAM`、`SNAP`、`UF2/UF3`）、二维层间势（`KC`、`ILP`）、反应力场（`ReaxFF`）、色散校正（`DFT-D3`）与电荷平衡（`Coulomb`、`QEq`、`EEM`、`PQEq`）。

    [:octicons-arrow-right-24: 势函数调用示例](examples/models.md)

-   :material-dice-multiple:{ .lg .middle } **ASE 原生蒙特卡洛采样**

    ---

    提供 `NVT`、`NPT`、`NVE`、带 `FixAtoms` 基底保护的表面 `GrandCanonical`（GCMC）、合金 `SwapMove`、力偏置 `ForceBiasMove`（fbMC）、时间戳 `TimeStampedMove`（tfMC）及 `LocalEnergy` 局域加速。

    [:octicons-arrow-right-24: 蒙特卡洛示例](examples/monte-carlo.md)

-   :material-server-network:{ .lg .middle } **极致超算并行吞吐**

    ---

    统一抽象 `ParallelExecutor` 与 `WorkerPoolProtocol`，覆盖单机 `LocalWorkerPool`（`epoll`/`kqueue` + 零拷贝 POSIX 共享内存）、跨节点原生 RDMA `MPIWorkerPool`、`DaskWorkerPool`（`dask-mpi` 与直连 Actors）、`JoblibExecutor` 及 `RayWorkerPool`。

    [:octicons-arrow-right-24: 并行与 Slurm 超算示例](examples/parallel-hpc.md)

-   :material-chart-line:{ .lg .middle } **可微分训练与命令行工具**

    ---

    通过 `TorchModel` 或 `arrayff train`（支持 TOML/YAML/JSON）端到端拟合任意单势或组合势，支持 EMA、学习率调度，并一键导出标准 LAMMPS 势文件。

    [:octicons-arrow-right-24: 命令行接口（CLI）](getting-started/cli.md)

</div>

## 快速安装

```bash
pip install arrayff                  # 核心安装：NumPy, SciPy, ASE, joblib, threadpoolctl
pip install "arrayff[torch,jax]"     # PyTorch 训练与 JAX+JIT 加速推理
pip install "arrayff[mpi,dask-mpi]"  # 多节点 Slurm 超算 RDMA 与 Dask-MPI
```

## 催化计算生态定位

ArrayFF 作为零内部依赖的底层底座，向上支撑完整的多相催化自动化计算工具链：

```mermaid
flowchart LR
    A["ArrayFF（势函数 · 蒙特卡洛 · 并行引擎）"] --> B["GraphAtoms（化学键图 · 结构持久化）"]
    B --> C["Adsorption（吸附构型枚举 · 批量弛豫）"]
    C --> D["RxNetGen（反应网络自动探索 · OTF-KMC）"]
```
