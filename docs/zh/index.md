# ArrayFF 中文文档

**基于多数组后端（NumPy、PyTorch、JAX）的可微分原子间力场引擎，内置蒙特卡洛采样与高性能超算（Slurm HPC）并行框架。**

ArrayFF 是面向 LAMMPS 势引擎的纯 Python 现代替代实现——直接读取标准 LAMMPS 势参数文件，同时原生支持端到端可微分力场训练（`TorchModel` 与 `arrayff train`）、加和组合势（如 `"lj+qeq"`、`"reaxff+d3"`、`"uf3+qeq+lj"`）、ASE 原生蒙特卡洛采样（`arrayff.mc`）以及覆盖单机多核至跨节点超算集群的统一并行引擎（`arrayff.parallel`）。

<div class="grid cards" markdown>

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
