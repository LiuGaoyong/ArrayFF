# 示例总览

本章节提供完整可运行的示例代码与科研教程导航，全面覆盖 ArrayFF 的核心工作流：

1. **[势函数调用示例](models.md)**：展示对势、多体势（`EMT`、`EAM`、`MEAM`、`StillingerWeber`、`Tersoff`、`ReaxFF`）、色散校正（`DFT-D3`）、电荷平衡（`QEq`/`PQEq`）以及加和组合势在 NumPy、PyTorch 与 JAX+JIT 下的调用方式、`element_map` 映射、批量求值、闭式 `ridge_fit` 与 `TorchModel` 可微分训练。
2. **[蒙特卡洛示例](monte-carlo.md)**：涵盖正则系综 `NVT`、等温等压 `NPT`、微正则 `NVE`、带 `FixAtoms` 基底保护的表面巨正则 `GrandCanonical`（GCMC）、合金 `SwapMove`、力偏置 `ForceBiasMove`（fbMC）、时间戳 `TimeStampedMove`（tfMC）及外部 ASE 计算器接入。
3. **[并行与 Slurm 超算示例](parallel-hpc.md)**：涵盖无状态 `parallel_map` / `executor_map`、单节点零拷贝 POSIX 共享内存 `LocalWorkerPool`、跨节点原生 RDMA `MPIWorkerPoolSession`、`DaskWorkerPool`（`dask-mpi` 与 `use_actors=True`）、`get_worker_pool` 一行切后端、缓存亲和调度以及通用 Slurm 超算提交脚本模板。
4. **[科研完整教程](tutorials.md)**：导航仓库 `tutorial/` 目录下的三个端到端科研算例（Cu(001) tfMC vs. MD 扩散、硅多力场训练基准、Ni/Pd 混合 GCMC–MD 表面吸附）。
