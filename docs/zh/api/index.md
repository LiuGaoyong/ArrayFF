# API 总览

ArrayFF 采用延迟加载（PEP 562）的模块化 API 设计，按核心功能划分为五大模块：

- **[势函数与 ASE 接口](models.md)**：`build_potential`、`CompositePotential`、`load_lammps_hybrid`、全部 26 种注册势函数规格（对势/查表势、多体、二维层间、基组/机器学习势、反应力场、色散、静电）、`ExternalASEPotential`、闭式 `ridge_fit` 及 `ArrayFFCalculator`。
- **[蒙特卡洛模块（`arrayff.mc`）](mc.md)**：`NVT`、`NPT`、`NVE`、`GrandCanonical`、各类采样移动（含力偏置 `ForceBiasMove` 与时间戳 `TimeStampedMove`）、`LocalEnergy` 及 `MCRunResult`。
- **[并行引擎（`arrayff.parallel`）](parallel.md)**：统一无状态执行器（`ThreadExecutor`、`ProcessExecutor`、`JoblibExecutor`、`DaskExecutor`、`RayExecutor`、`MPIExecutor`）、常驻工作池（`LocalWorkerPool`、`MPIWorkerPool`、`DaskWorkerPool`、`RayWorkerPool`）、广播句柄、缓存亲和调度、线程固定与有界保序流式迭代。
- **[近邻、训练与命令行](neighbors-and-train.md)**：混合周期边界 `MICKDTree` / `displacements_mic`、`NeighborCache`、`TorchModel`、`Trainer`、参数导出（`export`、`read_emt_json`、`read_parameters_json`）与 `arrayff` 命令行入口。
- **[优化、势文件库与读写（`optimize`/`data`/`io`）](optimize-and-data.md)**：`arrayff.optimize`（`call_optimization`、`call_neb`、`call_dimer`、`call_vib`）、内置势文件检索（`arrayff.data`）及 LAMMPS 势文件读写器（`arrayff.io`）。

!!! tip "零冗余冷启动"
    通过 PEP 562 延迟导入机制，导入 `from arrayff.parallel import LocalWorkerPool` 不会触发 `torch`、`jax` 或重型势函数子模块的加载。
