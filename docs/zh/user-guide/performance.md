# 性能与并行效率分析

本页汇总 ArrayFF 0.4.0 的单进程势函数评估性能、Slurm 超算 RDMA 互联验证结果以及 1/2/4 节点跨节点并行吞吐与效率实测数据。

## 单进程力场推理与局域 MC 性能

- **默认编译后端（`backend="auto"`）**：自动优先选用 JAX + `jax.jit`（float64），其次 PyTorch + `jit`，再次 NumPy 即时执行。
- **数千原子体系 NumPy `energy_and_forces` 实测（Apple M2 CPU，预热 Verlet 缓存，`vesin`）**：
  - 4,096 原子金刚石 Si（`Tersoff`）：**8.4 ms**
  - 4,096 原子 FCC Cu（`LennardJones` / `EMT` / `EAM`）：**8.4 / 11.5 / 16.3 ms**
  - 2,048 原子 FCC Cu（`MEAM`）：**20.2 ms**
  - 2,000 原子 NaCl（`QEq`，`auto` PME + `minres`）：**20.3 ms**
  - 1,944 原子乙醇体系（`ReaxFF`，`auto` CSR-CG）：**15.3 ms**
- **局域蒙特卡洛（2,048 原子 Cu，NumPy）**：依托 `LocalEnergy`，单步仅需 **1.44 ms**（EMT）、**2.02 ms**（MEAM）或 **2.75 ms**（EAM）。

## Slurm 超算 RDMA 互联核实结果

在配备高速 InfiniBand / Omni-Path RDMA 互联的双路 128 核 NUMA 计算节点间（OpenMPI 5 + UCX）实测点对点延迟与带宽：

| 跨节点传输通道 | 8 B 单向延迟 | 64 MB 带宽 | 相对带宽倍数 |
| --- | ---: | ---: | ---: |
| **OpenMPI 5 + UCX 硬件 RDMA（`rc_verbs`）** | **9.23 µs** | **5.776 GB/s** | **10.4×** |
| OpenMPI 5 + OFI（`verbs;ofi_rxm`） | 10.8 µs | 3.865 GB/s | 7.0× |
| IPoIB TCP（`btl=self,sm,tcp` 经 IPoIB） | 20.62 µs | 0.555 GB/s | 1.0× |

!!! warning "OpenMPI 5 传输层选择与两级层次广播"
    在部分 OpenMPI 5 集群上，`mtl/ofi`（`verbs;ofi_rxm`）默认优先级高于 UCX。建议显式导出 `OMPI_MCA_pml=ucx`，以同时激活跨节点硬件 `rc_verbs` RDMA 与节点内 `cma`/`posix` 共享内存，并规避上游 `ofi_rxm` 大消息握手异常。

    `MPIWorkerPool` 与 `MPISession` 内部自动构建**两级节点感知层次广播**（通过 `MPI.COMM_TYPE_SHARED` 拆分节点内通信子，跨节点仅由每节点 Leader 执行一次 RDMA 广播，再于节点内并行共享内存扩散），将 128 进程 80 MB 广播耗时由平面 UCX `MPI_Bcast` 的 **24.1–25.2 s 压缩至 0.23–0.26 s（提速 91×–109×）**。

## 多节点常驻工作池吞吐与并行效率（Slurm HPC）

在 1 节点（64 核）、2 节点（128 核）与 4 节点（128 核）上（`worker_threads=1`，严格固定 BLAS/OMP 线程）实测：

| 后端与拓扑 | 1 ms 任务（tasks/s · 效率） | 10 ms 任务（tasks/s · 效率） | 100 ms 效率 | 500 ms 效率 | 20 MB 广播缓存加速 | 80 MB 广播耗时 |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `LocalWorkerPool`（1n, 56w, `epoll`+SHM） | 42,010 · **77.0%** | 4,611 · 82.7% | **99.5%** | **99.8%** | **172.4×**（`9.3 ms` 广播） | **0.033 s**（**308.5×**） |
| `MPIWorkerPool`（1n, 63w, UCX） | 56,891 · **90.4%** | 6,217 · **98.7%** | 86.6% | **98.2%** | **24.7×**（`36.7 ms` 广播） | **0.155 s**（**23.3×**） |
| **`MPIWorkerPool`（2n, 127w, UCX RDMA）** | **75,331 · 59.6%** | **12,488 · 98.3%** | **98.3%** | **99.95%** | **44.8×**（`0.120 s` 两级广播） | **0.264 s**（**91.2×**） |
| **`MPIWorkerPool`（4n, 127w, UCX RDMA）** | **63,226 · 49.9%** | **12,373 · 97.4%** | **97.5%** | **99.8%** | **109.0×**（`0.043 s` 两级广播） | **0.231 s**（**109.1×**） |
| `DaskWorkerPool` `use_actors=True`（2n, 126w） | 2,200 · 1.8% | 1,649 · 13.1% | **83.7%** | 93.1% | — | — |
| `DaskWorkerPool` `use_actors=True`（4n, 126w） | 2,080 · 1.7% | 1,993 · 15.8% | 65.7% | **97.9%** | — | — |
| `DaskWorkerPool` `registry`（2n, 126w） | 875 · 0.7% | 927 · 7.5% | 59.7% | 94.4% | **7.7×**（`0.583 s`） | 5.911 s |
| `DaskWorkerPool` `registry`（4n, 126w） | 826 · 0.7% | 903 · 7.3% | 58.1% | 92.3% | **7.8×**（`0.776 s`） | 2.602 s |

## 真实物理负载扩展：256 原子 Cu `MEAM` 能量+力批量求值

单核串行基准：**162.8 frames/s**（约 6.14 ms/帧）。

| 运行配置 | 总帧数 | 耗时 | 吞吐量 | 相对串行加速比 |
| --- | ---: | ---: | ---: | ---: |
| 单核串行 | 1,024 | 6.289 s | 162.8 frames/s | 1.0× |
| `LocalWorkerPool`（1n, 16w） | 1,024 | 0.476 s | 2,152.8 frames/s | 13.2×（82.6% 效率） |
| `LocalWorkerPool`（1n, 32w） | 1,024 | 0.261 s | 3,916.2 frames/s | 24.1×（75.2% 效率） |
| `LocalWorkerPool`（1n, 64w） | 1,024 | **0.171 s** | **5,992.7 frames/s** | **36.8×** |
| `DaskWorkerPool` `registry`（4n, 126w） | 4,032 | 5.600 s | 720.0 frames/s | 4.4×（受中心调度限制） |
| `DaskWorkerPool` `use_actors=True`（4n, 126w） | 4,032 | 2.758 s | **1,462.1 frames/s** | **9.0×（较 registry 提速 2.03×）** |
| **`MPIWorkerPool` UCX RDMA（4n, 127w）** | 4,064 | **0.997 s** | **4,078.0 frames/s** | **25.0×（较 Dask 提速 5.66×）** |

## 无状态分块与本地工作站加速

- **自适应分块 `ThreadExecutor.map`**：Linux 超算提速 **11.8×**（4,000 任务 `50.2 → 4.27 ms`），Apple Silicon 提速 **24.2×**（2,000 任务 `8.91 → 0.37 ms`）。
- **自适应分块 `ProcessExecutor` `executor_map`（2,000 任务 + 20 MB SHM）**：Linux 超算提速 **42.2×**（`1,435 → 34.0 ms`），Apple Silicon 提速 **122.4×**（`623.8 → 5.1 ms`）。
- **本地 `LocalWorkerPool`（`kqueue` + 协议 5，4 进程）**：**81,192 tasks/s**（12.3 µs/任务），400 次 20 MB 零拷贝 SHM 任务仅需 **9.6 ms**。

## Slurm 超算满效并行五条黄金法则

1. **务必固定 BLAS/OMP 线程数为 1**：作业脚本中导出 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 并传入 `worker_threads=1`（防止高达 **14.1×** 的跨 NUMA 线程锁争用退化）。
2. **中短粒度（<= 100 ms）跨节点任务首选 `MPIWorkerPoolSession` + `OMPI_MCA_pml=ucx`**：10 ms 即可达 **97%–99.95%** 跨节点并行效率，1 ms 仍保持 **>60,000 tasks/s**。
3. **使用 `dask-mpi` 时开启 `use_actors=True` 并绑定高速网卡 `--interface <iface>`**：热路径绕过中心 Scheduler 提速 **2×–3.9×**，并避免误走千兆管理网引发 **>30×** 传输退化。
4. **大型只读状态务必配合 `pool.scatter(..., broadcast=True)` 与 `MethodCacheSpec`**：20–80 MB 负载可获 **25×–309×** 加速。
5. **以 `detect_available_cpus()` 替代 `os.cpu_count()`**：在 cgroup / Slurm 部分核分配场景下精确读取可用核数，避免超配。
