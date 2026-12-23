# 性能与并行效率分析

本页汇总 ArrayFF 0.4.0 在 64–4,096 原子规模下的单进程力场推理速度、核心内核优化要点、Slurm 超算 RDMA 互联验证结果以及 1/2/4 节点跨节点并行吞吐与效率实测数据。

## 1. 硅超胞推理速度对比（`ms/step`，CPU）

在 64、216、512 与 1,000 原子扰动金刚石硅超胞上测得的中位耗时（`float64`，Apple M2 CPU，`backend="auto"` → 经典与组合势自动走 JAX+JIT，NequIP 及编译版 `NequIP-OAM-*-0.1.nequip.pth` 走 `torch`，`builder="auto"` 启用 `vesin`，1 步预热 + `1e-3 Å` 原子扰动；见 `tutorial/1-Training-Si/benchmark_speed.py`）：

=== "能量+受力（`energy_and_forces()`，ms/step）"

    | 模型 | 64 原子 | 216 原子 | 512 原子 | 1,000 原子 |
    | --- | ---: | ---: | ---: | ---: |
    | `lj` | 0.62 | 1.25 | 2.54 | 4.46 |
    | `eam` | 0.43 | 0.97 | 1.45 | 2.86 |
    | `uf2` | 0.46 | 1.09 | 1.98 | 2.92 |
    | `uf3` | 3.04 | 6.87 | 13.96 | 25.21 |
    | `uf3+qeq` | 5.43 | 18.53 | 24.65 | 45.33 |
    | `uf3+qeq+lj` | 6.01 | 19.76 | 27.66 | 49.60 |
    | `reaxff` | 3.74 | 6.83 | 12.62 | 21.01 |
    | `nequip`（`layers=2, feat=16`） | 5.22 | 12.53 | 25.71 | 48.29 |
    | `NequIP-OAM-S-0.1` | 5.67 | 14.27 | 32.10 | 59.48 |
    | `NequIP-OAM-M-0.1` | 131.31 | 441.11 | 1035.71 | 2041.77 |
    | `NequIP-OAM-L-0.1` | 577.54 | 1970.54 | 5694.81 | 9545.54 |

=== "仅能量（`energy()`，ms/step）"

    | 模型 | 64 原子 | 216 原子 | 512 原子 | 1,000 原子 |
    | --- | ---: | ---: | ---: | ---: |
    | `lj` | 0.49 | 1.03 | 2.06 | 3.61 |
    | `eam` | 0.41 | 0.73 | 1.16 | 2.21 |
    | `uf2` | 0.39 | 0.91 | 1.50 | 2.24 |
    | `uf3` | 1.98 | 4.76 | 9.28 | 15.74 |
    | `uf3+qeq` | 4.35 | 15.05 | 18.09 | 33.10 |
    | `uf3+qeq+lj` | 4.94 | 16.20 | 20.45 | 36.81 |
    | `reaxff` | 2.24 | 4.59 | 8.47 | 14.01 |
    | `nequip`（`layers=2, feat=16`） | 5.41 | 12.57 | 25.63 | 48.41 |
    | `NequIP-OAM-S-0.1` | 6.09 | 14.33 | 32.12 | 59.70 |
    | `NequIP-OAM-M-0.1` | 174.90 | 461.82 | 1075.57 | 2026.88 |
    | `NequIP-OAM-L-0.1` | 774.92 | 1969.52 | 5691.21 | 12597.62 |

## 2. 数千原子体系全系列测速（2,000–4,096 原子，NumPy）

即时 NumPy `energy_and_forces()` 耗时（`float64`，Apple M2 CPU，`builder="auto"` 启用 `vesin`，预热 Verlet 缓存）：

| 体系 | 原子数 | 势函数 | 预热耗时（ms） |
| --- | ---: | --- | ---: |
| 金刚石 Si（8×8×8 立方） | 4,096 | `Tersoff`（`SiC.tersoff`） | 8.4 |
| FCC Cu（16×16×16） | 4,096 | `LennardJones`（`rc=6.0 Å`） | 8.4 |
| FCC Cu（16×16×16） | 4,096 | `EMT` | 11.5 |
| 金刚石 Si（8×8×8 立方） | 4,096 | `StillingerWeber`（`Si.sw`） | 13.4 |
| 乙醇体系（6×6×6） | 1,944 | `ReaxFF`（`ffield.reax.cho`，`auto` CSR-CG） | 15.3 |
| FCC Cu（16×16×16） | 4,096 | `EAM`（`AlCu.eam.alloy`） | 16.3 |
| FCC Ni（16×16×8） | 2,048 | `ADP`（`Ni.adp`） | 17.6 |
| FCC Cu（16×16×8） | 2,048 | `MEAM`（`library.meam` + `Cu.meam`） | 20.2 |
| 岩盐 NaCl（10×10×10） | 2,000 | `QEq`（`gaussian`，`auto` PME+`minres` 预热） | 20.3 |
| 岩盐 NaCl（10×10×10） | 2,000 | `Coulomb`（`pme`） | 27.8 |
| 双层石墨烯（32×16） | 2,048 | `KolmogorovCrespi`（`CC.KC`） | 37.2 |
| 双层石墨烯（32×16） | 2,048 | `ILP`（`BNCH.ILP`） | 50.4 |
| BCC Ta（10×10×10 立方） | 2,000 | `SNAP`（`Ta06A`） | 85.5 |
| FCC Cu（16×16×8） | 2,048 | `DFTD3`（`pbe`，BJ） | 90.8 |
| BCC Nb（10×10×10 立方） | 2,000 | `UF3`（`Nb.uf3`） | 112.4 |

*（带 `2.5 Å` 真空层的稠密周期 `6×6×6` 乙醇在 `auto` CSR-CG 下耗时 31.3 ms；`skin=0.5` 下带 `1e-4 Å` 扰动的 2,000 原子 NaCl QEq `auto` PME+`minres` 步耗时 91.1 ms。）*

### 其它典型体系与局域 MC 微基准（Apple M2 CPU）

| 体系 | 计算路径 | 耗时 |
| --- | --- | --- |
| ReaxFF 乙醇 9 / 243 原子（NumPy） | 能量 + 解析力 | 0.85 ms / 2.55 ms |
| ReaxFF 乙醇 9 / 243 原子（PyTorch） | 能量 + 解析力 | 1.95 ms / 3.89 ms |
| MEAM Cu 256 原子（NumPy `skin=0.0` / `0.5`） | 能量 + 解析力 | 1.95 ms / 2.78 ms |
| MEAM Cu 256 原子（PyTorch / JAX+JIT，`skin=0.5`） | 能量 + 解析力 | 4.67 ms / 2.98 ms |
| Stillinger-Weber Si 216 原子（NumPy `skin=0.0` / `0.5`） | 能量 + 解析力 | 0.39 ms / 0.58 ms |
| Tersoff Si（216）/ Vashishta SiC（64）（NumPy） | 能量 + 解析力 | 0.63 ms / 1.58 ms |
| SNAP Ta 128 原子（NumPy / JAX+JIT） | 能量 + 解析力 | 6.64 ms / 6.02 ms |
| DFT-D3(BJ) 乙醇 243 原子（NumPy） | 能量 + 解析力 | 1.46 ms |
| PQEq 12 原子周期水盒（6.2 Å，NumPy） | 能量 + 力 + 应力（`auto` / `cg`，`1e-10`） | 11.0 ms / 12.0 ms |
| QEq NaCl 1,000 原子（NumPy） | Ewald `dense` / `auto` PME+`minres` / PME `cg` | 111.2 ms / 10.2 ms / 10.4 ms |
| Coulomb PME NaCl 1,000 原子（NumPy） | 能量 + 解析力 | 14.9 ms |
| 局域 MC（`LocalEnergy`），2,048 原子 Cu（NumPy） | EMT / MEAM / EAM 单步试探 | 1.44 ms / 2.02 ms / 2.75 ms |
| `mic_self_pairs_within`（1,000 原子 NaCl，`rc=5 Å`） | 搜索全部 12,807 对 MIC 近邻 | 2.69 ms |

### 核心势内核优化要点

- **规范无向半边表与截断压缩**：`half_edge_table` 与 `active_indices` 在即时 NumPy/PyTorch 上将对计算减半并剔除 Verlet 皮层冗余，覆盖对势、`EAM`、`EMT`、`ADP`、`SW`、`Tersoff`、`Vashishta`、`MEAM`、`SNAP`、`ILP`/`KC`、`DFTD3` 与 `ReaxFF`。
- **单趟 C 级 `np.add.reduceat` 与 BLAS 缩并**：多列分段求和消除转置拷贝；`ADP`（11 通道）与 `MEAM`（20 角向通道）合并为单次归约；`SNAP` 采用按磁量子数分桶的 `complex128` BLAS 缩并及 SU(2) 半近邻幺正性；`UF3` 使用内点零索引 B 样条与 16k 三体 L2/L3 缓存分块缩并。
- **亚二次静电与 ReaxFF 加速**：`QEq`/`EEM`（$N \ge 512$）自动启用光滑 PME + 零排序 CSR 投影 MINRES；`Coulomb(solver="pme")` 走单次 FFT `fixed_charge_lattice`；`PQEq` 采用 N 格点半边核-核组装 + 缓存 Cholesky；`ReaxFF`（$N \ge 1536$）采用上三角 CSR CG 与紧凑 `B + H` 非键子视图。

## 3. Slurm 超算 RDMA 互联核实结果

在配备高速 InfiniBand / Omni-Path RDMA 互联的双路 128 核 NUMA 计算节点间（OpenMPI 5 + UCX）实测点对点延迟与带宽：

| 跨节点传输通道 | 8 B 单向延迟 | 64 MB 带宽 | 相对带宽倍数 |
| --- | ---: | ---: | ---: |
| **OpenMPI 5 + UCX 硬件 RDMA（`rc_verbs`）** | **9.23 µs** | **5.776 GB/s** | **10.4×** |
| OpenMPI 5 + OFI（`verbs;ofi_rxm`） | 10.8 µs | 3.865 GB/s | 7.0× |
| IPoIB TCP（`btl=self,sm,tcp` 经 IPoIB） | 20.62 µs | 0.555 GB/s | 1.0× |

!!! warning "OpenMPI 5 传输层选择与两级层次广播"
    在部分 OpenMPI 5 集群上，`mtl/ofi`（`verbs;ofi_rxm`）默认优先级高于 UCX。建议显式导出 `OMPI_MCA_pml=ucx`，以同时激活跨节点硬件 `rc_verbs` RDMA 与节点内 `cma`/`posix` 共享内存，并规避上游 `ofi_rxm` 大消息握手异常。

    `MPIWorkerPool` 与 `MPISession` 内部自动构建**两级节点感知层次广播**（通过 `MPI.COMM_TYPE_SHARED` 拆分节点内通信子，跨节点仅由每节点 Leader 执行一次 RDMA 广播，再于节点内并行共享内存扩散），将 128 进程 80 MB 广播耗时由平面 UCX `MPI_Bcast` 的 **24.1–25.2 s 压缩至 0.23–0.26 s（提速 91×–109×）**。

## 4. 多节点常驻工作池吞吐与并行效率（Slurm HPC）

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

## 5. 真实物理负载扩展：256 原子 Cu `MEAM` 能量+力批量求值

单核串行基准：**162.8 frames/s**（约 6.14 ms/帧）。

| 运行配置 | 总帧数 | 耗时 | 吞吐量 | 相对串行加速比 |
| --- | ---: | ---: | ---: | ---: |
| 单核串行 | 1,024 | 6.289 s | 162.8 frames/s | 1.0× |
| `LocalWorkerPool`（1n, 16w） | 1,024 | 0.476 s | 2,152.8 frames/s | 13.2×（82.6% 效率） |
| `LocalWorkerPool`（1n, 32w） | 1,024 | 0.261 s | 3,916.2 frames/s | 24.1×（75.2% 效率） |
| `LocalWorkerPool`（1n, 64w） | 1,024 | **0.171 s** | **5,992.7 frames/s** | **36.8×** |
| `DaskWorkerPool` `registry`（4n, 126w） | 4,032 | 5.600 s | 720.0 frames/s | 4.4×（受中心调度限制） |
| `DaskWorkerPool` `use_actors=True`（4n, 126w） | 4,032 | 2.758 s | **1,462.1 frames/s** | **9.0×（较 registry 提速 2.03×）** |
| **`MPIWorkerPool` UCX RDMA（4n, 127w）** | 4,064 | **0.997 s** | **4,078.0 frames/s** *（峰值 4,201）* | **25.0×（较 Dask 提速 5.66×）** |

## 6. 无状态分块与本地工作站加速

- **自适应分块 `ThreadExecutor.map`**：Linux 超算提速 **11.8×**（4,000 任务 `50.2 → 4.27 ms`），Apple Silicon 提速 **24.2×**（2,000 任务 `8.91 → 0.37 ms`）。
- **自适应分块 `ProcessExecutor` `executor_map`（2,000 任务 + 20 MB SHM）**：Linux 超算提速 **42.2×**（`1,435 → 34.0 ms`），Apple Silicon 提速 **122.4×**（`623.8 → 5.1 ms`）。
- **本地 `LocalWorkerPool`（`kqueue` + 协议 5，4 进程）**：**81,192 tasks/s**（12.3 µs/任务），400 次 20 MB 零拷贝 SHM 任务仅需 **9.6 ms**。

## Slurm 超算满效并行五条黄金法则

1. **务必固定 BLAS/OMP 线程数为 1**：作业脚本中导出 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 并传入 `worker_threads=1`（防止高达 **14.1×** 的跨 NUMA 线程锁争用退化）。
2. **中短粒度（<= 100 ms）跨节点任务首选 `MPIWorkerPoolSession` + `OMPI_MCA_pml=ucx`**：10 ms 即可达 **97%–99.95%** 跨节点并行效率，1 ms 仍保持 **>60,000 tasks/s**。
3. **使用 `dask-mpi` 时开启 `use_actors=True` 并绑定高速网卡 `--interface <iface>`**：热路径绕过中心 Scheduler 提速 **2×–3.9×**，并避免误走千兆管理网引发 **>30×** 传输退化。
4. **大型只读状态务必配合 `pool.scatter(..., broadcast=True)` 与 `MethodCacheSpec`**：20–80 MB 负载可获 **25×–309×** 加速。
5. **以 `detect_available_cpus()` 替代 `os.cpu_count()`**：在 cgroup / Slurm 部分核分配场景下精确读取可用核数，避免超配。
