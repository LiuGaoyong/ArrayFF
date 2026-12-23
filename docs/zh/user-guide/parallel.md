# 并行与超算引擎（`arrayff.parallel`）

`arrayff.parallel` 将单机多核与跨节点超算并行统一封装在两层正交协议之下，下游科学计算应用只需编写一次调度逻辑，即可零代码改动地在本地工作站与数百核 Slurm 集群间无缝切换。

## 双层并行架构

1. **无状态任务执行器（`ParallelExecutor`）**：
   - 内置强制依赖后端：`SerialExecutor`、`ThreadExecutor`、`ProcessExecutor`、`JoblibExecutor`（支持按 Worker 初始化的 `state_factory`）。
   - 可选分布式后端：`DaskExecutor`（`DaskSession`）、`RayExecutor`（`RaySession`）、`MPIExecutor` / `MPISession`（共享状态走两级节点感知层次原始字节 `MPI_Bcast`）。
   - 统一工厂与高层接口：`get_executor(backend=...)`、`parallel_map()`、`executor_map()`、`iter_ordered()`、`ReorderBuffer`。
   - 自适应分块（`chunksize=None`）在 `ThreadExecutor`、`ProcessExecutor`、`JoblibExecutor`、`DaskExecutor`、`RayExecutor`、`executor_map` 与 `parallel_map` 上自动合并细粒度任务，将 IPC 与 Future 调度开销降低 **25×–120×**。
2. **常驻有状态工作池（`WorkerPoolProtocol`）**：
   - 可直接实例化或通过 `get_worker_pool(factory, backend=...)` 按后端名创建。
   - `SerialWorkerPool`：单进程参考实现。
   - `LocalWorkerPool`：基于操作系统原生 `epoll`/`kqueue`（`selectors.DefaultSelector`）事件循环、Pickle 协议 5 原始字节帧、`/dev/shm` 两阶段并行工厂启动、零拷贝 POSIX 共享内存广播（`SharedArrayBundle`，只读打开绕过 Python 3.12 `resource_tracker` 竞争）、$O(1)$ 缓存亲和调度、`submit_many`、Worker 崩溃自动拉起及两阶段并行退出。
   - `MPIWorkerPool` / `MPIWorkerPoolSession`：零调度节点开销的 SPMD 常驻池，直接基于非阻塞 `MPI_Isend` 与 MPI-3 匹配接收 `Mprobe`/`Improbe`/`Message.Recv` 原始协议-5 字节帧，内置**两级节点感知层次 `MPI_Bcast`**（`MPI.COMM_TYPE_SHARED` 节点内共享内存 + 每节点单 Leader 跨节点 RDMA 广播，将 128 进程 80 MB 广播提速 **91×–109×**）、面向超 2 GiB 序列化消息的透明 1 GiB 自动分块（$\le 1$ GiB 常规消息零额外开销）、大消息 rendezvous 反压保护及句柄退出时自动驱逐 Worker 缓存。
   - `DaskWorkerPool` / `DaskMPISession`（`bootstrap_dask_mpi()`）：$O(1)$ 回调驱动完成队列、工厂单包分发、可选 `coalesce_ms` 结果合并，以及可选 `use_actors=True` 直连 2 跳 Client↔Worker RPC（支持 Actor 广播驻留与回调通知，热路径彻底绕过中心 Scheduler）。
   - `RayWorkerPool`：以统一 `WorkerPoolProtocol` 封装 `RayActorPool`，支持 $O(1)$ 缓存亲和、`submit_many` 与 Plasma 引用清理。

## 核心机制

### $O(1)$ 缓存亲和调度（`MethodCacheSpec` + `WorkerCacheMixin`）

通过 `MethodCacheSpec` 与 `BroadcastHandle` 声明只读大对象（如力场参数、表面模板或机器学习势权重）：

- 驱动端在每次提交仅计算一次缓存键（`precomputed_keys`），经由 `_SlotScheduler` 的 `(slot_name, key) -> set[slot]` 倒排索引在 $O(1)$ 时间内路由到已持有该数据的空闲 Worker，并将链路上的实参替换为极小的 `CACHE_SENTINEL` 占位符。
- `pool.scatter(value, broadcast=True)` 针对不同后端自动择优：本地进程池与 Joblib 走零拷贝 POSIX 共享内存（同时支持单个 `np.ndarray` 与 `dict[str, np.ndarray]`）；`MPIWorkerPool` 走两级节点感知层次 `MPI_Bcast`（退出上下文时自动驱逐 Worker 缓存）；`RayWorkerPool` 走 Plasma；`DaskWorkerPool(use_actors=True)` 走 Actor 驻留广播，标准 `DaskWorkerPool` 走 `client.scatter(..., broadcast=True)`。

### 超算环境安全守卫

- **`detect_available_cpus()`**：优先读取 Linux `os.sched_getaffinity(0)` 与 `SLURM_CPUS_PER_TASK` / `SLURM_CPUS_ON_NODE`，彻底避免在 cgroup 绑核分配下因 `os.cpu_count()` 误判整机核数而导致进程严重超配。
- **`limit_threads(n)` / `thread_limit_context(n)` / `apply_thread_budget()`**：固定每个 Worker 的 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`NUMEXPR_NUM_THREADS` 与 PyTorch 线程数，防止跨 NUMA 线程锁竞争。
- **`isolate_ase_mpi()`**：隔离 ASE 的全局 MPI 绑定（同时支持 ASE >= 3.30 的 `ASE_PARALLEL_WORLD_HOOK`），防止任务级并行 Worker 误抢 `MPI.COMM_WORLD`。
- **`in_worker_process()`**：供下游库检测自身是否位于外层工作进程中，安全退化为串行防止嵌套并发风暴。

## 后端选型速查

| 任务模式 | 单机 / 单节点 | 跨节点 Slurm HPC |
| --- | --- | --- |
| 释放 GIL 的无状态 NumPy / I/O 批处理 | `ThreadExecutor`（`thread`） | — |
| 无状态 CPU 批量计算（含大型只读数组） | `ProcessExecutor` / `JoblibExecutor` | `MPISession` / `MPIExecutor` |
| 有状态常驻 Worker（势函数、缓存、OTF-KMC、弛豫） | `LocalWorkerPool`（`multiprocessing`） | **`MPIWorkerPoolSession`**（最低延迟、原生 RDMA）或 `DaskWorkerPool(use_mpi=True, use_actors=True)` |
| 多 GPU / 异构动态集群 | `RayWorkerPool` | `RayWorkerPool` / `DaskWorkerPool` |

完整可运行代码与实测数据请参阅 [并行与 Slurm 超算示例](../examples/parallel-hpc.md) 与 [性能与并行效率分析](performance.md)。
