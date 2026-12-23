# 并行与 Slurm 超算示例

本页演示如何使用 `arrayff.parallel`，在不重写物理 Worker 逻辑的前提下，将计算从单机多核无缝扩展到跨节点 RDMA Slurm 超算集群。

## 1. 无状态批量映射（`parallel_map` 与 `executor_map`）

自适应分块自动合并细粒度任务；在本地进程池与 Joblib 后端上，大型 NumPy 数组（或数组字典）自动经由零拷贝 POSIX 共享内存传递：

```python
import numpy as np
from arrayff.parallel import ProcessExecutor, detect_available_cpus, executor_map

def score_structure(idx: int, ref_table: np.ndarray) -> float:
    return float(ref_table[idx % len(ref_table)]) + 0.5 * idx

ref_table = np.linspace(0.0, 1.0, 2_000_000, dtype=np.float64)  # 约 16 MB
nworkers = min(8, detect_available_cpus())

with ProcessExecutor(nworkers=nworkers, worker_threads=1) as ex:
    scores = executor_map(
        ex,
        score_structure,
        range(2000),
        shared_args=(ref_table,),  # 零拷贝 POSIX SHM + 自适应分块
    )
print("共评估:", len(scores), "首项结果:", scores[0])
```

## 2. 单机常驻池与缓存亲和调度（`LocalWorkerPool`）

在常驻 Worker 槽位内预热势函数，并通过 `pool.scatter(..., broadcast=True)` + `MethodCacheSpec` + `WorkerCacheMixin` 避免重复序列化大型只读数组：

```python
# 保存为 meam_worker.py（供示例 2、3、4 复用）
import numpy as np
from ase import Atoms
from ase.build import bulk
from arrayff.parallel import (
    LocalWorkerPool,
    MethodCacheSpec,
    WorkerCacheMixin,
    iter_ordered_pool,
)

class MEAMWorker(WorkerCacheMixin):
    def __init__(self, slot: int) -> None:
        super().__init__()
        from arrayff.data import resolve_potential
        from arrayff.models.meam.meam import MEAM

        self._slot = slot
        self._meam = MEAM(
            resolve_potential("library.meam", "meam"),
            resolve_potential("Cu.meam", "meam"),
            ("Cu",),
            backend="numpy",
        )

    def eval_shifted(self, template_pos: np.ndarray, cell: np.ndarray,
                     numbers: np.ndarray, delta: np.ndarray) -> float:
        atoms = Atoms(
            numbers=numbers,
            positions=template_pos + delta,
            cell=cell,
            pbc=True,
        )
        res = self._meam.evaluate(atoms, properties=("energy", "forces"))
        return float(res["energy"])

if __name__ == "__main__":
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))
    rng = np.random.default_rng(0)
    deltas = [rng.normal(0.0, 0.02, cu.positions.shape) for _ in range(128)]

    specs = {
        "eval_shifted": MethodCacheSpec(
            latest_slots={0: "pos", 1: "cell", 2: "nums"},
            affinity_arg=0,
        )
    }

    with LocalWorkerPool(
        MEAMWorker, size=4, worker_threads=1, method_cache_specs=specs
    ) as pool:
        # 一次性放入零拷贝 POSIX 共享内存
        with (
            pool.scatter(cu.positions.copy(), broadcast=True) as h_pos,
            pool.scatter(cu.cell.array.copy(), broadcast=True) as h_cell,
            pool.scatter(cu.numbers.copy(), broadcast=True) as h_nums,
        ):
            ck = {0: h_pos.key, 1: h_cell.key, 2: h_nums.key}
            energies = list(
                iter_ordered_pool(
                    pool,
                    "eval_shifted",
                    deltas,
                    args_fn=lambda d: (h_pos, h_cell, h_nums, d),
                    cache_keys_fn=lambda _d: ck,
                )
            )
    print(f"完成 {len(energies)} 帧 256 原子 Cu 评估；首帧能量 = {energies[0]:.4f} eV")
```

如需通过单个配置参数在 `"serial"`、`"multiprocessing"`、`"mpi"`、`"dask"`、`"ray"` 或 `"auto"` 之间一键切换后端，请直接调用统一工厂 `get_worker_pool(MEAMWorker, backend=backend, size=4, worker_threads=1)`。

## 3. 跨节点原生 RDMA 常驻池（`MPIWorkerPoolSession`）

完全复用同一个 `MEAMWorker` 类，零调度节点开销、直接运行在硬件 RDMA 点对点通信与两级节点感知层次 `MPI_Bcast` 上：

```python
# 保存为 run_mpi_pool.py
import numpy as np
from ase.build import bulk
from arrayff.parallel import (
    MPIWorkerPoolSession,
    MethodCacheSpec,
    isolate_ase_mpi,
    iter_ordered_pool,
)
from meam_worker import MEAMWorker

def main() -> None:
    isolate_ase_mpi()  # 防止 ASE 误绑定 MPI.COMM_WORLD
    specs = {
        "eval_shifted": MethodCacheSpec(
            latest_slots={0: "pos", 1: "cell", 2: "nums"},
            affinity_arg=0,
        )
    }
    # Rank 0 为驱动端，Rank 1..N-1 作为常驻 Worker 通过 MPI_Isend / Mprobe 响应
    with MPIWorkerPoolSession(
        MEAMWorker,
        worker_threads=1,
        max_inflight_per_worker=2,
        method_cache_specs=specs,
    ) as pool:
        if pool is None:
            return  # 非根 Worker 进程在服务完所有任务后自动安全退出

        cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))
        rng = np.random.default_rng(42)
        deltas = [rng.normal(0.0, 0.02, cu.positions.shape) for _ in range(4096)]

        # 两级节点感知 RDMA + 共享内存 MPI_Bcast（退出上下文自动驱逐 Worker 缓存）
        with (
            pool.scatter(cu.positions.copy(), broadcast=True) as h_pos,
            pool.scatter(cu.cell.array.copy(), broadcast=True) as h_cell,
            pool.scatter(cu.numbers.copy(), broadcast=True) as h_nums,
        ):
            ck = {0: h_pos.key, 1: h_cell.key, 2: h_nums.key}
            energies = list(
                iter_ordered_pool(
                    pool,
                    "eval_shifted",
                    deltas,
                    args_fn=lambda d: (h_pos, h_cell, h_nums, d),
                    cache_keys_fn=lambda _d: ck,
                )
            )
        print(f"MPIWorkerPool（{pool.size} Workers）：完成 {len(energies)} 帧评估")

if __name__ == "__main__":
    main()
```

### 通用 Slurm 超算提交脚本（`MPIWorkerPoolSession` + UCX RDMA）

```bash
#!/bin/bash
#SBATCH -J arrayff-mpi-pool
#SBATCH -p <partition>
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
#SBATCH -t 01:00:00

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 推荐在 OpenMPI 5 RDMA 集群上启用 UCX（跨节点 rc_verbs + 节点内共享内存）
export OMPI_MCA_pml=ucx

mpirun -np "$SLURM_NTASKS" python run_mpi_pool.py
```

## 4. 跨节点 Dask-MPI 直连 Actors 模式（`use_actors=True`）

当需要接入 Dask 生态或动态工作流监控时，建议启用 `use_actors=True`（热路径绕过中心 Scheduler 提速约 **2×**）并绑定高速网络接口（`<iface>`，如 IPoIB / RoCE）：

```python
# 保存为 run_dask_mpi.py
import argparse
import numpy as np
from ase.build import bulk
from arrayff.parallel import (
    DaskWorkerPool,
    MethodCacheSpec,
    bootstrap_dask_mpi,
    isolate_ase_mpi,
    iter_ordered_pool,
)
from meam_worker import MEAMWorker

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", type=str, default=None)
    args = parser.parse_args()

    isolate_ase_mpi()
    bootstrap_dask_mpi(worker_threads=1, interface=args.interface)

    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))
    rng = np.random.default_rng(42)
    deltas = [rng.normal(0.0, 0.02, cu.positions.shape) for _ in range(4032)]
    specs = {
        "eval_shifted": MethodCacheSpec(
            latest_slots={0: "pos", 1: "cell", 2: "nums"},
            affinity_arg=0,
        )
    }

    with DaskWorkerPool(
        MEAMWorker,
        use_mpi=True,
        worker_threads=1,
        interface=args.interface,
        use_actors=True,           # 2 跳 Client<->Worker 直连 RPC（吞吐翻倍）
        method_cache_specs=specs,
        shutdown_mpi_on_exit=True,
    ) as pool:
        with (
            pool.scatter(cu.positions.copy(), broadcast=True) as h_pos,
            pool.scatter(cu.cell.array.copy(), broadcast=True) as h_cell,
            pool.scatter(cu.numbers.copy(), broadcast=True) as h_nums,
        ):
            ck = {0: h_pos.key, 1: h_cell.key, 2: h_nums.key}
            results = list(
                iter_ordered_pool(
                    pool,
                    "eval_shifted",
                    deltas,
                    args_fn=lambda d: (h_pos, h_cell, h_nums, d),
                    cache_keys_fn=lambda _d: ck,
                )
            )
        print(f"DaskWorkerPool（{pool.size} Workers）：完成 {len(results)} 帧评估")

if __name__ == "__main__":
    main()
```

```bash
#!/bin/bash
#SBATCH -J arrayff-dask-mpi
#SBATCH -p <partition>
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
#SBATCH -t 01:00:00

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mpirun -np "$SLURM_NTASKS" python run_dask_mpi.py --interface <iface>
```
