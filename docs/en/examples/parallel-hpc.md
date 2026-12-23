# Parallel & Slurm HPC Examples

This guide shows how to use `arrayff.parallel` from single-workstation batch
maps to multi-node RDMA Slurm HPC pools without rewriting worker logic.

## 1. Stateless Batch Maps (`parallel_map` & `executor_map`)

Adaptive chunking automatically batches fine-grained tasks, while large NumPy
arrays (or dicts of arrays) are shared zero-copy via POSIX shared memory on
local process/joblib backends:

```python
import numpy as np
from arrayff.parallel import ProcessExecutor, detect_available_cpus, executor_map

def score_structure(idx: int, ref_table: np.ndarray) -> float:
    return float(ref_table[idx % len(ref_table)]) + 0.5 * idx

ref_table = np.linspace(0.0, 1.0, 2_000_000, dtype=np.float64)  # ~16 MB
nworkers = min(8, detect_available_cpus())

with ProcessExecutor(nworkers=nworkers, worker_threads=1) as ex:
    scores = executor_map(
        ex,
        score_structure,
        range(2000),
        shared_args=(ref_table,),  # zero-copy POSIX SHM, auto-chunked
    )
print("Computed:", len(scores), "first:", scores[0])
```

## 2. Single-Node Persistent Pool with Cache Affinity (`LocalWorkerPool`)

Keep potentials warm inside worker slots and avoid re-sending large read-only
arrays via `pool.scatter(..., broadcast=True)` + `MethodCacheSpec` +
`WorkerCacheMixin`:

```python
# save as meam_worker.py (imported by examples 2, 3, and 4)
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
        # Stage shared NumPy arrays once into zero-copy POSIX shared memory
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
    print(f"Evaluated {len(energies)} 256-atom Cu frames; E0 = {energies[0]:.4f} eV")
```

To switch backends via a single configuration parameter (`"serial"`,
`"multiprocessing"`, `"mpi"`, `"dask"`, `"ray"`, or `"auto"`), use the unified
factory `get_worker_pool(MEAMWorker, backend=backend, size=4, worker_threads=1)`.

## 3. Multi-Node Native RDMA Pool (`MPIWorkerPoolSession`)

Reuse the **exact same `MEAMWorker` class** across hundreds of Slurm HPC cores
with zero scheduler-rank overhead, hardware RDMA point-to-point streaming, and
two-level node-aware hierarchical `MPI_Bcast`:

```python
# save as run_mpi_pool.py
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
    isolate_ase_mpi()  # Prevent ASE from touching MPI.COMM_WORLD
    specs = {
        "eval_shifted": MethodCacheSpec(
            latest_slots={0: "pos", 1: "cell", 2: "nums"},
            affinity_arg=0,
        )
    }
    # Rank 0 becomes driver; ranks 1..N-1 serve tasks over MPI_Isend / Mprobe
    with MPIWorkerPoolSession(
        MEAMWorker,
        worker_threads=1,
        max_inflight_per_worker=2,
        method_cache_specs=specs,
    ) as pool:
        if pool is None:
            return  # Worker ranks exit cleanly after serving all tasks

        cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))
        rng = np.random.default_rng(42)
        deltas = [rng.normal(0.0, 0.02, cu.positions.shape) for _ in range(4096)]

        # Two-level node-aware RDMA + SHM MPI_Bcast (evicted automatically on exit)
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
        print(f"MPIWorkerPool ({pool.size} workers): {len(energies)} frames done")

if __name__ == "__main__":
    main()
```

### Generic Slurm HPC Script (`MPIWorkerPoolSession` + UCX RDMA)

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

# Recommended on OpenMPI 5 RDMA fabrics (inter-node rc_verbs + intra-node SHM)
export OMPI_MCA_pml=ucx

mpirun -np "$SLURM_NTASKS" python run_mpi_pool.py
```

## 4. Multi-Node Dask-MPI with Direct Actors (`use_actors=True`)

When integrating with Dask ecosystems or dynamic multi-node dashboards, enable
`use_actors=True` and bind the high-speed fabric interface (`<iface>`, e.g.,
IPoIB/RoCE):

```python
# save as run_dask_mpi.py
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
        use_actors=True,          # 2-hop direct Client<->Worker RPCs (2x faster)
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
        print(f"DaskWorkerPool ({pool.size} workers): {len(results)} frames done")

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
