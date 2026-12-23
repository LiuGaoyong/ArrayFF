# 快速上手

本页介绍 ArrayFF 的核心使用流程：跨数组后端求值势函数、运行蒙特卡洛采样、调用结构优化与混合周期几何工具，以及利用 `arrayff.parallel` 将计算扩展至多核工作站或 Slurm 超算集群。

## 1. 调用势函数（原生接口与 ASE 计算器）

```python
from ase.build import bulk
from arrayff import ArrayFFCalculator, build_potential

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# backend="auto" 自动按 JAX+JIT > PyTorch+JIT > NumPy 优先级选择
pot = build_potential("emt")
energy, forces = pot.energy_and_forces(atoms)
per_atom = pot.energies(atoms)

# 直接作为 ASE Calculator 挂载到 Atoms 对象
atoms.calc = ArrayFFCalculator("emt", backend="numpy")
print("能量 (eV):", atoms.get_potential_energy())
print("最大受力 |F| (eV/A):", abs(atoms.get_forces()).max())
```

## 2. 加和组合势（短程 + 电荷平衡 + 色散）

可通过 `+` 运算符或字符串表达式自由组合多种势函数：

```python
from ase.build import molecule
from arrayff import build_potential

water = molecule("H2O")
water.center(vacuum=6.0)

calc = build_potential(
    "lj+qeq+d3",
    lj={"sigma": 3.16, "epsilon": 0.0067, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    dftd3={"functional": "pbe", "damping": "bj"},
    backend="numpy",
)
res = calc.evaluate(water, properties=("energy", "forces", "charges"))
print("能量 (eV):", res["energy"], "电荷:", res["charges"])
```

亦可在 Python 中直接以 `LennardJones(...) + QEq(...)` 或 `ReaxFF(...) + DFTD3(functional="pbe")` 方式拼接。

## 3. 运行蒙特卡洛采样

`arrayff.mc` 中的采样器完全遵循 `ase.md` / `Dynamics` 接口：

```python
from ase.build import bulk
from arrayff.mc import NVT

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
mc = NVT(atoms, "emt", temperature=300.0, max_step=0.05, rng=42)
result = mc.run(steps=2000, n_equil=500)
print(f"平均能量 = {result.mean_energy:.4f} eV, 接受率 = {result.acceptance}")
```

## 4. 结构弛豫与混合周期近邻查询

```python
from ase.build import fcc111
from arrayff.neighbors import mic_self_pairs_within
from arrayff.optimize import call_optimization

slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
slab.rattle(stdev=0.05, seed=0)

opt = call_optimization(slab, "emt", method="LBFGS", fmax=0.01, logfile=None)
pairs = mic_self_pairs_within(
    opt.latest.positions, opt.latest.cell.array, opt.latest.pbc, cutoff=2.8
)
print(f"是否收敛={opt.converged}, 近邻对数={len(pairs[0])}")
```

更多关于 NEB、Dimer 过渡态搜索、振动频率分析及 `MICKDTree` 的用法，请参见 [结构优化与 MIC 几何](../user-guide/optimization-and-neighbors.md)。

## 5. 一键扩展至多核与超算多节点并行

```python
from ase.build import bulk
from arrayff.parallel import LocalWorkerPool, iter_ordered_pool

class EMTWorker:
    def __init__(self, slot: int) -> None:
        from arrayff.models import EMT
        self._emt = EMT(backend="numpy")

    def eval_energy(self, positions, cell, numbers) -> float:
        from ase import Atoms
        atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
        return float(self._emt.energy(atoms))

cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
tasks = [(cu.positions.copy(), cu.cell.array.copy(), cu.numbers.copy()) for _ in range(64)]

with LocalWorkerPool(EMTWorker, size=4, worker_threads=1) as pool:
    energies = list(
        iter_ordered_pool(pool, "eval_energy", tasks, args_fn=lambda t: t)
    )
print(f"共评估 {len(energies)} 帧；首帧能量 = {energies[0]:.4f} eV")
```

如需将完全相同的 Worker 类扩展至 Slurm 超算多节点、数百核心，只需将 `LocalWorkerPool` 替换为原生 RDMA `MPIWorkerPoolSession` 或 `DaskWorkerPool(use_mpi=True)`，详见 [并行与 Slurm 超算示例](../examples/parallel-hpc.md)。
