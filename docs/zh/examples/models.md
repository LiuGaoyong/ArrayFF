# 势函数调用示例

ArrayFF 为 26 种注册经典力场、反应力场、层间范德华势、色散校正、电荷平衡、查表/混合势与机器学习势提供高度统一的调用接口。

## 1. 内置势文件库与文件型势函数

基于参数文件的势函数会自动从 `arrayff.data` 内置势库解析文件（同样支持传入本地任意路径）：

```python
from ase.build import bulk
from arrayff.data import list_potentials, resolve_potential
from arrayff.models import MEAM, StillingerWeber, Tersoff

# 查看内置 MEAM 势文件列表
print("MEAM 文件:", list_potentials("meam"))

cu = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))

# 1NN MEAM Cu（自动解析内置库文件）
meam = MEAM(
    resolve_potential("library.meam", "meam"),
    resolve_potential("Cu.meam", "meam"),
    ("Cu",),
    backend="numpy",
)
res = meam.evaluate(cu, properties=("energy", "forces", "stress"))
print("MEAM Cu 能量 (eV):", res["energy"])

# Stillinger-Weber 与 Tersoff Si
sw = StillingerWeber(resolve_potential("Si.sw", "sw"), backend="numpy")
tersoff = Tersoff(resolve_potential("SiC.tersoff", "tersoff"), backend="numpy")
print("SW Si:", sw.energy(si), "Tersoff Si:", tersoff.energy(si))
```

## 2. 切换数组后端、JIT 编译与求导模式

```python
from ase.build import bulk
from arrayff.models import EMT, LennardJones

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# 显式 NumPy（零编译开销，适合一次性评估或短任务）
emt_np = EMT(backend="numpy")
e_np, f_np = emt_np.energy_and_forces(atoms)

# 编译态 JAX+JIT（适合长程 MD 与大批量结构弛豫；需安装 arrayff[jax]）
# emt_jax = EMT(backend="jax", jit=True)

# 解析力（亦可通过 arrayff[autograd] / torch / jax 启用 method="autodiff"）
lj = LennardJones(cutoff=8.0, sigma=3.405, epsilon=0.01032, backend="numpy")
e_ana, f_ana = lj.energy_and_forces(atoms, method="analytic")
print(f"EMT E = {e_np:.4f} eV, LJ E = {e_ana:.4f} eV")
```

## 3. 加和组合势：色散（`DFT-D3`）与电荷平衡（`QEq` / `PQEq`）

```python
from ase.build import molecule
from arrayff import ArrayFFCalculator
from arrayff.models import DFTD3, LennardJones
from arrayff.models.electrostatics import PQEq, QEq

water = molecule("H2O")
water.center(vacuum=6.0)

# 方式 A：Python 加号直接组合
qeq = QEq(chi={8: 8.5, 1: 4.5}, J={8: 10.0, 1: 12.0}, shielding=1.0, backend="numpy")
d3 = DFTD3(functional="pbe", damping="bj", backend="numpy")
lj = LennardJones(cutoff=8.0, sigma=3.16, epsilon=0.0067, backend="numpy")
composite = lj + qeq + d3
res = composite.evaluate(water, properties=("energy", "forces", "charges"))
print("组合势总能量:", res["energy"], "电荷分布:", res["charges"])

# 方式 B：表达式字符串挂载为 ASE Calculator（支持规范注册名或别名）
water.calc = ArrayFFCalculator(
    "lj+qeq+d3",
    lj={"sigma": 3.16, "epsilon": 0.0067, "cutoff": 8.0},
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
    dftd3={"functional": "pbe", "damping": "bj"},
    backend="numpy",
)
print("ASE 能量:", water.get_potential_energy())

# 方式 C：可极化电荷平衡（PQEq，103 元素通用预设）
pqeq = PQEq(preset="universal", backend="numpy")
pq_res = pqeq.evaluate(
    water, properties=("energy", "forces", "charges", "shell_displacements")
)
print("PQEq 能量:", pq_res["energy"])
```

## 4. 反应力场（ReaxFF）与 `element_map` 物种映射

```python
from ase.build import bulk, molecule
from arrayff.data import resolve_potential
from arrayff.models import EAM, ReaxFF

ethanol = molecule("CH3CH2OH")
ethanol.center(vacuum=6.0)

reax = ReaxFF(
    resolve_potential("ffield.reax.cho", "reaxff"),
    charges="qeq",
    backend="numpy",
)
e, f = reax.energy_and_forces(ethanol)
print(f"ReaxFF 乙醇: E = {e:.4f} eV, max|F| = {abs(f).max():.4f} eV/A")

# 使用 element_map 将势文件中的物种（"Cu"）映射到目标结构中的原子（"Ag"）
ag = bulk("Ag", "fcc", a=4.09, cubic=True)
eam_mapped = EAM(
    resolve_potential("Cu_zhou.eam.alloy", "eam"),
    element_map={"Cu": "Ag"},
    backend="numpy",
)
print("映射后 EAM 能量 (eV):", eam_mapped.energy(ag))
```

## 5. 批量推理与 PyTorch 端到端参数拟合

```python
from ase.build import bulk
from arrayff.models import EMT

frames = [bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)) for _ in range(4)]
for idx, atoms in enumerate(frames):
    atoms.rattle(stdev=0.02, seed=idx)

batch_out = EMT(backend="numpy").evaluate_batch(
    frames, properties=("energy", "forces", "stress")
)
print("能量形状:", batch_out["energy"].shape)   # (4,)
print("受力形状:", batch_out["forces"].shape)   # (4 * 32, 3)
print("应力形状:", batch_out["stress"].shape)   # (4, 3, 3)
```

使用 `TorchModel` 进行端到端可微分训练（需安装 `arrayff[torch]`）：

```python
import torch
from ase.build import molecule
from arrayff import TorchModel

frames_h2o = []
for seed in range(4):
    w = molecule("H2O")
    w.center(vacuum=6.0)
    w.rattle(stdev=0.03, seed=seed)
    frames_h2o.append(w)

target_energies = torch.zeros(len(frames_h2o), dtype=torch.float64)

model = TorchModel(
    "lj+qeq",
    species=[8, 1],
    qeq={"chi": {8: 8.5, 1: 4.5}, "J": {8: 10.0, 1: 12.0}},
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
out = model(frames_h2o)  # 包含可反传的能量与力
loss = ((out["energy"] - target_energies) ** 2).mean()
loss.backward()
optimizer.step()

# 将训练后的权重直接转换为独立的 ASE 计算器
calc = model.to_calculator()
```

关于 `UF3`/`SNAP` 闭式 `ridge_fit`、`torch.compile` 与原生 LAMMPS 势文件导出，请参见 [力场训练与参数导出](../user-guide/training.md)。
