# 蒙特卡洛示例

`arrayff.mc` 中的所有系综采样器均继承自 `ase.optimize.optimize.Dynamics`，因此 `run()`、`irun()`、`attach()`、`trajectory=` 与 `logfile=` 与 `ase.md` 保持完全一致的交互习惯。

## 1. 正则（NVT）、等温等压（NPT）与微正则（NVE）采样

```python
from ase.build import bulk
from arrayff.mc import NPT, NVE, NVT

atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# 正则系综 NVT（支持逐原子能量模型的局域能量 LocalEnergy 自动加速）
nvt = NVT(atoms.copy(), "emt", temperature=300.0, max_step=0.05, rng=0)
res_nvt = nvt.run(steps=2000, n_equil=500)
print(f"NVT 平均能量 = {res_nvt.mean_energy:.4f} eV, 接受率 = {res_nvt.acceptance}")

# 等温等压系综 NPT（位移 + 体积试探）
npt = NPT(atoms.copy(), "emt", temperature=300.0, pressure=0.0, rng=1)
res_npt = npt.run(steps=2000, n_equil=500)
print(f"NPT 平均体积 = {res_npt.volumes.mean():.2f} A^3")

# 微正则系综 NVE（Creutz demon）
nve = NVE(atoms.copy(), "emt", demon_energy=0.1, rng=2)
res_nve = nve.run(steps=1000)
```

## 2. 合金化学有序采样（球形位移 + 异种原子交换）

组合球形位移 `DisplacementMove(shape="sphere")` 与精确满足细致平衡的 `SwapMove`：

```python
import numpy as np
from ase.build import bulk
from arrayff.mc import DisplacementMove, NVT, SwapMove

alloy = bulk("Cu", "fcc", a=3.65, cubic=True).repeat((2, 2, 2))
symbols = np.array(alloy.get_chemical_symbols())
symbols[::2] = "Ni"
alloy.set_chemical_symbols(symbols.tolist())

moves = [
    DisplacementMove(max_step=0.05, shape="sphere", weight=0.7),
    SwapMove(distinct_species=True, weight=0.3),
]
mc = NVT(alloy, "emt", temperature=600.0, moves=moves, rng=7)
res = mc.run(steps=3000, n_equil=500)
print("总接受率:", res.acceptance)
```

## 3. 表面巨正则蒙特卡洛（GCMC）

在指定高度窗口 `z_bounds` 内进行吸附物插入与删除，同时通过 ASE `FixAtoms` 约束严格保护底层催化剂基底：

```python
from ase.build import fcc111
from ase.constraints import FixAtoms
from arrayff.mc import DisplacementMove, GrandCanonical, InsertDeleteMove

slab = fcc111("Cu", size=(3, 3, 4), vacuum=8.0)
z_top = slab.positions[:, 2].max()
# 固定底层金属原子，防止被位移或删除
slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < z_top - 0.5))

gcmc = GrandCanonical(
    slab,
    "emt",
    temperature=500.0,
    chemical_potential=-3.2,
    elements=[29],
    moves=[
        DisplacementMove(max_step=0.08, weight=0.5),
        InsertDeleteMove(
            elements=[29],
            chemical_potential=-3.2,
            z_bounds=(z_top + 1.0, z_top + 5.0),
            weight=0.5,
        ),
    ],
    rng=12,
)
res = gcmc.run(steps=1000, n_equil=200)
print("最终原子数:", len(slab), "平均原子数:", res.n_atoms.mean())
```

## 4. 力偏置（fbMC）与时间戳蒙特卡洛（tfMC）

借助集体力偏置加速越垒扩散，并依据 Mees *et al.* (2012) 公式累积物理模拟时间：

```python
from ase import units
from ase.build import bulk
from arrayff.mc import ForceBiasMove, NVT, TimeStampedMove

cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))

# Metropolis 修正力偏置 MC
fb = NVT(
    cu.copy(),
    "emt",
    temperature=600.0,
    moves=[ForceBiasMove(delta=0.06, lambda_=0.5, acceptance="metropolis")],
    rng=3,
).run(steps=500)

# 时间戳力偏置 MC（tfMC）；tf.time 为 ASE 内部时间单位（约 10.1805 fs）
tf = NVT(
    cu.copy(),
    "emt",
    temperature=600.0,
    moves=[TimeStampedMove(delta=0.06)],
    rng=4,
).run(steps=500)
time_ps = tf.time[-1] / (1000.0 * units.fs)
print(f"tfMC 累积模拟时间 = {time_ps:.4f} ps（{tf.time[-1]:.4f} ASE 时间单位）")
```

## 5. 无缝接入外部 ASE 计算器

将任意第三方 ASE `Calculator` 传入 `NVT` / `NPT` / `GrandCanonical` 时，ArrayFF 会自动使用 `ExternalASEPotential` 包装（并复用独立缓冲结构，避免破坏外部计算器缓存）：

```python
from ase.calculators.emt import EMT as ASE_EMT
from arrayff.mc import NVT

mc = NVT(cu.copy(), ASE_EMT(), temperature=300.0, max_step=0.04, rng=0)
res = mc.run(steps=200)
```
