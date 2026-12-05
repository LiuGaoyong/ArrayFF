# TODO

记录尚未实施的计划：MEAM 和 ReaxFF 的解析力/应力，以及 PQEq 力对参数的隐式微分。
本文件只是设计文档，不代表已经实现。

## MEAM 和 ReaxFF 解析力与应力

### 动机

当前 ReaxFF 和 MEAM 只有自动微分（autodiff）力，没有解析力。"能量加力"耗时除以"只算能量"耗时的实测倍数：

- ReaxFF 乙醇：numpy 7.6，torch 3.8；
- MEAM Cu256：2.3；
- 作为参照，EAM 的解析力为 1.4。

预计收益：ReaxFF 在 numpy 下最多快 4 到 5 倍，MEAM 约快 1.5 倍。

### 总体做法

参照 LAMMPS 的实现：先求能量对中间量（如 MEAM 的 `rho_l`、ReaxFF 的 `BO`、`Delta`）的导数，
再把这些导数链式传回几何量（原子位置、晶格）。

代码全部通过 `do` 写，因此 torch 后端下的解析力对参数（parameters）仍然可微。
`method="autodiff"` 保留，作为对照和回退路径，不删除。

### MEAM（[src/arrayff/models/meam/meam.py](src/arrayff/models/meam/meam.py)）

1. 每个原子：求 `dE/drho0`、`dE/dGamma`，进而得到 `dE/drho_l`（`l = 0..3`）。
2. 每条边：径向权重 `w_l(r) * fc(r) * S_ij` 对 `r` 的导数，加上角向张量
   `sum w u`、`sum w u u`、`sum w u u u` 对边向量的导数，再加对势 `phi` 的导数。
3. 屏蔽项：`dS_ij/dC_ijk` 乘以 `dC/d(r_ij, r_ik, r_jk)`，在三元组上分摊到三个原子。
4. 应力：边和三元组的 virial 求和。最后把 `capabilities` 切换为有解析力。
5. 检查点：
   - 与 autodiff 一致到 1e-9；
   - LAMMPS 测试通过；
   - 耗时倍数不超过 1.6。

### ReaxFF（[src/arrayff/models/reaxff/](src/arrayff/models/reaxff/)）分项实现

- 3a 回传框架：
  - `bond_state` 额外返回校正链的偏导；
  - 累加 `dE/dBO_ij`（sigma、pi、pi-pi）和 `dE/dDelta_i`，对应 LAMMPS 的 `Cdbo` / `CdDelta`；
  - 依次经 f1、f4、f5 回到 `BO'`，再回到边力。
- 3b 键能、孤对电子、过配位、欠配位：只依赖 `BO` 和 `Delta`。
- 3c vdW 和库仑：用 taper 的径向导数；库仑在固定电荷下求导。
- 3d 键角、惩罚、coalition：在三元组上做几何导数，同时有 `BO` 和 `Delta` 的贡献。
- 3e 二面角、共轭：在四元组上对 `omega` 和两个夹角求导，同时有 `BO` 的贡献。
- 3f 氢键，然后切换 `capabilities`。
- 每个子阶段：已完成分项的力与 autodiff 一致到 1e-9，并对照 LAMMPS 的 `reference.npz`。
  最终耗时倍数目标不超过 2.5。

### 风险

- 这部分要移植 LAMMPS 中上千行导数代码，容易出现符号错误或漏项。逐项与 autodiff 对照是主要保障，
  达不到精度就不切换 `capabilities`。
- torch 下解析力对参数求二阶导，可能抵消一部分收益，需要实测后再决定训练默认走哪条路径。

## PQEq 力对参数的隐式微分

`PQEqTorch` 的力对参数的梯度目前只有显式项，不包含电荷 `q`、壳层位移 `u` 的隐式响应
（即没有对 relax 平衡条件做隐式微分/adjoint）。这一限制已写进 README，隐式微分作为后续工作，
本次不实施。
