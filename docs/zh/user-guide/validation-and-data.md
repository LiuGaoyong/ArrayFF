# 验证精度、内置势库与已知局限

ArrayFF 中的每一种内置势函数均经过外部权威引擎（LAMMPS `lmp_serial`、ASE 或 `NequIPCalculator`）对照，以及能量、受力与应力的自动微分 / 有限差分严格核验。

## 1. 与参考标准（LAMMPS / ASE / Autodiff）的精度对照

在 `float64`（`backend="numpy"`）下通过 `src/tests-benchmark/bench_lammps_accuracy.py` 对多帧扰动与微应变结构测得的能量 MAE 与受力 RMSE：

| 模型 | 变体 / 文件 | 体系（帧数） | 参考标准 | 能量 MAE (eV/atom) | 受力 RMSE (eV/Å) | 备注 |
| --- | --- | --- | --- | ---: | ---: | --- |
| `lj` | 平移截断 `lj/cut` | Ar FCC 32 原子 (5) | LAMMPS `lj/cut` | 1.14e-16 | 4.46e-16 | |
| `lj93` | `GeneralizedLJ(9, 3)` | Ar FCC 32 原子 (5) | LAMMPS `mie/cut` (9,3) | 1.39e-16 | 2.42e-16 | |
| `morse` | 平移 `Morse` | Ar FCC 32 原子 (5) | LAMMPS `morse` | 1.33e-16 | 5.43e-16 | |
| `buck` | 原子对表 `Buckingham` | NaCl 64 原子 (5) | LAMMPS `buck` | 2.66e-16 | 5.05e-15 | |
| `zbl` | `ZBL(1.0, 2.2)` | 稠密 SiC 8 原子 (5) | LAMMPS `zbl` | 3.30e-14 | 5.28e-14 | |
| `eam` (alloy) | `Cu_zhou.eam.alloy` | Cu FCC 32 原子 (5) | LAMMPS `eam/alloy` | 8.70e-15 | 1.17e-12 | |
| `eam` (alloy) | `AlCu.eam.alloy` | AlCu FCC 32 原子 (5) | LAMMPS `eam/alloy` | 9.87e-04 | 5.60e-03 | 粗网格 `drho=1.04`（not-a-knot vs LAMMPS 五点样条） |
| `eam` (FS) | `AlFe_mm.eam.fs` | AlFe BCC 16 原子 (5) | LAMMPS `eam/fs` | 1.92e-11 | 3.75e-07 | |
| `adp` | `AlCu.adp` | AlCu FCC 32 原子 (5) | LAMMPS `adp` | 3.59e-12 | 4.01e-08 | |
| `sw` | `Si.sw` | Si 金刚石 64 原子 (5) | LAMMPS `sw` | 5.68e-15 | 2.13e-14 | |
| `sw` (多元素) | `GaN.sw` | GaN 纤锌矿 32 原子 (5) | LAMMPS `sw` | 8.53e-15 | 2.68e-14 | |
| `tersoff` | `SiC.tersoff` | SiC 闪锌矿 64 原子 (5) | LAMMPS `tersoff` | 8.35e-15 | 1.08e-13 | |
| `tersoff` (mod) | `Si.tersoff.mod` | Si 金刚石 64 原子 (5) | LAMMPS `tersoff/mod` | 3.02e-15 | 2.36e-14 | |
| `tersoff` (zbl) | `SiC.tersoff.zbl` | SiC 闪锌矿 64 原子 (5) | LAMMPS `tersoff/zbl` | 1.14e-08 | 1.56e-07 | |
| `vashishta` | `SiC.vashishta` | SiC 闪锌矿 64 原子 (5) | LAMMPS `vashishta` | 1.46e-14 | 3.25e-14 | |
| `meam` (1NN) | `library.meam` + `Cu.meam` | Cu FCC 32 原子 (5) | LAMMPS `meam` | 5.56e-11 | 1.84e-08 | |
| `meam` (2NN) | `library_2nn` + `MoCoNi...` | MoCo B2 16 原子 (5) | LAMMPS `meam` | 8.24e-11 | 2.37e-08 | |
| `kc` (`full`) | `CC.KC-full` | 双层石墨烯 16 原子 (5) | LAMMPS `kolmogorov/crespi/full` | 1.04e-16 | 6.94e-16 | |
| `kc` (`z`) | `CC.KC` | 双层石墨烯 16 原子 (5) | LAMMPS `kolmogorov/crespi/z` | 4.89e-17 | 8.63e-16 | |
| `ilp` | `BNCH.ILP` | 双层石墨烯 16 原子 (5) | LAMMPS `ilp/graphene/hbn` | 1.84e-16 | 4.93e-16 | |
| `snap` (线性) | `Cu_Zuo_JPCA2020` | Cu FCC 32 原子 (5) | LAMMPS `snap` | 9.24e-15 | 7.35e-15 | |
| `snap` (二次) | `Si_Zuo_JPCA2020.quadratic` | Si 金刚石 8 原子 (5) | LAMMPS `snap` | 4.26e-15 | 7.60e-15 | |
| `snap` (多化学) | `InP_JCPA2020` (`chemflag=1`) | InP 闪锌矿 8 原子 (5) | LAMMPS `snap` | 3.38e-15 | 1.00e-10 | |
| `coul` (`direct`) | 团簇 `direct` | Na4Cl4 团簇 8 原子 (5) | LAMMPS `coul/cut` | 3.11e-15 | 1.30e-15 | |
| `coul` (`ewald`) | 周期 `ewald` | NaCl 64 原子 (5) | LAMMPS `coul/long` (ewald) | 7.30e-07 | 4.42e-07 | `ewald_accuracy=1e-8` |
| `coul` (`pme`) | 光滑 PME (`h=0.35 Å`) | NaCl 64 原子 (5) | LAMMPS `coul/long` (ewald) | 1.88e-05 | 1.38e-04 | 三次 B 样条 FFT 网格误差 |
| `coul` (`dsf`) | 阻尼平移力 | NaCl 64 原子 (5) | LAMMPS `coul/dsf` | 1.49e-06 | 6.46e-08 | LAMMPS `coul/dsf` 采用 A&S 多项式近似 `erfc` (~1.5e-7) |
| `coul` (`wolf`) | Wolf (`alpha=0.2`) | NaCl 64 原子 (5) | LAMMPS `coul/wolf` (E) / `Autodiff` (F) | 6.75e-15 | 5.94e-16 | LAMMPS `coul/wolf` 受力非保守；受力与 Autodiff 对齐 |
| `uf2` | `Nb.uf3` | Nb BCC 16 原子 (5) | LAMMPS `uf3 2` | 2.65e-12 | 3.20e-14 | |
| `uf3` | `Nb.uf3` | Nb BCC 16 原子 (5) | LAMMPS `uf3 3` | 2.98e-12 | 1.50e-13 | |
| `reaxff` | `ffield.reax.cho` | C/H/O 分子与周期盒 (10) | LAMMPS `reaxff` + `qeq/reaxff` | 3.44e-15 | 8.06e-14 | 全部 14 项与电荷均对齐至 1e-9 |
| `emt` | 7 种 FCC 金属 | Cu/Ag/Au/Ni/Al/Pd/Pt (7) | ASE `EMT` | 4.28e-16 | 6.76e-15 | |
| `nequip` | `NequIPGNNModel` | Si 金刚石 8 原子 (5) | `NequIPCalculator` | 3.47e-18 | 2.05e-16 | |
| `qeq` | 高斯 Ewald / 屏蔽核 | NaCl 8 原子 (5) / (H2O)2 (5) | `Autodiff` + LAMMPS `qeq/shielded` | 2.66e-15 | 2.80e-15 | 应力 RMSE 2.24e-16 eV/Å³；电荷 MAE 2.87e-15 e |
| `eem` | 高斯 Ewald / 屏蔽核 | NaCl 8 原子 (5) / (H2O)2 (5) | `Autodiff` + LAMMPS `qeq/shielded` | 2.66e-15 | 2.80e-15 | 应力 RMSE 2.24e-16 eV/Å³；电荷 MAE 2.87e-15 e |
| `pqeq` | 周期核-壳 Ewald | H2O 周期盒 6 原子 (5) | `Autodiff`（解析 vs 自动微分） | 5.80e-14 | 1.59e-12 | 应力 RMSE 3.44e-15 eV/Å³ |

此外，`DFTD3`（`bj`/`bjm`/`zero`/`zerom`）在团簇与周期体系上均经 `method="autodiff"` 与有限差分验证力与应力；`Tersoff`（`tersoff/mod/c`、`Si.tersoff.modc`）及 2NN `MEAM` 的 $L1_2$ / `delta(i,j)` / `ialloy=1` 均通过 LAMMPS 实测对齐；蒙特卡洛采样器通过能量均分、理想气体 $\langle V \rangle$/$\langle N \rangle$、NVE 能量守恒与 LAMMPS `fix tfmc` 对照验证。

### 本地复现离线快照与在线 LAMMPS 验证

```bash
python src/tests-benchmark/bench_lammps_accuracy.py          # 基于离线 .npz 快照验证
python src/tests-benchmark/bench_lammps_accuracy.py --live   # 调用本机 LAMMPS 实时比对
pytest -q -m "not slow"                                      # 快速测试集 + 离线快照
pytest -q -m slow                                            # JAX 编译 + 实时 LAMMPS
```

## 2. 内置势文件库（`arrayff.data`）

ArrayFF 在 `src/arrayff/data/` 下随包内置 **11 个家族共 141 个已验证势参数文件**。所有文件型势函数均支持直接传入精确文件名或无歧义词干自动检索，也可通过 Python 接口查询：

```python
from arrayff.data import available_kinds, list_potentials, resolve_potential

print("势家族列表:", available_kinds())
print("内置 ReaxFF 文件:", list_potentials("reaxff"))
path = resolve_potential("Cu_zhou.eam.alloy", "eam")
```

| 势家族（`kind`） | 文件数 | 代表文件 |
| --- | ---: | --- |
| `adp` | 2 | `AlCu.adp`、`Ni.adp` |
| `dispersion` | 1 | `param_dftd3.npz`（94 元素 `Z=1–94` Grimme DFT-D3 参考表） |
| `eam` | 21 | `Cu_zhou.eam.alloy`、`Cu_mishin1.eam.alloy`、`AlCu.eam.alloy`、`AlFe_mm.eam.fs`、`NiAlH_jea.eam.alloy`、`CuAgAuNiPdPt..._Zhou04.eam.alloy` |
| `interlayer` | 11 | `CC.KC`、`CC.KC-full`、`BNCH.ILP`、`BNC_MBD_bulk.ILP`、`CHAu.ILP` |
| `meam` | 9 | `library.meam`、`Cu.meam`、`Ni.meam`、`AlSiMgCuFe.meam`、`MoCoNiVFeAlCr_2nn.meam` |
| `reaxff` | 19 | `ffield.reax.cho`、`ffield.reax.ZnOH`、`AgZnO.ff`、`AuCSOH.ff`、`CuCHO.ff`、`CuSCHO.ff`、`PtO.ff`、`ffield.CeO`、`ffield.reax.NiYSZCHO` |
| `snap` | 54 | `Ta06A`、`Cu_Zuo_JPCA2020`、`Si_Zuo_JPCA2020`（线性与二次）、`InP_JCPA2020`、`WBe_Wood_PRB2019` |
| `sw` | 4 | `Si.sw`、`GaN.sw`、`CdTe.sw`、`CdTeZnSeHgS0.sw` |
| `tersoff` | 14 | `Si.tersoff`、`Si.tersoff.mod`、`Si.tersoff.modc`、`SiC.tersoff`、`SiC.tersoff.zbl`、`SiC_1990.tersoff`、`BNC.tersoff`、`GaN.tersoff` |
| `uf3` | 1 | `Nb.uf3` |
| `vashishta` | 5 | `SiC.vashishta`、`InP.vashishta`、`SiO.1990.vashishta`、`SiO.1994.vashishta`、`SiO.1997.vashishta` |

## 3. 已知局限（Limitations）

- **ReaxFF**：训练过程中三键开关（整数）、原子质量、氢键类型及已存在的相互作用组合保持初始 `ffield` 设置不变；不提供逐原子能量；尚未支持 ReaxFF-LG 格式（`ffield.reax.lg`）。使用 `ReaxFFTorch` 对电荷参数（`chi`、`eta`、`gamma`）进行力匹配训练时，请开启 `charge_response="relaxed"`。
- **MEAM**：`ibar=3` 仅经 `method="autodiff"` 校验，尚未对照 LAMMPS 实测；LAMMPS 短距 `zbl`、`erose_form=1`、`mixture_ref_t` 与 `gsmooth_factor` 尚未实现。
- **ILP**：当前仅实现单原子层二维材料的 `ilp/graphene/hbn` 自动分层与 3 近邻法向构建，尚不支持需要 `ilp/tmd` 6 近邻亚层法向的三原子层 TMD 势文件（`MoS2.ILP`、`TMD.ILP`）。
- **GCMC（带 `z_bounds` 的 `InsertDeleteMove`）**：要求侧向晶矢正交（`cell[0, 2] == cell[1, 2] == 0`）且 `z_bounds` 严格位于 `[0, L_z)` 内（或 `pbc[2] == False`）。
- **组合势组件字典键名**：向 `build_potential` / `ArrayFFCalculator` / `TorchModel` 传入分组件字典时需使用规范注册名（如 `dftd3={...}`，而非别名 `d3={...}`）。
- **DFT-D3**：仅实现两体 Grimme D3 色散项（`bj`、`bjm`、`zero`、`zerom`），未包含三体 Axilrod-Teller-Muto（ATM）项。
- **PQEq**：`relax(tol=1e-12)` 受限于双精度浮点极限（壳层梯度可能在 `1e-12` 至 `5e-12` 附近收敛停滞）；强外场下的部分团簇在默认参数下可能不收敛；`PQEqTorch` 稠密与 MINRES 灵敏度阈值（`implicit_dense_max_size=128`）与硬件相关。生产计算请使用 `preset="universal"`（103 元素，Naserifar 2017）或显式参数，而非 5 元素原型表 `preset="default"`。
- **电荷平衡边界条件**：`QEq`、`EEM` 与 `PQEq` 的 Ewald/PME 求解器支持 0D 团簇与 3D 周期晶胞，暂不支持 1D/2D 混合周期边界。
- **未启用 `jit` 的 JAX**：逐算子分发与即时编译比 NumPy 慢 3–30×，使用 `backend="jax"` 时务必开启 `jit=True`。
- **EMT**：截断半径由当前参数表中最大 `s0` 决定，自定义子集元素表的截断半径会小于 ASE 全表（除非显式传入 `cutoff=`）。
- **`TorchModel(compile=True)`**：CPU 编译耗时（4–50 s）仅在长训练轮次下划算；触及 TorchDynamo 重编译上限时会静默退回即时模式；尚未在 GPU 上实测。
