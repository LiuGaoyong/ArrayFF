# 科研完整教程

仓库 [`tutorial/`](https://github.com/LiuGaoyong/ArrayFF/tree/main/tutorial) 目录内置三个端到端科研工作流，均提供完整 Python 脚本、交互式 Jupyter Notebook（含中英版本）以及预计算结果数据。

## 1. Cu(001) 表面扩散：tfMC 与 MD / TST 对比（`tutorial/0-Diffusion-tfMC`）

- **物理体系**：采用内置 `Cu_mishin1.eam.alloy` 与 `Cu_zhou.eam.alloy` 研究 Cu(001) 表面单吸附原子的跃迁与交换扩散，定量对比时间戳力偏置蒙特卡洛（`TimeStampedMove`，Mees *et al.* 2012）、经典分子动力学（MD）与一维过渡态理论（TST）。
- **核心文件**：
  - Notebook：[`tfMC_zh.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/tfMC_zh.ipynb)（中文）· [`tfMC.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/tfMC.ipynb)（EN）
  - 数学推导梳理：[`tfMC.md`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/tfMC.md)
  - 批处理脚本：[`run_diffusion.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/run_diffusion.py)

```bash
cd tutorial/0-Diffusion-tfMC
python run_diffusion.py
```

## 2. 硅体系多力场训练与微调基准（`tutorial/1-Training-Si`）

- **物理与训练内容**：在 64 原子硅 AIMD 轨迹（`sitraj.xyz`）上使用 `arrayff train`（涵盖 TOML、YAML、JSON 三种配置格式）从头训练与微调 `lj`、`eam`、`uf2`、`uf3`、`uf3+qeq`、`uf3+qeq+lj`、`reaxff` 与 `nequip`，并在 64–1,000 原子超胞上与编译版 `NequIP-OAM-S/M/L/XL-0.1` 对比 CPU 推理速度。
- **核心文件**：
  - 说明与 Notebook：[`README.md`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/README.md) · [`Training_Si.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/Training_Si.ipynb)
  - 数据准备与测速脚本：[`prepare_data.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/prepare_data.py) · [`benchmark_speed.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/benchmark_speed.py)

```bash
cd tutorial/1-Training-Si
python prepare_data.py                 # 离线合成模式: python prepare_data.py --synthetic
arrayff train configs/uf3_scratch.yaml
arrayff eval runs/uf3_scratch/best.pt --data data/si_test.extxyz
python benchmark_speed.py
```

## 3. 混合 GCMC–MD 表面吸脱附与重构（`tutorial/2-Adsorption-GCMC-MD`）

- **物理体系**：交替执行 `GrandCanonical` 吸脱附试探与 MD 弛豫，研究：(a) 基于内置 `NiAlH_jea.eam.alloy` 的 Ni(111)（64 / 400 / 1,936 个 Ni 原子）表面及次表层氢吸附等温线与演化；(b) 基于 `NequIP-OAM-S-0.1` 的 Pd(111)（36 / 400 个 Pd 原子）C + H 多物种共吸附与表面重构。
- **核心文件**：
  - Notebook：[`GCMC_MD_zh.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/2-Adsorption-GCMC-MD/GCMC_MD_zh.ipynb)（中文）· [`GCMC_MD.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/2-Adsorption-GCMC-MD/GCMC_MD.ipynb)（EN）
  - 批处理脚本：[`run_gcmc_md.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/2-Adsorption-GCMC-MD/run_gcmc_md.py)

```bash
cd tutorial/2-Adsorption-GCMC-MD
python run_gcmc_md.py
```
