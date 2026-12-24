# 命令行接口（CLI）

安装 ArrayFF 后自动注册 `arrayff` 命令行工具，包含五个子命令：

- `arrayff train`：基于 `TorchModel` 对 ASE 可读轨迹拟合力场参数（需安装 `arrayff[torch]`）。
- `arrayff eval`：在测试集上评估检查点的能量、力与应力误差指标。
- `arrayff export`：将训练好的权重导出为原生 LAMMPS 势文件或 JSON 参数文件。
- `arrayff mc`：仅基于 NumPy 运行 Metropolis 蒙特卡洛采样（无需 PyTorch）。
- `arrayff fetch`：列出与下载内置精选通用机器学习势权重（支持国内镜像路由与离线缓存查找）。

## 力场训练（`arrayff train`）

配置生效优先级（由低到高）：内置默认值 `DEFAULTS` → 配置文件（`.toml`、`.yaml`/`.yml` 或 `.json`）→ 专用命令行选项（`--spec`、`--data`、`--epochs`、`--lr`、`--init-from` 等）→ `--set section.key=value` 动态覆盖（按 TOML 语法解析，传入 `null`/`none` 可清空可选项）。

```bash
# 无需配置文件的快速命令行训练
arrayff train --spec lj --data train.extxyz --epochs 50 --lr 1e-3 --energy-shift auto --out run_lj

# 使用配置文件（支持 TOML / YAML / JSON）并动态覆盖超参
arrayff train config.toml --set train.epochs=200 --set loss.forces=10.0 --set model.species=[1,8]

# 从中断检查点断点续训（确定性复现未中断训练轨迹）
arrayff train config.toml --resume run/last.pt

# 从预训练检查点微调
arrayff train config.toml --init-from pretrained/best.pt --out finetuned/
```

典型 `config.toml` 示例：

```toml
[model]
spec = "reaxff"
species = [1, 8]

[model.reaxff]
ffield = "ffield.reax.cho"
charges = "none"
trainable = ["atom", "bond"]

[data]
train = "train.extxyz"
valid_fraction = 0.1             # 或显式指定 valid = "valid.extxyz"
energy_key = "energy"
forces_key = "forces"
stress_key = "stress"
energy_shift = "auto"

[loss]
type = "huber"                   # mse | mae | huber
huber_delta = 0.01
energy = 1.0                     # 每原子能量权重
forces = 10.0
stress = 0.0

[train]
optimizer = "adamw"              # adam | adamw | lbfgs
lr = 3e-5
weight_decay = 0.0
scheduler = "plateau"            # none | plateau | cosine | step
scheduler_factor = 0.5
scheduler_patience = 10
min_lr = 1e-6
ema_decay = 0.995
grad_clip = 1.0
epochs = 200
batch_size = 8
patience = 25
monitor = "loss"                 # loss | energy_mae | energy_rmse | forces_mae | ...
seed = 0
device = "cpu"
dtype = "float64"                # float64 | float32

[output]
dir = "run/"
export = "trained.ffield"        # 多组件可用 {reaxff = "a.ffield", qeq = "b.json"}
```

`best.pt` 与 `last.pt` 完整保存配置、模型权重、优化器状态、数据打乱 RNG 状态与早停计数。当多组件组合势仅指定了单个导出文件时，`arrayff train` 会在第 1 轮训练前立即校验并报错，避免训练完才发现导出配置冲突。

## 评估与参数导出（`arrayff eval`、`arrayff export`）

```bash
arrayff eval run/best.pt --data test.extxyz --device cpu --json metrics.json

# 单组件模型导出为原生 LAMMPS 或 JSON 格式
arrayff export run/best.pt --out trained.ffield

# 多组件组合势分别导出到指定文件或统一导出到目录
arrayff export run/best.pt --out lj=lj.json --out qeq=qeq.json
arrayff export run/best.pt --out exported_params/
```

支持导出的格式包括 `.eam.alloy`/`.setfl`/`.eam.fs`、`.adp`、`.sw`、`.tersoff`/`.tersoff.mod`/`.tersoff.modc`/`.tersoff.zbl`、`.vashishta`、`.KC`/`.KC-full`/`.ILP`、`.snapcoeff`/`.snap`、`.ffield`/`.reax`、`.meam`/`.library`、`.uf3` 与 `.json`。完整对照见 [力场训练与参数导出](../user-guide/training.md#parameter-export-formats)。

## 蒙特卡洛命令行（`arrayff mc`）

`arrayff mc` 仅需 NumPy 即可直接运行，支持 `nvt`、`npt`、`nve` 与 `gcmc` 四种系综：

```bash
# 正则系综 NVT（球形位移 + 轨迹记录）
arrayff mc \
  --structure cu.xyz \
  --potential emt \
  --ensemble nvt \
  --temperature 300 \
  --steps 2000 \
  --n-equil 500 \
  --max-step 0.05 \
  --disp-shape sphere \
  --trajectory mc.traj \
  --seed 42

# 合金 NVT（启用异种近邻成键交换 SwapMove）
arrayff mc \
  --structure alloy.xyz \
  --potential emt \
  --ensemble nvt \
  -T 600 \
  --steps 5000 \
  --swap-weight 0.3 \
  --swap-bonded \
  --swap-cutoff 3.2

# 表面巨正则蒙特卡洛（GCMC，限制垂直高度交换窗口）
arrayff mc \
  --structure slab.xyz \
  --potential emt \
  --ensemble gcmc \
  -T 500 \
  --chemical-potential -3.2 \
  --elements 29 \
  --z-bounds 12.0,16.5 \
  --steps 2000 \
  --workdir run_gcmc
```

运行 `arrayff <子命令> --help` 可查看全部可选参数。

## 预训练 MLIP 权重下载（`arrayff fetch`）

`arrayff fetch` 管理 18 个精选通用机器学习势（`NequIP-OAM-0.1`/`0.2` 与 `DPA4-OMat24`/`OMol25`）的下载、SHA-256 校验与离线目录发现：

```bash
# 列出全部已注册模型、许可证与本地缓存状态
arrayff fetch --list

# 下载指定模型（支持 --mirror auto|official|cn 与 ARRAYFF_MODEL_DIRS 离线目录）
arrayff fetch NequIP-OAM-S-0.1 --mirror cn
```

> 通过 `arrayff fetch` 获取的权重遵循上游各自许可证（例如 DPA-4 权重遵循 `CC-BY-NC-4.0` 非商业许可）。
