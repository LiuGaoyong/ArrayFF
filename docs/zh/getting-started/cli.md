# 命令行接口（CLI）

安装 ArrayFF 后自动注册 `arrayff` 命令行工具，包含四个子命令：

- `arrayff train`：基于 `TorchModel` 对 ASE 可读轨迹拟合力场参数（需安装 `arrayff[torch]`）。
- `arrayff eval`：在测试集上评估检查点的能量、力与应力误差指标。
- `arrayff export`：将训练好的权重导出为原生 LAMMPS 势文件或 JSON 参数文件。
- `arrayff mc`：仅基于 NumPy 运行 Metropolis 蒙特卡洛采样（无需 PyTorch）。

## 力场训练（`arrayff train`）

```bash
# 无需配置文件的快速命令行训练
arrayff train --spec lj --data train.extxyz --epochs 50 --lr 1e-3 --out run_lj

# 使用配置文件（支持 TOML / YAML / JSON）并动态覆盖超参
arrayff train config.toml --set train.epochs=200 --set loss.forces=10.0

# 从中断检查点断点续训（完整复现未中断轨迹）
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
valid_fraction = 0.1
energy_shift = "auto"

[loss]
type = "huber"
energy = 1.0
forces = 10.0
stress = 0.0

[train]
optimizer = "adamw"
lr = 3e-5
scheduler = "plateau"
ema_decay = 0.995
epochs = 200
batch_size = 8
patience = 25
device = "cpu"
dtype = "float64"

[output]
dir = "run/"
export = "trained.ffield"
```

## 评估与参数导出（`arrayff eval`、`arrayff export`）

```bash
arrayff eval run/best.pt --data test.extxyz --json metrics.json

# 单组件模型导出为原生 LAMMPS 或 JSON 格式
arrayff export run/best.pt --out trained.ffield

# 多组件组合势分别导出到指定文件
arrayff export run/best.pt --out lj=lj.json --out qeq=qeq.json
```

支持导出的格式包括 `.eam.alloy`/`.eam.fs`、`.adp`、`.sw`、`.tersoff`、`.vashishta`、`.KC`/`.ILP`、`.snapcoeff`、`.ffield`、`.meam`、`.uf3` 与 `.json`。

## 蒙特卡洛命令行（`arrayff mc`）

`arrayff mc` 仅需 NumPy 即可直接运行：

```bash
arrayff mc --structure cu.xyz --potential emt --temperature 300 --steps 2000
```

运行 `arrayff <子命令> --help` 可查看全部可选参数。
