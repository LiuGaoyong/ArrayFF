# Command Line Interface (CLI)

ArrayFF installs the `arrayff` CLI with four subcommands:

- `arrayff train` — fit a `TorchModel` to ASE-readable trajectories (requires `arrayff[torch]`).
- `arrayff eval` — evaluate energy, force, and stress metrics on a test set.
- `arrayff export` — export a trained checkpoint to LAMMPS or JSON parameter files.
- `arrayff mc` — run Metropolis Monte Carlo sampling with NumPy alone (no PyTorch required).

## Training (`arrayff train`)

```bash
# Quick CLI run without a config file
arrayff train --spec lj --data train.extxyz --epochs 50 --lr 1e-3 --out run_lj

# Config file (TOML, YAML, or JSON) with inline overrides
arrayff train config.toml --set train.epochs=200 --set loss.forces=10.0

# Resume an interrupted run
arrayff train config.toml --resume run/last.pt

# Fine-tune from a pre-trained checkpoint
arrayff train config.toml --init-from pretrained/best.pt --out finetuned/
```

Example `config.toml`:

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

## Evaluation & Export (`arrayff eval`, `arrayff export`)

```bash
arrayff eval run/best.pt --data test.extxyz --json metrics.json

# Export single-component checkpoint to native LAMMPS or JSON format
arrayff export run/best.pt --out trained.ffield

# Export multi-component composite model to separate files
arrayff export run/best.pt --out lj=lj.json --out qeq=qeq.json
```

Supported export formats include `.eam.alloy`/`.eam.fs`, `.adp`, `.sw`,
`.tersoff`, `.vashishta`, `.KC`/`.ILP`, `.snapcoeff`, `.ffield`, `.meam`,
`.uf3`, and `.json`.

## Monte Carlo CLI (`arrayff mc`)

`arrayff mc` runs directly on NumPy (without PyTorch):

```bash
arrayff mc --structure cu.xyz --potential emt --temperature 300 --steps 2000
```

Run `arrayff <subcommand> --help` for the complete list of flags.
