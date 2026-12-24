# Command Line Interface (CLI)

ArrayFF installs the `arrayff` CLI with five subcommands:

- `arrayff train` — fit a `TorchModel` to ASE-readable trajectories (requires `arrayff[torch]`).
- `arrayff eval` — evaluate energy, force, and stress metrics on a test set.
- `arrayff export` — export a trained checkpoint to native LAMMPS or JSON parameter files.
- `arrayff mc` — run Metropolis Monte Carlo sampling with NumPy alone (no PyTorch required).
- `arrayff fetch` — list and download curated foundation MLIP weights (with CN mirror and offline cache resolution).

## Training (`arrayff train`)

Configuration precedence (lowest to highest): built-in `DEFAULTS` → config file
(`.toml`, `.yaml`/`.yml`, or `.json`) → CLI flags (`--spec`, `--data`,
`--epochs`, `--lr`, `--init-from`, …) → `--set section.key=value` overrides
(values are parsed as TOML literals, with `null`/`none` clearing optional keys).

```bash
# Quick CLI run without a config file
arrayff train --spec lj --data train.extxyz --epochs 50 --lr 1e-3 --energy-shift auto --out run_lj

# Config file (TOML, YAML, or JSON) with inline overrides
arrayff train config.toml --set train.epochs=200 --set loss.forces=10.0 --set model.species=[1,8]

# Resume an interrupted run (deterministically reproduces uninterrupted training)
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
valid_fraction = 0.1             # or specify `valid = "valid.extxyz"`
energy_key = "energy"
forces_key = "forces"
stress_key = "stress"
energy_shift = "auto"

[loss]
type = "huber"                   # mse | mae | huber
huber_delta = 0.01
energy = 1.0                     # per-atom energy weight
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
export = "trained.ffield"        # or {reaxff = "a.ffield", qeq = "b.json"}
```

`best.pt` and `last.pt` store the config, model weights, optimizer state,
shuffle RNG state, and early-stopping counters. If a composite has two trainable
components and `output.export` points to a single file, `arrayff train` fails
fast before epoch 1.

## Evaluation & Export (`arrayff eval`, `arrayff export`)

```bash
arrayff eval run/best.pt --data test.extxyz --device cpu --json metrics.json

# Export single-component checkpoint to native LAMMPS or JSON format
arrayff export run/best.pt --out trained.ffield

# Export multi-component composite model to separate files or a directory
arrayff export run/best.pt --out lj=lj.json --out qeq=qeq.json
arrayff export run/best.pt --out exported_params/
```

Supported export formats include `.eam.alloy`/`.setfl`/`.eam.fs`, `.adp`,
`.sw`, `.tersoff`/`.tersoff.mod`/`.tersoff.modc`/`.tersoff.zbl`, `.vashishta`,
`.KC`/`.KC-full`/`.ILP`, `.snapcoeff`/`.snap`, `.ffield`/`.reax`,
`.meam`/`.library`, `.uf3`, and `.json`. See
[Training & Export Guide](../user-guide/training.md#parameter-export-formats).

## Monte Carlo CLI (`arrayff mc`)

`arrayff mc` runs directly on NumPy (no PyTorch required) and supports `nvt`,
`npt`, `nve`, and `gcmc` ensembles:

```bash
# Canonical NVT with spherical displacements and trajectory logging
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

# Alloy NVT with bonded heteronuclear swaps
arrayff mc \
  --structure alloy.xyz \
  --potential emt \
  --ensemble nvt \
  -T 600 \
  --steps 5000 \
  --swap-weight 0.3 \
  --swap-bonded \
  --swap-cutoff 3.2

# Surface Grand Canonical MC (GCMC) inside a z-slab window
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

Run `arrayff <subcommand> --help` for the complete list of flags.

## Pretrained MLIP Fetch (`arrayff fetch`)

`arrayff fetch` manages downloads and offline cache discovery across 18 curated
foundation MLIP models (`NequIP-OAM-0.1`/`0.2` and `DPA4-OMat24`/`OMol25`):

```bash
# List all registered models, licenses, and local cache status
arrayff fetch --list

# Fetch a model (supports --mirror auto|official|cn and ARRAYFF_MODEL_DIRS)
arrayff fetch NequIP-OAM-S-0.1 --mirror cn
```

> Upstream model licenses apply to downloaded weights (for example, DPA-4
> checkpoints carry the `CC-BY-NC-4.0` non-commercial license).
