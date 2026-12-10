# Tutorial 1: Training Potentials on Silicon (Si)

Inspired by [`mir-group/nequip-tutorial`](https://github.com/mir-group/nequip-tutorial),
this tutorial demonstrates how to train and fine-tune multiple force fields in
**ArrayFF** on the 64-atom Silicon AIMD trajectory (`sitraj.xyz`):

- **Pairwise**: `lj` (Lennard-Jones)
- **Many-body tabulated**: `eam` (EAM `setfl`, trainable splines)
- **Spline MLIP**: `uf2`, `uf3` (2-body & 3-body cubic B-splines)
- **Composite**: `uf3+qeq`, `uf3+qeq+lj` (3-body B-splines + periodic Gaussian-kernel Ewald QEq + LJ)
- **Reactive**: `reaxff`
- **External Equivariant GNN**: `nequip` (optional extra: `pip install arrayff[nequip]`)

All examples cover both **training from scratch** and **fine-tuning** (either
from a previous checkpoint via `--init-from` / `model.init_from`, or from a
bundled potential file in `arrayff.data` with `element_map`), and demonstrate
ArrayFF's CLI configuration support across **TOML**, **YAML** and **JSON**.

---

## 1. Prepare the Dataset

The dataset (`sitraj.xyz`) is downloaded from `mir-group/nequip-tutorial` and
split into `data/si_train.extxyz`, `data/si_valid.extxyz` and
`data/si_test.extxyz`:

```bash
cd tutorial/1-Training-Si
python prepare_data.py
```

Offline synthetic fallback (no network required):

```bash
python prepare_data.py --synthetic
```

---

## 2. Training via CLI (TOML / YAML / JSON)

Run from `tutorial/1-Training-Si`:

| Potential | From Scratch | Fine-Tuning | Config Format |
| --- | --- | --- | --- |
| `lj` | `arrayff train configs/lj_scratch.toml` | `arrayff train configs/lj_finetune.toml` | TOML |
| `eam` | `arrayff train configs/eam_scratch.yaml` | `arrayff train configs/eam_finetune.yaml` | YAML |
| `uf2` | `arrayff train configs/uf2_scratch.json` | `--init-from runs/uf2_scratch/best.pt` | JSON |
| `uf3` | `arrayff train configs/uf3_scratch.yaml` | `arrayff train configs/uf3_finetune.yaml` | YAML |
| `uf3+qeq` | `arrayff train configs/uf3_qeq_scratch.yaml` | `--init-from runs/uf3_qeq_scratch/best.pt` | YAML |
| `uf3+qeq+lj` | `arrayff train configs/uf3_qeq_lj_scratch.yaml` | `--init-from runs/uf3_qeq_lj_scratch/best.pt` | YAML |
| `reaxff` | `arrayff train configs/reaxff_scratch.toml` | `arrayff train configs/reaxff_finetune.toml` | TOML |
| `nequip` | `arrayff train configs/nequip_scratch.yaml` | `arrayff train configs/nequip_finetune.yaml` | YAML |

You can override any option on the command line:

```bash
arrayff train configs/uf3_scratch.yaml --epochs 100 --lr 2e-3 --ema-decay 0.99
arrayff train configs/uf3_scratch.yaml --init-from runs/uf3_scratch/best.pt --lr 5e-4 --out runs/uf3_ft_ckpt
```

Evaluate a trained checkpoint on the held-out test set:

```bash
arrayff eval runs/uf3_scratch/best.pt --data data/si_test.extxyz
```

---

## 3. Benchmark Results on the Si Test Set

### 3.1 Accuracy (E MAE & F RMSE)

Results recorded by executing [`Training_Si.ipynb`](Training_Si.ipynb) on the
64-atom Silicon AIMD dataset (`sitraj.xyz`: 77 train / 16 valid / 17 test
frames, `data.energy_shift = "auto"`, CPU, short demo epochs):

| Experiment | Mode & Key Settings | Split | Epochs | Config | E MAE (eV/atom) | F RMSE (eV/Å) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| `lj_scratch` | From scratch (CPU, `energy_shift="auto"`) | 77/16/17 | 15 | TOML | 4.45356 | 0.46336 |
| `lj_finetune` | Fine-tune (`init_from`, CPU) | 77/16/17 | 10 | TOML | 3.93163 | 0.64000 |
| `eam_scratch` | From scratch (`nr=100, nrho=100`, CPU) | 77/16/17 | 10 | YAML | 0.08671 | 0.20165 |
| `eam_finetune` | Fine-tune (`Cu_zhou.eam.alloy`, CPU) | 77/16/17 | 10 | YAML | 2.53157 | 4.20457 |
| `uf2_scratch` | From scratch (`n_intervals=12`, CPU) | 77/16/17 | 15 | JSON | 0.01728 | 0.16518 |
| `uf3_scratch` | From scratch (`2B+3B`, CPU) | 77/16/17 | 10 | YAML | 0.00382 | 0.09857 |
| `uf3_finetune` | Fine-tune (`Nb.uf3`, CPU) | 77/16/17 | 10 | YAML | 0.02864 | 0.64052 |
| `uf3+qeq` | Composite (`uf3` + Gaussian Ewald `qeq`, CPU) | 77/16/17 | 10 | YAML | 0.00382 | 0.09857 |
| `uf3+qeq+lj` | Composite (`uf3` + Gaussian Ewald `qeq` + `lj`, CPU) | 77/16/17 | 10 | YAML | 0.00870 | 0.17528 |
| `reaxff_scratch` | From scratch (CPU) | 77/16/17 | 5 | TOML | 0.63424 | 0.72438 |
| `reaxff_finetune` | Fine-tune (`ffield.reax.cho`, CPU) | 77/16/17 | 5 | TOML | 0.28296 | 0.92012 |
| `nequip_scratch` | From scratch (`nequip==0.19.2`, `layers=2, feat=16, l_max=1`, `scale=1.0`, CPU) | 77/16/17 | 10 | YAML | 0.00163 | 0.10133 |
| `nequip_finetune` | Fine-tune (`init_from`, `layers=2, feat=16, l_max=1`, CPU) | 77/16/17 | 5 | YAML | 0.00167 | 0.10013 |
| `nequip official` | Reference ([`NequIP_Tutorial.ipynb`](https://github.com/mir-group/nequip-tutorial/blob/main/NequIP_Tutorial.ipynb), deeper network, force-RMS `per_type_energy_scales`, LR decay + early stop, GPU) | 88/11/11 | ≤1000 | YAML | 0.00110 | 0.04743 |

> **Why `nequip official` reaches lower error than the demo run above:**
> (1) **Convergence budget** — `nequip_scratch` was stopped after 10 CPU demo epochs while validation loss was still decreasing monotonically (before LR decay triggered), whereas the official GPU run trains up to 1000 epochs with `ReduceLROnPlateau` + early stopping;
> (2) **Model capacity** — the demo uses a compact `num_layers=2, num_features=16` network for fast CPU execution;
> (3) **Data split** — official uses 80/10/10 (88 training frames) vs. 70/15/15 (77 training frames);
> (4) **Scale initialisation** — official NequIP also auto-scales `per_type_energy_scales` from the training force RMS, whereas the demo auto-fits `energy_shift` only (`scale=1.0`).

### 3.2 Evaluation Speed on Si Supercells (`ms/step`, CPU)

Measured with [`benchmark_speed.py`](benchmark_speed.py) on rattled diamond-Si
supercells of 64 (`2×2×2`), 216 (`3×3×3`) and 512 (`4×4×4`) atoms (`torch`
backend via `model.to_potential()`, median after 1 warm-up step with `1e-3 Å`
atomic jitter).

#### Energy Evaluation Speed (`energy()`, ms/step)

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) |
| --- | ---: | ---: | ---: |
| `lj` | 1.23 | 2.92 | 4.95 |
| `eam` | 0.52 | 0.90 | 1.39 |
| `uf2` | 0.59 | 1.22 | 2.03 |
| `uf3` | 7.05 | 21.98 | 40.59 |
| `uf3+qeq` | 10.64 | 33.51 | 86.18 |
| `uf3+qeq+lj` | 16.32 | 52.67 | 201.79 |
| `reaxff` | 5.48 | 13.90 | 22.94 |
| `nequip` | 6.92 | 17.72 | 36.84 |

#### Force Evaluation Speed (`energy_and_forces()`, ms/step)

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) |
| --- | ---: | ---: | ---: |
| `lj` | 1.60 | 4.00 | 6.56 |
| `eam` | 0.62 | 1.24 | 1.98 |
| `uf2` | 0.70 | 1.62 | 2.53 |
| `uf3` | 10.36 | 30.84 | 58.11 |
| `uf3+qeq` | 14.57 | 45.54 | 117.09 |
| `uf3+qeq+lj` | 22.68 | 101.89 | 191.22 |
| `reaxff` | 8.39 | 16.60 | 25.76 |
| `nequip` | 6.91 | 17.59 | 36.97 |

> Note: `NequIPGNNModel` computes energy and forces together in one forward
> pass, so its `energy()` and `energy_and_forces()` timings are nearly
> identical.

---

## 4. Interactive Notebook

Open [`Training_Si.ipynb`](Training_Si.ipynb) to walk through dataset
inspection, training from scratch vs. fine-tuning for every potential family,
validation error comparison, and ASE `ArrayFFCalculator` inference.
