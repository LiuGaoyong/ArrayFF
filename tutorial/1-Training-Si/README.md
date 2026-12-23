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

Results recorded by executing [`Training_Si.ipynb`](Training_Si.ipynb) to
convergence on the 64-atom Silicon AIMD dataset (`sitraj.xyz`: 77 train / 16
valid / 17 test frames, `data.energy_shift = "auto"`, CPU) using the same
stopping criteria as `mir-group/nequip-tutorial` (`max_epochs=1000`,
`EarlyStopping(min_delta=1e-3, patience=20)`,
`ReduceLROnPlateau(factor=0.6, patience=5, min_lr=1e-6)`):

| Experiment | Mode & Key Settings | Split | Epochs | Config | E MAE (eV/atom) | F RMSE (eV/Å) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| `lj_scratch` | From scratch (CPU, `energy_shift="auto"`) | 77/16/17 | 261 | TOML | 0.06087 | 0.49654 |
| `lj_finetune` | Fine-tune (`init_from`, CPU) | 77/16/17 | 40 | TOML | 0.06038 | 0.49619 |
| `eam_scratch` | From scratch (`nr=100, nrho=100`, CPU) | 77/16/17 | 133 | YAML | 0.00305 | 0.52551 |
| `eam_finetune` | Fine-tune (`Cu_zhou.eam.alloy`, CPU) | 77/16/17 | 32 | YAML | 2.54058 | 6.02782 |
| `uf2_scratch` | From scratch (`n_intervals=12`, CPU) | 77/16/17 | 111 | JSON | 0.01216 | 0.12853 |
| `uf3_scratch` | From scratch (`2B+3B`, CPU) | 77/16/17 | 66 | YAML | 0.00103 | 0.06264 |
| `uf3_finetune` | Fine-tune (`Nb.uf3`, CPU) | 77/16/17 | 360 | YAML | 0.00109 | 0.06689 |
| `uf3+qeq` | Composite (`uf3` + Gaussian Ewald `qeq`, CPU) | 77/16/17 | 66 | YAML | 0.00103 | 0.06264 |
| `uf3+qeq+lj` | Composite (`uf3` + Gaussian Ewald `qeq` + `lj`, CPU) | 77/16/17 | 74 | YAML | 0.00142 | 0.06524 |
| `reaxff_scratch` | From scratch (CPU) | 77/16/17 | 484 | TOML | 0.00322 | 0.13976 |
| `reaxff_finetune` | Fine-tune (`ffield.reax.cho`, CPU) | 77/16/17 | 463 | TOML | 0.05525 | 0.46240 |
| `nequip_scratch` | From scratch (`nequip==0.19.2`, `layers=2, feat=16, l_max=1`, `scale=1.0`, CPU) | 77/16/17 | 142 | YAML | 0.00135 | 0.06623 |
| `nequip_finetune` | Fine-tune (`init_from`, `layers=2, feat=16, l_max=1`, CPU) | 77/16/17 | 21 | YAML | 0.00232 | 0.06616 |
| `nequip official` | Reference ([`NequIP_Tutorial.ipynb`](https://github.com/mir-group/nequip-tutorial/blob/main/NequIP_Tutorial.ipynb), deeper network, force-RMS `per_type_energy_scales`, GPU) | 88/11/11 | ≤1000 | YAML | 0.00110 | 0.04743 |

> **Why `nequip official` still has slightly lower force RMSE than `nequip_scratch`:**
> Both runs use the same stopping criteria (`min_delta=1e-3, patience=20, plateau factor=0.6`), while the remaining gap reflects:
> (1) **Model capacity** — `nequip_scratch` uses a compact `num_layers=2, num_features=16` network for CPU execution vs. a deeper/wider network on GPU;
> (2) **Data split** — official uses 80/10/10 (88 training frames) vs. 70/15/15 (77 training frames);
> (3) **Scale initialisation** — official NequIP also auto-scales `per_type_energy_scales` from the training force RMS, whereas the demo auto-fits `energy_shift` only (`scale=1.0`).

### 3.2 Evaluation Speed on Si Supercells (`ms/step`, CPU)

Measured on Apple M2 CPU (`float64`) on rattled diamond-Si supercells of 64
(`2×2×2`), 216 (`3×3×3`), 512 (`4×4×4`) and 1000 (`5×5×5`) atoms using
[`benchmark_speed.py`](benchmark_speed.py) (`backend="auto"` → JAX+JIT for
classical/composite potentials, `torch` for NequIP and compiled
`NequIP-OAM-*-0.1.nequip.pth` models, `builder="auto"` with `vesin`, median
after 1 warm-up step with `1e-3 Å` atomic jitter). In v0.4.0, `QEq` defaults
to `solver_method="auto"` (Smooth PME + projected MINRES for $N \ge 512$),
reducing 1,000-atom `uf3+qeq` wall times by ~3.6× compared with earlier dense
Ewald snapshots stored in `runs/speed_benchmark.json`.

#### Energy Evaluation Speed (`energy()`, ms/step)

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) | 1000 atoms (ms) |
| --- | ---: | ---: | ---: | ---: |
| `lj` | 0.49 | 1.03 | 2.06 | 3.61 |
| `eam` | 0.41 | 0.73 | 1.16 | 2.21 |
| `uf2` | 0.39 | 0.91 | 1.50 | 2.24 |
| `uf3` | 1.98 | 4.76 | 9.28 | 15.74 |
| `uf3+qeq` | 4.35 | 15.05 | 18.09 | 33.10 |
| `uf3+qeq+lj` | 4.94 | 16.20 | 20.45 | 36.81 |
| `reaxff` | 2.24 | 4.59 | 8.47 | 14.01 |
| `nequip` (`layers=2, feat=16`) | 5.41 | 12.57 | 25.63 | 48.41 |
| `NequIP-OAM-S-0.1` | 6.09 | 14.33 | 32.12 | 59.70 |
| `NequIP-OAM-M-0.1` | 174.90 | 461.82 | 1075.57 | 2026.88 |
| `NequIP-OAM-L-0.1` | 774.92 | 1969.52 | 5691.21 | 12597.62 |
| `NequIP-OAM-XL-0.1` | 2478.77 | 6630.59 | 30132.10 | 234948.86 |

#### Force Evaluation Speed (`energy_and_forces()`, ms/step)

| Model | 64 atoms (ms) | 216 atoms (ms) | 512 atoms (ms) | 1000 atoms (ms) |
| --- | ---: | ---: | ---: | ---: |
| `lj` | 0.62 | 1.25 | 2.54 | 4.46 |
| `eam` | 0.43 | 0.97 | 1.45 | 2.86 |
| `uf2` | 0.46 | 1.09 | 1.98 | 2.92 |
| `uf3` | 3.04 | 6.87 | 13.96 | 25.21 |
| `uf3+qeq` | 5.43 | 18.53 | 24.65 | 45.33 |
| `uf3+qeq+lj` | 6.01 | 19.76 | 27.66 | 49.60 |
| `reaxff` | 3.74 | 6.83 | 12.62 | 21.01 |
| `nequip` (`layers=2, feat=16`) | 5.22 | 12.53 | 25.71 | 48.29 |
| `NequIP-OAM-S-0.1` | 5.67 | 14.27 | 32.10 | 59.48 |
| `NequIP-OAM-M-0.1` | 131.31 | 441.11 | 1035.71 | 2041.77 |
| `NequIP-OAM-L-0.1` | 577.54 | 1970.54 | 5694.81 | 9545.54 |
| `NequIP-OAM-XL-0.1` | 1954.71 | 6567.62 | 28073.44 | 200116.05 |

> Note: `NequIPGNNModel` computes energy and forces together in one forward
> pass, so its `energy()` and `energy_and_forces()` timings are nearly
> identical.

---

## 4. Interactive Notebook

Open [`Training_Si.ipynb`](Training_Si.ipynb) to walk through dataset
inspection, training from scratch vs. fine-tuning for every potential family,
validation error comparison, and ASE `ArrayFFCalculator` inference.
