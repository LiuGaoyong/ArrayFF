# Tutorial 1: Training Potentials on Silicon (Si)

Inspired by [`mir-group/nequip-tutorial`](https://github.com/mir-group/nequip-tutorial),
this tutorial demonstrates how to train and fine-tune multiple force fields in
**ArrayFF** on the 64-atom Silicon AIMD trajectory (`sitraj.xyz`):

- **Pairwise**: `lj` (Lennard-Jones)
- **Many-body tabulated**: `eam` (EAM `setfl`, trainable splines)
- **Spline MLIP**: `uf2`, `uf3` (2-body & 3-body cubic B-splines)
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

## 3. Interactive Notebook

Open [`Training_Si.ipynb`](Training_Si.ipynb) to walk through dataset
inspection, training from scratch vs. fine-tuning for every potential family,
validation error comparison, and ASE `ArrayFFCalculator` inference.
