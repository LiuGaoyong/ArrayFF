# Research Tutorials

The [`tutorial/`](https://github.com/LiuGaoyong/ArrayFF/tree/main/tutorial)
directory ships three end-to-end scientific workflows with runnable Python
scripts, bilingual Jupyter notebooks, and precomputed summary results.

## 1. Cu(001) Surface Diffusion: tfMC vs. MD & TST (`tutorial/0-Diffusion-tfMC`)

- **Physics**: Single Cu adatom hopping and exchange diffusion on Cu(001) using
  two bundled EAM potentials (`Cu_mishin1.eam.alloy` and `Cu_zhou.eam.alloy`),
  comparing time-stamped force-bias Monte Carlo (`TimeStampedMove`, Mees *et
  al.* 2012) against classical Langevin MD and 1D transition-state theory.
- **Files**:
  - Notebooks: [`tfMC.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/tfMC.ipynb) (EN) · [`tfMC_zh.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/tfMC_zh.ipynb) (中文)
  - Mathematical background: [`tfMC.md`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/tfMC.md)
  - Batch runner: [`run_diffusion.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/0-Diffusion-tfMC/run_diffusion.py)

```bash
cd tutorial/0-Diffusion-tfMC
python run_diffusion.py
```

## 2. Multi-Model Force-Field Training on Silicon (`tutorial/1-Training-Si`)

- **Physics & ML**: Trains and fine-tunes `lj`, `eam`, `uf2`, `uf3`, `uf3+qeq`,
  `uf3+qeq+lj`, `reaxff`, and `nequip` on a 64-atom Silicon AIMD trajectory
  (`sitraj.xyz`) using `arrayff train` with TOML, YAML, and JSON configs, and
  benchmarks CPU inference speed across 64–1,000 atom supercells against
  compiled `NequIP-OAM-S/M/L/XL-0.1` models.
- **Files**:
  - Guide & notebook: [`README.md`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/README.md) · [`Training_Si.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/Training_Si.ipynb)
  - Data & speed scripts: [`prepare_data.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/prepare_data.py) · [`benchmark_speed.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/1-Training-Si/benchmark_speed.py)

```bash
cd tutorial/1-Training-Si
python prepare_data.py                 # or: python prepare_data.py --synthetic
arrayff train configs/uf3_scratch.yaml
arrayff eval runs/uf3_scratch/best.pt --data data/si_test.extxyz
python benchmark_speed.py
```

## 3. Hybrid GCMC–MD Surface Adsorption (`tutorial/2-Adsorption-GCMC-MD`)

- **Physics**: Alternating `GrandCanonical` insertion/deletion trials with MD
  relaxation for (a) hydrogen surface/subsurface adsorption isotherms and
  coverage evolution on Ni(111) across 64-, 400-, and 1,936-atom slabs with
  bundled `NiAlH_jea.eam.alloy`, and (b) multi-species C + H co-adsorption and
  surface reconstruction on Pd(111) (36 and 400 Pd atoms) with
  `NequIP-OAM-S-0.1`.
- **Files**:
  - Notebooks: [`GCMC_MD.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/2-Adsorption-GCMC-MD/GCMC_MD.ipynb) (EN) · [`GCMC_MD_zh.ipynb`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/2-Adsorption-GCMC-MD/GCMC_MD_zh.ipynb) (中文)
  - Batch runner: [`run_gcmc_md.py`](https://github.com/LiuGaoyong/ArrayFF/blob/main/tutorial/2-Adsorption-GCMC-MD/run_gcmc_md.py)

```bash
cd tutorial/2-Adsorption-GCMC-MD
python run_gcmc_md.py
```
