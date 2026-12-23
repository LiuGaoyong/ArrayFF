# ArrayFF Tutorials

This directory contains end-to-end scientific workflows demonstrating ArrayFF's
classical potentials, differentiable force-field training, and ASE-native Monte
Carlo sampling. Each tutorial includes runnable scripts, interactive Jupyter
notebooks, and precomputed summary results.

## Tutorial Index

| Tutorial | Topic | Potentials & Modules | Notebooks / Scripts |
| --- | --- | --- | --- |
| [`0-Diffusion-tfMC`](0-Diffusion-tfMC/) | Cu(001) adatom surface diffusion: time-stamped force-bias MC (tfMC) vs. molecular dynamics (MD) and transition-state theory (TST) | `EAM` (`Cu_mishin1.eam.alloy`, `Cu_zhou.eam.alloy`), `NVT`, `TimeStampedMove` | [`tfMC.ipynb`](0-Diffusion-tfMC/tfMC.ipynb), [`tfMC_zh.ipynb`](0-Diffusion-tfMC/tfMC_zh.ipynb), [`run_diffusion.py`](0-Diffusion-tfMC/run_diffusion.py), [`tfMC.md`](0-Diffusion-tfMC/tfMC.md) |
| [`1-Training-Si`](1-Training-Si/) | Training and fine-tuning classical, spline, composite, reactive, and equivariant GNN force fields on a 64-atom Silicon AIMD trajectory, plus 64–1,000 atom CPU inference benchmarks | `LJ`, `EAM`, `UF2`, `UF3`, `uf3+qeq`, `uf3+qeq+lj`, `ReaxFF`, `NequIP`, `arrayff train` / `eval` (TOML, YAML, JSON) | [`README.md`](1-Training-Si/README.md), [`Training_Si.ipynb`](1-Training-Si/Training_Si.ipynb), [`prepare_data.py`](1-Training-Si/prepare_data.py), [`benchmark_speed.py`](1-Training-Si/benchmark_speed.py) |
| [`2-Adsorption-GCMC-MD`](2-Adsorption-GCMC-MD/) | Hybrid Grand Canonical Monte Carlo + Molecular Dynamics (GCMC–MD) for hydrogen adsorption on Ni(111) (64–1,936 Ni atoms) and co-adsorption of C + H on Pd(111) | `EAM` (`NiAlH_jea.eam.alloy`), `NequIP` (`NequIP-OAM-S-0.1`), `GrandCanonical`, `InsertDeleteMove`, `FixAtoms` | [`GCMC_MD.ipynb`](2-Adsorption-GCMC-MD/GCMC_MD.ipynb), [`GCMC_MD_zh.ipynb`](2-Adsorption-GCMC-MD/GCMC_MD_zh.ipynb), [`run_gcmc_md.py`](2-Adsorption-GCMC-MD/run_gcmc_md.py) |

## Quick Run Guide

```bash
# 0. Cu(001) tfMC vs. MD diffusion benchmark (NumPy / JAX)
cd tutorial/0-Diffusion-tfMC
python run_diffusion.py

# 1. Silicon force-field training & CPU inference speed benchmark (requires arrayff[torch])
cd tutorial/1-Training-Si
python prepare_data.py
arrayff train configs/uf3_scratch.yaml
python benchmark_speed.py

# 2. Hybrid GCMC-MD surface adsorption (Ni+H with EAM; Pd+C+H requires arrayff[nequip])
cd tutorial/2-Adsorption-GCMC-MD
python run_gcmc_md.py
```

For full conceptual guides and API documentation, see the bilingual online
documentation at <https://liugaoyong.github.io/ArrayFF/>.
