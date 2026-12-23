# Installation

ArrayFF requires **Python >= 3.12** and keeps its mandatory dependency
footprint intentionally small so it installs cleanly on laptops, CI runners,
and air-gapped HPC compute nodes.

## Core Installation (Hard Dependencies)

Hard dependencies: `numpy`, `scipy>=1.6`, `ase>=3.23`, `joblib>=1.3`, and
`threadpoolctl>=3.2`.

=== "pip / uv"

    ```bash
    pip install arrayff
    # or with uv
    uv add arrayff
    ```

=== "conda / pixi (conda-forge)"

    ```bash
    conda install -c conda-forge arrayff
    # or with pixi
    pixi add arrayff
    ```

=== "From source (editable)"

    ```bash
    git clone https://github.com/LiuGaoyong/ArrayFF.git
    cd ArrayFF
    uv sync
    ```

## Optional Extras

Install only the array backends, neighbor builders, training stack, or
distributed parallel backends you need:

| Extra | Install Command | Purpose |
| --- | --- | --- |
| `autograd` | `pip install "arrayff[autograd]"` | NumPy automatic differentiation (`method="autodiff"`) |
| `autoray` | `pip install "arrayff[autoray]"` | Array dispatch backend (installed automatically by `torch` and `jax`) |
| `torch` | `pip install "arrayff[torch]"` | PyTorch backend, GPU/MPS, `TorchModel` training & `arrayff train` |
| `jax` | `pip install "arrayff[jax]"` | JAX + `jax.jit` compiled high-throughput inference |
| `sklearn` | `pip install "arrayff[sklearn]"` | `scikit-learn` `NearestNeighbors` neighbor builder |
| `builders` | `pip install "arrayff[builders]"` | Fast neighbor list builders (`vesin`, `matscipy`, `pymatgen`, `scikit-learn`) |
| `uf3`, `reaxff` | `pip install "arrayff[uf3]"` | Optional NumPy `method="autodiff"` stack (`autograd`, `autoray`) for UF3 / ReaxFF (analytic forces work with hard dependencies alone) |
| `yaml` | `pip install "arrayff[yaml]"` | YAML configuration support for `arrayff train` |
| `nequip` | `pip install "arrayff[nequip]"` | External compiled `.nequip.pth` and `NequIPTorch` adapter |
| `parallel` | `pip install "arrayff[parallel]"` | Backward-compatible alias (`joblib` and `threadpoolctl` are now core dependencies) |
| `mpi` | `pip install "arrayff[mpi]"` | Native RDMA `MPIWorkerPool` and `MPISession` over `mpi4py` |
| `dask` | `pip install "arrayff[dask]"` | Distributed `DaskExecutor` and `DaskWorkerPool` |
| `dask-mpi` | `pip install "arrayff[dask-mpi]"` | Multi-node Slurm HPC `DaskMPISession` via `mpirun` / `srun` |
| `ray` | `pip install "arrayff[ray]"` | `RayExecutor` and `RayWorkerPool` (multi-node / multi-GPU actors) |
| `docs` | `pip install "arrayff[docs]"` | Bilingual MkDocs Material documentation toolchain |

!!! note "Missing optional backends"
    Importing `arrayff` or `arrayff.parallel` never requires `torch`, `jax`,
    `ray`, `dask`, or `mpi4py`. Requesting an uninstalled backend raises
    `MissingBackendError` with the exact install command.

## Verifying Your Installation

```bash
python -c "import arrayff; print(arrayff.__version__)"
python -c "from arrayff import build_potential; from ase.build import bulk; print(build_potential('emt').energy(bulk('Cu', 'fcc', a=3.6)))"
```
