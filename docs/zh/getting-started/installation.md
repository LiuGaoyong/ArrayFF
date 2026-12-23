# 安装指南

ArrayFF 要求 **Python >= 3.12**，核心强制依赖极其精简，便于在个人电脑、CI 环境以及离线超算节点上快速部署。

## 核心安装（强制依赖）

强制依赖仅包含：`numpy`、`scipy>=1.6`、`ase>=3.23`、`joblib>=1.3` 与 `threadpoolctl>=3.2`。

=== "pip / uv"

    ```bash
    pip install arrayff
    # 或使用 uv
    uv add arrayff
    ```

=== "conda / pixi (conda-forge)"

    ```bash
    conda install -c conda-forge arrayff
    # 或使用 pixi
    pixi add arrayff
    ```

=== "源码开发模式安装"

    ```bash
    git clone https://github.com/LiuGaoyong/ArrayFF.git
    cd ArrayFF
    uv sync
    ```

## 可选功能扩展（Extras）

按需安装数组计算后端、高速近邻构建器、可微分训练组件或分布式并行后端：

| 扩展名 | 安装命令 | 用途说明 |
| --- | --- | --- |
| `autograd` | `pip install "arrayff[autograd]"` | NumPy 自动微分（`method="autodiff"`） |
| `autoray` | `pip install "arrayff[autoray]"` | 跨后端数组分发层（安装 `torch`/`jax` 时自动拉取） |
| `torch` | `pip install "arrayff[torch]"` | PyTorch 后端、GPU/MPS、`TorchModel` 与 `arrayff train` |
| `jax` | `pip install "arrayff[jax]"` | JAX + `jax.jit` 编译加速推理 |
| `sklearn` | `pip install "arrayff[sklearn]"` | `scikit-learn` `NearestNeighbors` 近邻表构建器 |
| `builders` | `pip install "arrayff[builders]"` | 高速近邻表构建器（`vesin`、`matscipy`、`pymatgen`、`scikit-learn`） |
| `uf3`、`reaxff` | `pip install "arrayff[uf3]"` | UF3 / ReaxFF 的可选 NumPy `method="autodiff"` 栈（解析力仅需核心依赖即可运行） |
| `yaml` | `pip install "arrayff[yaml]"` | `arrayff train` 的 YAML 配置文件支持 |
| `nequip` | `pip install "arrayff[nequip]"` | 外部编译版 `.nequip.pth` 与 `NequIPTorch` 适配层 |
| `parallel` | `pip install "arrayff[parallel]"` | 向后兼容别名（`joblib` 与 `threadpoolctl` 已升级为核心强制依赖） |
| `mpi` | `pip install "arrayff[mpi]"` | 基于 `mpi4py` 的原生 RDMA `MPIWorkerPool` 与 `MPISession` |
| `dask` | `pip install "arrayff[dask]"` | 分布式 `DaskExecutor` 与 `DaskWorkerPool` |
| `dask-mpi` | `pip install "arrayff[dask-mpi]"` | Slurm 超算多节点 `DaskMPISession`（`mpirun` / `srun` 直接启动） |
| `ray` | `pip install "arrayff[ray]"` | `RayExecutor` 与 `RayWorkerPool`（多节点 / 多 GPU Actor） |
| `docs` | `pip install "arrayff[docs]"` | 中英文双语 MkDocs Material 文档构建工具链 |

!!! note "缺失可选依赖的友好提示"
    导入 `arrayff` 或 `arrayff.parallel` 不会强制加载 `torch`、`jax`、`ray`、`dask` 或 `mpi4py`。当调用未安装的可选后端时，将抛出带完整安装命令提示的 `MissingBackendError`。

## 验证安装

```bash
python -c "import arrayff; print(arrayff.__version__)"
python -c "from arrayff import build_potential; from ase.build import bulk; print(build_potential('emt').energy(bulk('Cu', 'fcc', a=3.6)))"
```
