# 近邻、训练与命令行

## 混合周期边界近邻表、Verlet 缓存与 MIC 几何

::: arrayff.neighbors
    options:
      members:
        - neighbor_list
        - distance_pairs
        - MICKDTree
        - displacements_mic
        - mic_pairs_within
        - mic_self_pairs_within
        - aabb_mic_candidates
        - complete_cell
        - lattice_shifts
        - cartesian_lattice_shifts
        - is_periodic
        - wrap_positions_periodic
        - NeighborEdgeList
        - NeighborPaddedTable

::: arrayff.neighbors.cache.NeighborCache

## 可微分训练（`TorchModel` 与 `arrayff.train`）

::: arrayff.interfaces.torch.TorchModel

::: arrayff.train
    options:
      members:
        - Trainer
        - train
        - evaluate_model
        - load_checkpoint
        - model_from_checkpoint
        - fit_energy_shifts

## 参数导出与 JSON 读取

::: arrayff.io.export
    options:
      members:
        - export
        - export_targets
        - read_emt_json
        - read_parameters_json

## 命令行入口

::: arrayff.cli.main
