# 近邻、训练与命令行

## 混合周期边界近邻表与 MIC 几何

::: arrayff.neighbors
    options:
      members:
        - neighbor_list
        - distance_pairs
        - MICKDTree
        - displacements_mic
        - mic_pairs_within
        - mic_self_pairs_within
        - complete_cell
        - lattice_shifts
        - wrap_positions_periodic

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

## 参数导出

::: arrayff.io.export
    options:
      members:
        - export
        - export_targets

## 命令行入口

::: arrayff.cli.main
