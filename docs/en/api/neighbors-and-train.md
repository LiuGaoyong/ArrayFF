# Neighbors, Training & CLI

## Mixed-PBC Neighbor Lists & MIC Geometry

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

## Differentiable Training (`TorchModel` & `arrayff.train`)

::: arrayff.interfaces.torch.TorchModel

::: arrayff.train
    options:
      members:
        - Trainer
        - train
        - evaluate_model
        - load_checkpoint
        - model_from_checkpoint

## Parameter Export

::: arrayff.io.export
    options:
      members:
        - export
        - export_targets

## Command-Line Entrypoint

::: arrayff.cli.main
