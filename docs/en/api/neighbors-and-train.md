# Neighbors, Training & CLI

## Mixed-PBC Neighbor Lists, Verlet Cache & MIC Geometry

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
        - fit_energy_shifts

## Parameter Export & JSON Readers

::: arrayff.io.export
    options:
      members:
        - export
        - export_targets
        - read_emt_json
        - read_parameters_json

## Command-Line Entrypoint

::: arrayff.cli.main
