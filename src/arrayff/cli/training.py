"""Training loop of ``arrayff train`` / ``arrayff eval``.

Structures are read with :func:`ase.io.read`; reference energies, forces
and stresses come from ``atoms.info`` / ``atoms.arrays`` under the
configured keys, or from an attached single-point calculator (extxyz
files written by ASE store them that way).

The loss of a batch is::

    w_E * mean_b ((E_b - E_b^ref) / N_b)^2
  + w_F * mean_atoms,xyz (F - F^ref)^2
  + w_S * mean_b,ij (sigma - sigma^ref)^2

Terms whose reference is missing for a structure are skipped for that
structure.  The metrics are the MAE and RMSE of the per-atom energy, the
force components and the stress components.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

__all__ = ["Reference", "evaluate_model", "load_structures", "train"]

#: Name of the checkpoint format (bumped when the layout changes).
CHECKPOINT_VERSION = 1


# -- data ----------------------------------------------------------------------
class Reference:
    """One structure with its (optional) reference properties."""

    def __init__(
        self,
        atoms: Atoms,
        energy: float | None,
        forces: np.ndarray | None,
        stress: np.ndarray | None,
    ) -> None:
        self.atoms = atoms
        self.energy = energy
        self.forces = forces
        self.stress = stress
        self._tensors: dict[tuple[str, str], Any] = {}

    def tensor(self, name: str, device: Any) -> Any:
        """Reference ``forces``/``stress`` as a float64 tensor, cached."""
        import torch

        key = (name, str(device))
        value = self._tensors.get(key)
        if value is None:
            value = torch.as_tensor(
                getattr(self, name), dtype=torch.float64, device=device
            ).reshape(-1)
            self._tensors[key] = value
        return value


def _calculator_value(atoms: Atoms, name: str) -> Any:
    calc = atoms.calc
    if calc is None:
        return None
    return getattr(calc, "results", {}).get(name)


def _stress_3x3(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 9:
        return array.reshape(3, 3)
    if array.size == 6:
        from ase.stress import voigt_6_to_full_3x3_stress

        return voigt_6_to_full_3x3_stress(array)
    raise ValueError(f"stress needs 6 or 9 components, got {array.size}")


def load_structures(
    path: str | pathlib.Path, data: dict[str, Any]
) -> list[Reference]:
    """All frames of ``path`` with the references named in ``data``."""
    from ase.io import read

    frames = read(str(path), index=":")
    if isinstance(frames, Atoms):
        frames = [frames]
    if not frames:
        raise ValueError(f"{path}: no structures")
    out = []
    for atoms in frames:
        energy = atoms.info.get(data["energy_key"])
        if energy is None:
            energy = _calculator_value(atoms, "energy")
        forces = atoms.arrays.get(data["forces_key"])
        if forces is None:
            forces = _calculator_value(atoms, "forces")
        stress = atoms.info.get(data["stress_key"])
        if stress is None:
            stress = _calculator_value(atoms, "stress")
        bare = atoms.copy()
        bare.calc = None
        out.append(
            Reference(
                bare,
                None if energy is None else float(energy),
                None if forces is None else np.asarray(forces, dtype=float),
                None if stress is None else _stress_3x3(stress),
            )
        )
    return out


def _split(
    structures: list[Reference], fraction: float, seed: int
) -> tuple[list[Reference], list[Reference]]:
    if fraction <= 0.0:
        return structures, []
    order = list(range(len(structures)))
    random.Random(seed).shuffle(order)
    count = max(1, round(fraction * len(order)))
    if count >= len(order):
        raise ValueError("valid_fraction leaves no training structures")
    valid = [structures[i] for i in sorted(order[:count])]
    train = [structures[i] for i in sorted(order[count:])]
    return train, valid


def _species(config: dict[str, Any], structures: list[Reference]) -> list[int]:
    species = config["model"].get("species")
    if species:
        return sorted(int(z) for z in species)
    numbers = {int(z) for ref in structures for z in ref.atoms.numbers}
    return sorted(numbers)


# -- model ---------------------------------------------------------------------
def _int_keys(value: Any) -> Any:
    """Turn digit keys into ints: TOML table keys are always strings.

    Per element options (``chi = {1 = 4.5, 8 = 8.5}``) are keyed by the
    atomic number, so ``"8"`` must become ``8``.
    """
    if isinstance(value, dict):
        return {
            (int(k) if isinstance(k, str) and k.isdigit() else k): _int_keys(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_int_keys(v) for v in value]
    return value


def _model_options(config: dict[str, Any]) -> dict[str, Any]:
    """Component options: every ``[model.<name>]`` table and extra keys."""
    reserved = {"spec", "species", "frozen"}
    return {
        k: _int_keys(v)
        for k, v in config["model"].items()
        if k not in reserved
    }


def build_model(config: dict[str, Any], species: list[int]) -> Any:
    import torch

    from arrayff.interfaces.torch import TorchModel

    model = TorchModel(
        config["model"]["spec"],
        species=species,
        frozen=tuple(config["model"].get("frozen") or ()),
        dtype=torch.float64,
        **_model_options(config),
    )
    return model.to(config["train"]["device"])


def _uses_pqeq(config: dict[str, Any]) -> bool:
    """A trainable PQEq component with ``implicit = false``."""
    from arrayff.models.registry import parse_spec

    names = parse_spec(config["model"]["spec"])
    frozen = set(config["model"].get("frozen") or ())
    if "pqeq" not in names or "pqeq" in frozen:
        return False
    options = config["model"].get("pqeq") or {}
    return not bool(options.get("implicit", True))


def _export_target(
    value: Any, output: pathlib.Path
) -> str | dict[str, pathlib.Path] | None:
    """``output.export`` resolved against the output directory.

    A string is a file or a directory (trailing ``/`` or no suffix); a
    table maps component names to files.  Relative paths are relative to
    ``output``.
    """

    def resolve(path: Any) -> pathlib.Path:
        path = pathlib.Path(str(path))
        return path if path.is_absolute() else output / path

    if not value:
        return None
    if isinstance(value, dict):
        return {str(name): resolve(path) for name, path in value.items()}
    text = str(value)
    resolved = str(resolve(text))
    # Keep a trailing separator: it marks a directory that does not exist.
    if text.endswith(("/", "\\")):
        resolved += "/"
    return resolved


# -- loss and metrics ---------------------------------------------------------
def _predict(model: Any, batch: Sequence[Reference], weights: dict) -> dict:
    stress = float(weights["stress"]) > 0.0 and all(
        ref.atoms.cell.rank == 3 for ref in batch
    )
    return model(
        [ref.atoms for ref in batch],
        forces=float(weights["forces"]) > 0.0,
        stress=stress,
    )


def _terms(out: dict, batch: Sequence[Reference], device: Any) -> dict:
    """Per-quantity residuals (torch) of ``batch``; empty when absent."""
    import torch

    residual: dict[str, list] = {"energy": [], "forces": [], "stress": []}
    start = 0
    for index, ref in enumerate(batch):
        count = len(ref.atoms)
        if ref.energy is not None:
            difference = out["energy"][index] - ref.energy
            residual["energy"].append((difference / count).reshape(1))
        if ref.forces is not None and "forces" in out:
            predicted = out["forces"][start : start + count].reshape(-1)
            residual["forces"].append(
                predicted - ref.tensor("forces", device)
            )
        if ref.stress is not None and "stress" in out:
            predicted = out["stress"][index].reshape(-1)
            residual["stress"].append(
                predicted - ref.tensor("stress", device)
            )
        start += count
    return {
        name: torch.cat(parts) for name, parts in residual.items() if parts
    }


def _loss(residuals: dict, weights: dict) -> Any:
    total = None
    for name, values in residuals.items():
        weight = float(weights[name])
        if weight <= 0.0:
            continue
        term = weight * (values**2).mean()
        total = term if total is None else total + term
    if total is None:
        raise ValueError(
            "no reference data matches a positive loss weight; check the "
            "data keys and [loss]"
        )
    return total


def _batches(
    structures: list[Reference], size: int, rng: random.Random | None
) -> list[list[Reference]]:
    order = list(range(len(structures)))
    if rng is not None:
        rng.shuffle(order)
    return [
        [structures[i] for i in order[start : start + size]]
        for start in range(0, len(order), size)
    ]


def evaluate_model(
    model: Any,
    structures: list[Reference],
    weights: dict[str, float],
    batch_size: int,
) -> dict[str, float]:
    """Loss and MAE/RMSE of every quantity with a reference."""
    import torch

    device = model._placement.device
    model.eval()
    collected: dict[str, list[np.ndarray]] = {}
    loss_total, count = 0.0, 0
    for batch in _batches(structures, batch_size, None):
        with torch.enable_grad():  # autodiff forces need a graph
            out = _predict(model, batch, weights)
        residuals = _terms(out, batch, device)
        try:
            loss = float(_loss(residuals, weights).detach())
        except ValueError:
            loss = math.nan
        loss_total += loss * len(batch)
        count += len(batch)
        for name, values in residuals.items():
            collected.setdefault(name, []).append(
                values.detach().cpu().numpy()
            )
    metrics: dict[str, float] = {"loss": loss_total / max(count, 1)}
    for name in ("energy", "forces", "stress"):
        if name not in collected:
            continue
        values = np.concatenate(collected[name])
        metrics[f"{name}_mae"] = float(np.mean(np.abs(values)))
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(values**2)))
    return metrics


# -- checkpoints --------------------------------------------------------------
def save_checkpoint(
    path: pathlib.Path,
    model: Any,
    optimizer: Any,
    config: dict[str, Any],
    species: list[int],
    epoch: int,
    best: float,
    stale: int,
    *,
    rng: random.Random | None = None,
) -> None:
    import torch

    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "config": config,
            "species": species,
            "model": model.state_dict(),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "epoch": epoch,
            "best": best,
            "stale": stale,
            # Shuffle state, so --resume continues the same batch order.
            "rng": None if rng is None else list(rng.getstate()),
        },
        path,
    )


def _rng_state(state: list) -> tuple:
    """``random.Random.setstate`` input from its stored list form."""
    version, internal, gauss = state
    return (int(version), tuple(int(x) for x in internal), gauss)


def load_checkpoint(path: str | pathlib.Path) -> dict[str, Any]:
    import torch

    # weights_only=False: the checkpoint holds the plain-dict config.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path}: not an arrayff checkpoint")
    return checkpoint


def model_from_checkpoint(path: str | pathlib.Path) -> tuple[Any, dict]:
    """The model stored in ``path`` and its checkpoint dictionary."""
    checkpoint = load_checkpoint(path)
    model = build_model(checkpoint["config"], checkpoint["species"])
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


# -- training -----------------------------------------------------------------
def _optimizer(model: Any, train: dict[str, Any]) -> Any:
    import torch

    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        names = list(getattr(model, "trainable", {}).keys())
        raise ValueError(
            "the model has no trainable parameters "
            f"(trainable components: {names or 'none'}); check model.spec "
            "and model.frozen"
        )
    if train["optimizer"] == "lbfgs":
        return torch.optim.LBFGS(
            parameters,
            lr=float(train["lr"]),
            max_iter=int(train["lbfgs_max_iter"]),
            line_search_fn="strong_wolfe",
        )
    return torch.optim.Adam(parameters, lr=float(train["lr"]))


def _step(model, optimizer, batch, weights, lbfgs: bool) -> float:
    device = model._placement.device

    def closure() -> Any:
        optimizer.zero_grad()
        out = _predict(model, batch, weights)
        loss = _loss(_terms(out, batch, device), weights)
        loss.backward()
        return loss

    model.train()
    if lbfgs:
        return float(optimizer.step(closure).detach())
    loss = closure()
    optimizer.step()
    return float(loss.detach())


def _log(message: str, stream: Any) -> None:
    print(message, file=stream, flush=True)


def train(
    config: dict[str, Any],
    *,
    resume: str | pathlib.Path | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Run the training described by ``config``; returns a summary."""
    import sys

    import torch

    stream = sys.stdout if stream is None else stream
    data, weights, options = config["data"], config["loss"], config["train"]
    seed = int(options["seed"])
    torch.manual_seed(seed)
    rng = random.Random(seed)

    structures = load_structures(data["train"], data)
    if data.get("valid"):
        train_set, valid_set = structures, load_structures(data["valid"], data)
    else:
        train_set, valid_set = _split(
            structures, float(data["valid_fraction"]), seed
        )
    species = _species(config, train_set + valid_set)
    model = build_model(config, species)
    output = pathlib.Path(config["output"]["dir"])
    target = _export_target(config["output"].get("export"), output)
    if target is not None:
        # Fail now rather than after the last epoch.
        from arrayff.io.export import export_targets

        export_targets(model, target)
    # Every epoch visits the same structures: build their tables once.
    model.cache_structures(len(train_set) + len(valid_set))
    optimizer = _optimizer(model, options)
    lbfgs = options["optimizer"] == "lbfgs"

    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=1))
    start, best, stale = 0, math.inf, 0
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        model.load_state_dict(checkpoint["model"])
        if checkpoint["optimizer"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start = int(checkpoint["epoch"])
        best = float(checkpoint["best"])
        stale = int(checkpoint["stale"])
        state = checkpoint.get("rng")
        if state is not None:
            rng.setstate(_rng_state(state))
        else:  # checkpoints written before the shuffle state was stored
            rng = random.Random(seed + start)
        _log(f"resumed from {resume} at epoch {start}", stream)

    if _uses_pqeq(config) and float(weights["forces"]) > 0.0:
        _log(
            "note: PQEq force gradients with respect to the parameters "
            "are zero with implicit = false (the forces depend on them "
            "only through the relaxed charges and shells)",
            stream,
        )
    _log(
        f"{len(train_set)} training, {len(valid_set)} validation structures; "
        f"species {species}",
        stream,
    )

    log_path = output / "log.csv"
    columns: list[str] | None = None
    if resume is not None and log_path.exists():
        with log_path.open() as handle:
            columns = next(csv.reader(handle), None)
    epochs = int(options["epochs"])
    patience = int(options["patience"])
    stopped = False
    epoch = start
    for epoch in range(start + 1, epochs + 1):
        losses = [
            _step(model, optimizer, batch, weights, lbfgs) * len(batch)
            for batch in _batches(train_set, int(options["batch_size"]), rng)
        ]
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": sum(losses) / len(train_set),
        }
        monitored = evaluate_model(
            model,
            valid_set or train_set,
            weights,
            int(options["batch_size"]),
        )
        prefix = "valid" if valid_set else "train_eval"
        row.update({f"{prefix}_{k}": v for k, v in monitored.items()})
        score = monitored["loss"]
        if score < best:
            best, stale = score, 0
            save_checkpoint(
                output / "best.pt",
                model,
                optimizer,
                config,
                species,
                epoch,
                best,
                stale,
                rng=rng,
            )
        else:
            stale += 1
        save_checkpoint(
            output / "last.pt",
            model,
            optimizer,
            config,
            species,
            epoch,
            best,
            stale,
            rng=rng,
        )
        if columns is None:
            columns = list(row)
            with log_path.open("w", newline="") as handle:
                csv.writer(handle).writerow(columns)
        with log_path.open("a", newline="") as handle:
            csv.writer(handle).writerow([row.get(c, "") for c in columns])
        _log(
            " ".join(
                f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in row.items()
            ),
            stream,
        )
        if stale >= patience:
            _log(f"early stop: no improvement for {patience} epochs", stream)
            stopped = True
            break

    summary: dict[str, Any] = {
        "epoch": epoch,
        "best": best,
        "stopped_early": stopped,
        "checkpoints": [str(output / "best.pt"), str(output / "last.pt")],
        "exported": [],
    }
    if target is not None and (output / "best.pt").exists():
        from arrayff.io.export import export

        best_model, _ = model_from_checkpoint(output / "best.pt")
        summary["exported"] = [str(p) for p in export(best_model, target)]
        _log(f"exported {', '.join(summary['exported'])}", stream)
    return summary
