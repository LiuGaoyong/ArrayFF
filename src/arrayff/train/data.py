"""Dataset loading and splitting utilities for ArrayFF training."""

from __future__ import annotations

import pathlib
import random
from typing import Any

import numpy as np
from ase import Atoms

__all__ = [
    "Reference",
    "fit_energy_shifts",
    "load_structures",
    "normalize_energy_shift",
    "split_structures",
]


class Reference:
    """One structure with its (optional) reference properties."""

    def __init__(
        self,
        atoms: Atoms,
        energy: float | None,
        forces: np.ndarray | None,
        stress: np.ndarray | None,
        *,
        weight: float = 1.0,
    ) -> None:
        w = float(weight)
        if not np.isfinite(w) or w < 0.0:
            raise ValueError(
                f"Reference weight must be finite >= 0, got {weight}"
            )
        self.atoms = atoms
        self.energy = energy
        self.forces = forces
        self.stress = stress
        self.weight = w
        self._tensors: dict[tuple[str, str, str], Any] = {}

    def tensor(self, name: str, device: Any, dtype: Any = None) -> Any:
        """Reference ``forces``/``stress`` as a tensor of ``dtype``, cached."""
        import torch

        target_dtype = torch.float64 if dtype is None else dtype
        key = (name, str(device), str(target_dtype))
        value = self._tensors.get(key)
        if value is None:
            value = torch.as_tensor(
                getattr(self, name), dtype=target_dtype, device=device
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
    """Read all frames of ``path`` with the reference keys in ``data``."""
    from ase.io import read

    frames = read(str(path), index=":")
    if isinstance(frames, Atoms):
        frames = [frames]
    if not frames:
        raise ValueError(f"{path}: no structures")
    out: list[Reference] = []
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
        weight_key = data.get("weight_key", "weight")
        raw_weight = atoms.info.get(weight_key, 1.0)
        out.append(
            Reference(
                bare,
                None if energy is None else float(energy),
                None if forces is None else np.asarray(forces, dtype=float),
                None if stress is None else _stress_3x3(stress),
                weight=float(raw_weight),
            )
        )
    return out


def split_structures(
    structures: list[Reference], fraction: float, seed: int
) -> tuple[list[Reference], list[Reference]]:
    """Deterministically split ``structures`` into ``(train, valid)``."""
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


def normalize_energy_shift(
    shifts: dict[int | str, float] | None,
) -> dict[int, float]:
    """Convert ``{Z or symbol: eV/atom}`` into ``{int(Z): float}``."""
    if not shifts:
        return {}
    from ase.data import atomic_numbers

    out: dict[int, float] = {}
    for key, val in shifts.items():
        if isinstance(key, str) and not key.isdigit():
            if key not in atomic_numbers:
                raise ValueError(f"unknown element {key!r} in energy_shift")
            z = int(atomic_numbers[key])
        else:
            z = int(key)
        out[z] = float(val)
    return out


def fit_energy_shifts(structures: list[Reference]) -> dict[int, float]:
    """Least-squares per-species reference energies ``{Z: eV/atom}``.

    Mirrors NequIP's ``PerSpeciesScaleShift`` mean-energy initialisation:
    solves ``N_counts @ e0 ~= E_total`` over structures with reference
    energies so potentials fit relative/cohesive energies rather than large
    DFT pseudopotential offsets.
    """
    with_energy = [ref for ref in structures if ref.energy is not None]
    if not with_energy:
        return {}
    species = sorted({int(z) for ref in with_energy for z in ref.atoms.numbers})
    col = {z: idx for idx, z in enumerate(species)}
    design = np.zeros((len(with_energy), len(species)), dtype=float)
    targets = np.zeros(len(with_energy), dtype=float)
    for row, ref in enumerate(with_energy):
        assert ref.energy is not None
        targets[row] = float(ref.energy)
        for z in ref.atoms.numbers:
            design[row, col[int(z)]] += 1.0
    coeffs, *_ = np.linalg.lstsq(design, targets, rcond=None)
    return {z: float(coeffs[idx]) for idx, z in enumerate(species)}
