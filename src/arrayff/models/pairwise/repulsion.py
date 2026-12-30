"""Pure repulsive inverse-power pair potential and adsorbate strain helper."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from arrayff.models.base import PotentialBase
from arrayff.models.pairwise.base import PairwisePotential
from arrayff.models.pairwise.forms import PowerRepulsionForm
from arrayff.models.pairwise.params import PairParameters

__all__ = ["PowerRepulsion", "adsorbate_strain_energy"]


def _per_element(
    value: float | Mapping[int, float] | None,
    elements: np.ndarray,
    *,
    default_fn: Any,
    label: str,
) -> np.ndarray:
    if value is None:
        return np.array([float(default_fn(int(z))) for z in elements])
    if isinstance(value, Mapping):
        missing = [int(z) for z in elements if int(z) not in value]
        if missing:
            raise KeyError(
                f"Missing PowerRepulsion {label} parameters for Z={missing}"
            )
        return np.array([float(value[int(z)]) for z in elements], dtype=float)
    return np.full(len(elements), float(value), dtype=float)


class PowerRepulsion(PairwisePotential):
    r"""Pure repulsive inverse-power pair potential ``strength * (r0 / r)^n``.

    When ``r0`` is omitted, per-element lengths default to
    ``2 * covalent_radii[Z]`` (so arithmetic mixing gives the covalent-radius
    sum ``r_cov(i) + r_cov(j)``).
    """

    name = "power_repulsion"

    def __init__(
        self,
        r0: float | Mapping[int, float] | None = None,
        strength: float | Mapping[int, float] = 0.1,
        cutoff: float = 6.0,
        *,
        n: float = 3.0,
        shift: bool = True,
        smooth: bool = False,
        layout: str = "edges",
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        max_neighbors: int | None = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        self.form = PowerRepulsionForm(n=n)
        self.n = self.form.n
        super().__init__(
            float(cutoff),
            shift=shift,
            smooth=smooth,
            layout=layout,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=max_neighbors,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            element_map=element_map,
        )
        self.r0 = r0
        self.strength = strength
        self.mixing = {"r0": "arithmetic", "strength": "geometric"}

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        r0_arr = _per_element(
            self.r0,
            mapped,
            default_fn=lambda z: max(0.5, 2.0 * float(covalent_radii[z])),
            label="r0",
        )
        str_arr = _per_element(
            self.strength,
            mapped,
            default_fn=lambda _z: 0.1,
            label="strength",
        )
        if np.any(r0_arr <= 0.0):
            raise ValueError("r0 must be positive")
        if np.any(str_arr < 0.0):
            raise ValueError("strength must be non-negative")
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                "r0": self._to_backend(r0_arr),
                "strength": self._to_backend(str_arr),
            },
            mixing=self.mixing,
            cutoff=None,
        )
        self._param_cache[key] = params
        return params


def adsorbate_strain_energy(
    atoms: Atoms,
    is_adsorbate: Sequence[bool] | np.ndarray,
    potential: PotentialBase | str | None = None,
    *,
    adsorbate_groups: Sequence[Sequence[int]] | None = None,
) -> float:
    """Compute gas-phase lateral strain energy among adsorbed atoms.

    Evaluates ``potential`` on the adsorbate-only sub-structure (keeping the
    periodic cell and ``pbc`` of ``atoms`` so periodic adsorbate images are
    included). When ``adsorbate_groups`` is provided, subtracts the sum of
    isolated single-molecule energies (evaluated with ``pbc=False``) so the
    returned value is purely the intermolecular lateral strain energy.

    Args:
        atoms: Combined substrate + adsorbate structure.
        is_adsorbate: Boolean mask of length ``len(atoms)`` selecting
            adsorbate atoms.
        potential: Potential instance or registry spec string (defaults to
            ``PowerRepulsion(n=3.0)``).
        adsorbate_groups: Optional sequence of global atom-index groups, one
            per adsorbate molecule, whose intramolecular self-energies are
            subtracted.

    Returns:
        float: Lateral strain energy in eV.
    """
    mask = np.asarray(is_adsorbate, dtype=bool).reshape(-1)
    if len(mask) != len(atoms):
        raise ValueError(
            f"is_adsorbate length {len(mask)} does not match "
            f"len(atoms)={len(atoms)}."
        )
    ads_idx = np.flatnonzero(mask)
    if ads_idx.size == 0:
        return 0.0

    if potential is None:
        pot: PotentialBase = PowerRepulsion(n=3.0, backend="numpy")
    elif isinstance(potential, str):
        from arrayff.models.registry import build_potential

        pot = build_potential(potential)
    else:
        pot = potential

    ads_sub = atoms[ads_idx]
    ads_sub.calc = None
    total_e = float(pot.energy(ads_sub))
    if adsorbate_groups is None:
        return total_e

    self_e = 0.0
    pbc_mask = np.asarray(atoms.pbc, dtype=bool).reshape(3)
    has_pbc = bool(np.any(pbc_mask))
    cell_arr = np.asarray(atoms.cell.array, dtype=float)
    for grp in adsorbate_groups:
        idx = np.asarray(grp, dtype=int).reshape(-1)
        if idx.size == 0:
            continue
        mol = atoms[idx]
        mol.calc = None
        if has_pbc and len(mol) > 1:
            from arrayff.neighbors._mic import displacements_mic

            raw_pos = np.asarray(mol.positions, dtype=float)
            n_m = len(raw_pos)
            # Prim MST unwrap so both compact molecules and extended chains
            # straddling periodic boundaries keep exact intramolecular bonds.
            unwrapped = raw_pos.copy()
            visited = np.zeros(n_m, dtype=bool)
            visited[0] = True
            for _ in range(n_m - 1):
                vis_idx = np.flatnonzero(visited)
                rem_idx = np.flatnonzero(~visited)
                diffs = raw_pos[rem_idx, None, :] - raw_pos[None, vis_idx, :]
                mic_d = displacements_mic(
                    diffs.reshape(-1, 3), cell_arr, pbc_mask
                ).reshape(len(rem_idx), len(vis_idx), 3)
                d2 = np.sum(mic_d * mic_d, axis=2)
                flat_min = int(np.argmin(d2))
                r_i, v_i = divmod(flat_min, len(vis_idx))
                child = int(rem_idx[r_i])
                parent = int(vis_idx[v_i])
                unwrapped[child] = unwrapped[parent] + mic_d[r_i, v_i]
                visited[child] = True
            mol.set_positions(unwrapped)
        mol.set_pbc(False)
        self_e += float(pot.energy(mol))
    return total_e - self_e
