"""ZBL (Ziegler-Biersack-Littmark) screened nuclear repulsion potential."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase.data import atomic_numbers

from arrayff.models.pairwise.base import PairwisePotential
from arrayff.models.pairwise.forms import (
    ZBL as ZBLForm,
    ZBL_A0,
    ZBL_EXP,
    ZBL_KE,
)
from arrayff.models.pairwise.params import PairParameters

__all__ = ["ZBL"]


class ZBL(PairwisePotential):
    r"""ZBL universal screened nuclear repulsion matching LAMMPS
    ``pair_style zbl inner outer``.

    Parameters
    ----------
    inner:
        Inner switching radius (Angstrom).
    cutoff:
        Outer cutoff radius (Angstrom, LAMMPS ``outer``).
    z:
        Optional per-species effective nuclear charge mapping ``{Z: z_eff}``.
        Defaults to the atomic numbers of the structure.
    ke:
        Coulomb constant in eV * Angstrom / e^2 (defaults to LAMMPS ``metal``
        value ``14.399645``).
    pairs:
        Optional collection of unordered element pairs ``(el_i, el_j)`` (atomic
        numbers or chemical symbols) on which ZBL is active.  When omitted,
        all species pairs interact via ZBL.
    """

    name = "zbl"

    def __init__(
        self,
        inner: float = 1.0,
        cutoff: float = 2.0,
        *,
        z: Mapping[int, float] | None = None,
        ke: float = ZBL_KE,
        pairs: Sequence[tuple[int | str, int | str]] | None = None,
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
        self.form = ZBLForm(inner=inner, outer=cutoff)
        self.inner = float(inner)
        self.ke = float(ke)
        self.z = (
            {int(k): float(v) for k, v in z.items()} if z is not None else None
        )
        if pairs is None:
            self.pairs: frozenset[tuple[int, int]] | None = None
        else:
            norm_pairs: set[tuple[int, int]] = set()
            for a, b in pairs:
                za = (
                    int(atomic_numbers[a])
                    if isinstance(a, str) and not a.isdigit()
                    else int(a)
                )
                zb = (
                    int(atomic_numbers[b])
                    if isinstance(b, str) and not b.isdigit()
                    else int(b)
                )
                norm_pairs.add((min(za, zb), max(za, zb)))
            self.pairs = frozenset(norm_pairs)
        super().__init__(
            cutoff,
            shift=False,
            smooth=False,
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

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        key = tuple(int(el) for el in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        if self.z is None:
            charges = np.asarray(mapped, dtype=float)
        else:
            charges = np.array(
                [self.z.get(int(el), float(el)) for el in mapped],
                dtype=float,
            )
        if np.any(charges <= 0.0):
            raise ValueError("ZBL nuclear charges must be positive")
        pref = self.ke * charges[:, None] * charges[None, :]
        if self.pairs is not None:
            n_el = len(mapped)
            active = np.zeros((n_el, n_el), dtype=bool)
            for i in range(n_el):
                zi = int(mapped[i])
                for j in range(n_el):
                    zj = int(mapped[j])
                    if (min(zi, zj), max(zi, zj)) in self.pairs:
                        active[i, j] = True
            pref = np.where(active, pref, 0.0)
        z_pow = charges**ZBL_EXP
        inv_a = (z_pow[:, None] + z_pow[None, :]) / ZBL_A0
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                "pref": self._to_backend(pref),
                "inv_a": self._to_backend(inv_a),
            },
            mixing={},
            cutoff=None,
        )
        self._param_cache[key] = params
        return params
