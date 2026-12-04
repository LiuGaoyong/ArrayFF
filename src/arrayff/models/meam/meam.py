"""MEAM with reference-structure pair potentials and elliptical screening.

Forces are the automatic derivative of the total energy.  Per-atom energies
are the embedding energy plus half of every screened pair.  ``ibar`` and
``augt1`` follow LAMMPS ``pair_style meam``.  Reference shells are fcc and bcc.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.exceptions import ScopeError
from arrayff.io.meam_library import (
    MEAMElement,
    MEAMFile,
    read_library,
    read_meam_file,
)
from arrayff.models.base import Capabilities, Potential

__all__ = ["MEAM"]

try:
    import autograd.numpy as anp
    from autograd import grad as _grad
except ImportError:  # pragma: no cover
    anp = np
    _grad = None


def _units(lattice: str) -> np.ndarray:
    if lattice == "fcc":
        vectors = []
        for axis in range(3):
            for left in (-1.0, 1.0):
                for right in (-1.0, 1.0):
                    vector = np.zeros(3)
                    vector[(axis + 1) % 3] = left
                    vector[(axis + 2) % 3] = right
                    vectors.append(vector / math.sqrt(2.0))
        return np.asarray(vectors)
    if lattice == "bcc":
        return np.array(
            [
                [sx, sy, sz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        ) / math.sqrt(3.0)
    raise NotImplementedError(f"MEAM lattice {lattice!r} is not implemented")


def _nearest(element: MEAMElement) -> float:
    if element.lattice == "fcc":
        return element.alat / math.sqrt(2.0)
    if element.lattice == "bcc":
        return element.alat * math.sqrt(3.0) / 2.0
    raise NotImplementedError(element.lattice)


def _cutoff(distance, rc: float, delr: float):
    if delr <= 0.0:
        return anp.where(distance < rc, 1.0, 0.0)
    xi = (distance - (rc - delr)) / delr
    inner = anp.clip(1.0 - xi, 0.0, 1.0)
    smooth = (1.0 - inner**4) ** 2
    return anp.where(
        distance <= rc - delr, 1.0, anp.where(distance >= rc, 0.0, smooth)
    )


def _rose(distance, re: float, alpha: float, ec: float):
    astar = alpha * (distance / re - 1.0)
    return -ec * (1.0 + astar) * anp.exp(-astar)


def _concrete(value) -> float:
    """Python float of a numpy value or an autograd box."""
    value = getattr(value, "_value", value)
    return float(np.asarray(value))


def _mic(delta, cell, periodic):
    if cell is None:
        return delta
    fractional = anp.dot(delta, anp.linalg.inv(cell))
    wrapped = fractional - anp.round(fractional) * periodic
    return anp.dot(wrapped, cell)


def _g(gamma, ibar: int):
    if ibar in (0, 4):
        return anp.sqrt(anp.maximum(1.0 + gamma, 1e-12))
    if ibar == 1:
        return anp.exp(0.5 * gamma)
    if ibar == 3:
        return 2.0 / (1.0 + anp.exp(-gamma))
    if ibar == -5:
        sign = anp.where(1.0 + gamma >= 0.0, 1.0, -1.0)
        return sign * anp.sqrt(anp.abs(1.0 + gamma))
    raise NotImplementedError(f"ibar={ibar}")


def _partials(directions, radial0, radial1, radial2, radial3):
    """Return ``rho0`` and the three squared angular densities."""
    rho0 = anp.sum(radial0)
    mom1 = anp.sum(radial1[:, None] * directions, axis=0)
    rho1 = anp.sum(mom1**2)
    outer = directions[:, :, None] * directions[:, None, :]
    mom2 = anp.sum(radial2[:, None, None] * outer, axis=0)
    rho2 = anp.sum(mom2**2) - anp.sum(radial2) ** 2 / 3.0
    cubic = anp.zeros((3, 3, 3))
    linear = anp.zeros(3)
    for vector, weight in zip(directions, radial3):
        linear = linear + weight * vector
        term = vector[:, None, None] * vector[None, :, None]
        cubic = cubic + weight * term * vector[None, None, :]
    rho3 = anp.sum(cubic**2) - 0.6 * anp.sum(linear**2)
    return rho0, rho1, rho2, rho3


class MEAM(Potential):
    """MEAM from a LAMMPS library and an optional parameter file."""

    name = "meam"
    capabilities = Capabilities(
        analytic_forces=False,
        analytic_stress=False,
        per_atom_energy=True,
        batched=False,
    )

    def __init__(
        self,
        library: str,
        meam: str | None = None,
        elements: tuple[str, ...] | list[str] = ("Cu",),
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        jit: bool = False,
        method: str = "auto",
    ) -> None:
        self.library = read_library(library)
        self.file = read_meam_file(meam)
        self.element_names = tuple(elements)
        unknown = [
            name for name in self.element_names if name not in self.library
        ]
        if unknown:
            raise KeyError(f"MEAM library has no {unknown}")
        self._index = {
            self.library[name].atomic_number: slot
            for slot, name in enumerate(self.element_names)
        }
        super().__init__(
            self.file.rc,
            backend=backend,
            dtype=dtype,
            device=device,
            skin=0.0,
            jit=jit,
            method=method,
        )

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        return {}

    def per_atom_energy(self, system, nbrs, params):
        raise ScopeError(
            "MEAM per-atom energies are returned by evaluate"
        )

    def _element(self, slot: int) -> MEAMElement:
        return self.library[self.element_names[slot]]

    def _ts(self, element: MEAMElement) -> np.ndarray:
        values = np.array(element.t, dtype=float)
        if int(self.file.augt1):
            values = values.copy()
            values[1] = values[1] + 0.6 * values[3]
        return values

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        positions = anp.array(np.asarray(atoms.positions, dtype=float))
        species = np.array([self._index[int(z)] for z in atoms.numbers])
        cell = anp.array(np.asarray(atoms.cell.array, dtype=float))
        periodic = anp.array(np.asarray(atoms.pbc, dtype=float))
        if not np.any(atoms.pbc):
            cell = None
            periodic = None
        atomic = _per_atom(self, positions, species, cell, periodic)
        out: dict[str, Any] = {"energy": float(anp.sum(atomic))}
        if "energies" in properties:
            out["energies"] = np.asarray(atomic, dtype=float)
        if "forces" in properties:
            out["forces"] = np.asarray(
                _forces(self, positions, species, cell, periodic), dtype=float
            )
        if "stress" in properties and cell is not None:
            out["stress"] = _stress(self, atoms, species)
        return out

    def energies(
        self, atoms: Atoms, *, method: str | None = None
    ) -> np.ndarray:
        return self.evaluate(atoms, properties=("energies",))["energies"]


def _background(model: MEAM, element: MEAMElement, rho0, rho1, rho2, rho3):
    t = model._ts(element)
    safe = anp.maximum(rho0, 1e-30)
    gamma = (t[1] * rho1 + t[2] * rho2 + t[3] * rho3) / safe**2
    return anp.where(rho0 > 0.0, rho0 * _g(gamma, element.ibar), 0.0)


def _shell_background(model: MEAM, element: MEAMElement, distance):
    directions = anp.array(_units(element.lattice))
    re = _nearest(element)
    beta = element.beta
    count = directions.shape[0]
    radial = []
    for order in range(4):
        decay = anp.exp(-beta[order] * (distance / re - 1.0))
        scale = element.rozero * decay * _cutoff(
            distance, model.file.rc, model.file.delr
        )
        radial.append(scale * anp.ones(count))
    rho0, rho1, rho2, rho3 = _partials(directions, *radial)
    return _background(model, element, rho0, rho1, rho2, rho3)


def _phi(model: MEAM, element: MEAMElement, distance):
    re = _nearest(element)
    rho = _shell_background(model, element, distance)
    rho_eq = _shell_background(model, element, re)
    ratio = rho / rho_eq
    embedding = element.asub * element.esub * ratio * anp.log(ratio)
    rose = _rose(distance, re, element.alpha, element.esub)
    return 2.0 / element.z * (rose - embedding)


def _c_limits(meam: MEAMFile, si: int, sj: int, sk: int) -> tuple[float, float]:
    lo, hi = (si, sj) if si <= sj else (sj, si)
    return (
        float(meam.cmin.get((lo, hi, sk), 2.0)),
        float(meam.cmax.get((lo, hi, sk), 2.8)),
    )


def _shifts(cell, rc: float) -> list[np.ndarray]:
    """Lattice translations that can fall inside a sphere of radius ``rc``."""
    if cell is None:
        return [np.zeros(3)]
    lengths = np.linalg.norm(np.asarray(cell), axis=1)
    span = int(math.ceil(rc / float(lengths.min()))) + 1
    shifts = []
    matrix = np.asarray(cell)
    for ix in range(-span, span + 1):
        for iy in range(-span, span + 1):
            for iz in range(-span, span + 1):
                shifts.append(ix * matrix[0] + iy * matrix[1] + iz * matrix[2])
    return shifts


def _screen_one(
    positions, i, j, origin, rij, species, rc, meam: MEAMFile, shifts
):
    """Screen the bond from atom ``i`` to ``positions[i] + origin``."""
    factor = 1.0
    n = positions.shape[0]
    bond = origin
    start = positions[i]
    end = positions[i] + bond
    for other in range(n):
        for shift in shifts:
            if other == i and float(np.linalg.norm(shift)) < 1e-12:
                continue
            point = positions[other] + shift
            # Skip the bond's own endpoint.
            gap = _concrete(anp.sqrt(anp.sum((point - end) ** 2)))
            if other == i and gap < 1e-8:
                continue
            v_ik = point - start
            v_jk = point - end
            rik = anp.sqrt(anp.sum(v_ik**2))
            rjk = anp.sqrt(anp.sum(v_jk**2))
            concrete_ik = _concrete(rik)
            concrete_jk = _concrete(rjk)
            if concrete_ik >= rc or concrete_jk >= rc or concrete_ik < 1e-8:
                continue
            xik = (rik / rij) ** 2
            xjk = (rjk / rij) ** 2
            denom = 1.0 - (xik - xjk) ** 2
            denom_value = _concrete(denom)
            # A non-positive denominator means the third atom is outside the
            # ellipse and does not screen the bond (LAMMPS calc_C).
            if denom_value <= 1e-8:
                continue
            cvalue = (2.0 * (xik + xjk) - (xik - xjk) ** 2 - 1.0) / denom
            cmin, cmax = _c_limits(
                meam, int(species[i]), int(species[j]), int(species[other])
            )
            number = _concrete(cvalue)
            if number <= cmin:
                return 0.0
            if number >= cmax:
                continue
            x = (number - cmin) / (cmax - cmin)
            factor *= (1.0 - (1.0 - x) ** 4) ** 2
    return factor


def _per_atom(model: MEAM, positions, species, cell, periodic):
    n = positions.shape[0]
    rc = model.file.rc
    shifts = _shifts(None if cell is None else np.asarray(cell), rc)
    bags: list[list[tuple]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for shift in shifts:
                if i == j and float(np.linalg.norm(shift)) < 1e-12:
                    continue
                delta = positions[j] + shift - positions[i]
                distance = anp.sqrt(anp.sum(delta**2))
                concrete = _concrete(distance)
                if concrete >= rc or concrete < 1e-8:
                    continue
                screen = _screen_one(
                    positions,
                    i,
                    j,
                    delta,
                    distance,
                    species,
                    rc,
                    model.file,
                    shifts,
                )
                bags[i].append((j, distance, delta / distance, screen))
    atomic = anp.zeros(n)
    for i in range(n):
        element = model._element(int(species[i]))
        if not bags[i]:
            continue
        directions = anp.stack([item[2] for item in bags[i]])
        radials = []
        for order in range(4):
            # Density of the neighbour species.
            pieces = []
            for slot, (j, distance, _direction, screen) in enumerate(bags[i]):
                neighbour = model._element(int(species[j]))
                re = _nearest(neighbour)
                decay = anp.exp(
                    -neighbour.beta[order] * (distance / re - 1.0)
                )
                pieces.append(
                    neighbour.rozero
                    * decay
                    * _cutoff(distance, rc, model.file.delr)
                    * screen
                )
            radials.append(anp.stack(pieces))
        rho0, rho1, rho2, rho3 = _partials(directions, *radials)
        background = _background(model, element, rho0, rho1, rho2, rho3)
        reference = _shell_background(model, element, _nearest(element))
        ratio = background / reference
        embedding = element.asub * element.esub * ratio * anp.log(
            anp.maximum(ratio, 1e-30)
        )
        half = 0.0
        for j, distance, _direction, screen in bags[i]:
            half = half + 0.5 * _phi(model, element, distance) * screen
        atomic = atomic + (embedding + half) * _mask(n, i)
    return atomic


def _mask(n: int, index: int):
    return anp.array([1.0 if slot == index else 0.0 for slot in range(n)])


def _forces(model, positions, species, cell, periodic):
    if _grad is None:
        raise RuntimeError("MEAM forces require autograd")

    def total(pos):
        return anp.sum(_per_atom(model, pos, species, cell, periodic))

    return -_grad(total)(positions)


def _stress(model: MEAM, atoms: Atoms, species) -> np.ndarray:
    cell = np.array(atoms.cell.array, dtype=float)
    volume = float(atoms.get_volume())
    step = 1e-6
    periodic = anp.array(np.asarray(atoms.pbc, dtype=float))

    def energy(configuration: Atoms) -> float:
        return float(
            anp.sum(
                _per_atom(
                    model,
                    anp.array(configuration.positions),
                    species,
                    anp.array(configuration.cell.array),
                    periodic,
                )
            )
        )

    base = energy(atoms)
    stress = np.zeros((3, 3))
    for row in range(3):
        for col in range(3):
            deform = np.eye(3)
            deform[row, col] += step
            moved = atoms.copy()
            moved.set_cell(deform @ cell, scale_atoms=True)
            stress[row, col] = (energy(moved) - base) / step / volume
    return stress.reshape(1, 3, 3)
