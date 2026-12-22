"""Shared solver selection and neighbour-table assembly for electrostatics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.models.electrostatics.kernels import CoulombKernel
from arrayff.models.electrostatics.solvers import (
    CoulombSolver,
    DirectSolver,
    EwaldSolver,
    PMELattice,
    PMESolver,
)
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.container import Neighbors

__all__ = [
    "all_pairs_table",
    "build_electrostatics_table",
    "select_solver",
    "solver_from_neighbors",
]


def select_solver(
    atoms: Atoms,
    *,
    owner_name: str,
    solver: str | CoulombSolver,
    direct: DirectSolver,
    ewald: EwaldSolver,
    pme: PMESolver,
    allow_pme: bool,
    pme_threshold: int,
    long_range_kernel: bool = True,
) -> CoulombSolver:
    """Validate periodicity and pick the Coulomb solver for ``atoms``."""
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if pbc.any() and not pbc.all():
        raise NotImplementedError(
            f"{owner_name} supports fully periodic or "
            f"non-periodic systems only; got pbc={pbc.tolist()}"
        )
    if pbc.all() and atoms.cell.rank != 3:
        raise ValueError("a periodic system needs a full 3D cell")
    if isinstance(solver, CoulombSolver):
        return solver
    if solver == "direct":
        return direct
    if solver == "ewald":
        return ewald
    if solver == "pme":
        return pme
    if pbc.all() and long_range_kernel:
        if allow_pme and len(atoms) >= pme_threshold:
            return pme
        return ewald
    return direct


def solver_from_neighbors(
    nbrs: Neighbors,
    *,
    solver: str | CoulombSolver,
    direct: DirectSolver,
    ewald: EwaldSolver,
    pme: PMESolver,
) -> CoulombSolver:
    """Recover the solver instance corresponding to a built ``Neighbors``."""
    if isinstance(solver, CoulombSolver):
        return solver
    if isinstance(nbrs.reciprocal, PMELattice):
        return pme
    return direct if nbrs.reciprocal is None else ewald


def all_pairs_table(
    atoms: Atoms, *, backend: str, device: Any
) -> NeighborEdgeList:
    """All-pairs directed edge table ``i != j`` moved to ``backend``."""
    n = len(atoms)
    source, target = np.nonzero(~np.eye(n, dtype=bool))
    zeros = np.zeros(len(source), dtype=np.int64)
    table = NeighborEdgeList(
        source=source.astype(np.int64),
        target=target.astype(np.int64),
        shift_x=zeros,
        shift_y=zeros.copy(),
        shift_z=zeros.copy(),
    )
    return table.to_backend(backend, device=device)


def build_electrostatics_table(
    model: Any,
    atoms: Atoms,
    solver: CoulombSolver,
    kernel: CoulombKernel,
    *,
    on_inexact: Callable[[], None] | None = None,
) -> Neighbors:
    """Build and cache the pair and reciprocal table for electrostatics."""
    cutoff = solver.pair_cutoff(atoms, kernel)

    def build(radius: float) -> Neighbors:
        reciprocal = solver.prepare(atoms, kernel)
        if (
            on_inexact is not None
            and reciprocal is not None
            and not kernel.exact_ewald
        ):
            on_inexact()
        if cutoff is None:
            pairs = all_pairs_table(
                atoms, backend=model.backend, device=model.device
            )
        else:
            pairs = NeighborEdgeList.from_ase(
                atoms,
                radius,
                backend=model.backend,
                builder=model.builder,
                device=model.device,
            )
        if isinstance(reciprocal, PMELattice):
            reciprocal = PMELattice(
                kvectors=model._to_backend(reciprocal.kvectors),
                alpha=reciprocal.alpha,
                cutoff=reciprocal.cutoff,
                mesh=reciprocal.mesh,
                b_mod=model._to_backend(reciprocal.b_mod),
                rfft_mult=model._to_backend(reciprocal.rfft_mult),
            )
        elif reciprocal is not None:
            reciprocal = type(reciprocal)(
                kvectors=model._to_backend(reciprocal.kvectors),
                alpha=reciprocal.alpha,
                cutoff=reciprocal.cutoff,
            )
        return Neighbors(pairs=pairs, reciprocal=reciprocal)

    return model._neighbors.get(
        atoms,
        np.inf if cutoff is None else cutoff,
        build,
        model._table_options() + (solver.name,),
    )
