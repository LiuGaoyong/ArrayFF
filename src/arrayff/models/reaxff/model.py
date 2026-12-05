"""Reactive force field (ReaxFF), following LAMMPS ``pair_style reaxff``.

The total energy is the sum of the terms reported by LAMMPS
``compute pair reaxff``::

    bond + atom (over/under coordination) + lone_pair + angle + penalty
    + coalition + hbond + torsion + conjugation + vdw + coulomb
    + polarization

Charges come from the built-in charge equilibration (the LAMMPS
``fix qeq/reaxff`` model: electronegativity equalisation with the ReaxFF
shielded, tapered kernel) and enter the energy with frozen response
(Hellmann-Feynman forces, as in LAMMPS).  With ``charges="none"`` the
Coulomb and polarization terms are dropped, so an external charge model can
be added, e.g. ``"reaxff+qeq"``.

Forces and stress are closed form: every term adds its derivatives by the
bond orders, ``Delta`` and the geometry to an :class:`Adjoint`, and
:func:`bond_order_backward` carries them back to the pair vectors (LAMMPS
``Cdbo`` / ``CdDelta``).  ``method="autodiff"`` differentiates the energy
instead.
"""

from __future__ import annotations

import dataclasses as dc
import hashlib
import pathlib
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.data import chemical_symbols

from arrayff.core import ad
from arrayff.core.dispatch import do, segment_sum, to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System, graph_volume
from arrayff.io.reaxff_ffield import ReaxFFParameters, read_ffield
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics.eem import EEM
from arrayff.models.electrostatics.kernels import ReaxFFShieldedKernel
from arrayff.models.reaxff.bond_order import (
    Adjoint,
    bond_order_backward,
    bond_state,
)
from arrayff.models.reaxff.params import GP, bond_radius, element_tables
from arrayff.models.reaxff.terms import (
    bond_energy,
    coordination,
    coulomb,
    hydrogen_bonds,
    lone_pair,
    polarization,
    torsions,
    valence_angles,
    van_der_waals,
)
from arrayff.models.reaxff.topology import build_topology
from arrayff.neighbors.container import Neighbors
from arrayff.neighbors.pairs import pair_view

__all__ = ["KCAL", "TERMS", "ReaxFF"]

#: kcal/mol in eV.
KCAL = units.kcal / units.mol

#: Energy terms, in the order of LAMMPS ``compute pair reaxff``.
TERMS = (
    "bond",
    "atom",
    "lone_pair",
    "angle",
    "penalty",
    "coalition",
    "hbond",
    "torsion",
    "conjugation",
    "vdw",
    "coulomb",
    "polarization",
)

#: Coulomb constant of the LAMMPS charge solver (``fix qeq/reaxff``).
_QEQ_KE = 14.4


def _vdw_type(ff: ReaxFFParameters) -> int:
    """Van der Waals flavour, decided like LAMMPS (last element wins)."""
    kind = 0
    for symbol in ff.elements:
        atom = ff.atoms[symbol]
        inner = atom["rcore2"] > 0.01 and atom["acore2"] > 0.01
        shielded = atom["gamma_w"] > 0.5
        if inner:
            kind = 3 if shielded else 2
        elif shielded:
            kind = 1
        else:
            raise ValueError(
                f"inconsistent van der Waals parameters for {symbol}: no "
                "shielding and no inner wall"
            )
    return kind


def _reaxff_terms(
    model: ReaxFF,
    system: System,
    nbrs: Neighbors,
    params: dict[str, Any],
    *,
    only: tuple[str, ...] | None = None,
    gradient: bool = False,
) -> tuple[dict[str, Any], Any, Any]:
    """``(terms in kcal/mol, view, dE/d(pair vector) or None)``."""
    if system.n_graphs != 1:
        raise ScopeError("ReaxFF evaluates one structure at a time")
    view = pair_view(system, nbrs.pairs)
    topology = nbrs.extras
    state = bond_state(system, view, topology, params, bond_cut=model.bond_cut)
    adjoint = None
    if gradient:
        adjoint = Adjoint(
            system.n_atoms, int(state.bo.shape[0]), int(view.r.shape[0])
        )
    selected = set(TERMS if only is None else only)
    terms: dict[str, Any] = {}

    def picked(*names: str) -> Adjoint | None:
        """The adjoint when every term of one kernel is selected."""
        if adjoint is not None and not set(names) <= selected:
            raise ValueError(f"{names} are computed together")
        return adjoint

    if "bond" in selected:
        terms["bond"] = bond_energy(state, topology, params, picked("bond"))
    if "atom" in selected:
        terms["atom"] = coordination(
            system, state, topology, params, picked("atom")
        )
    if "lone_pair" in selected:
        terms["lone_pair"] = lone_pair(
            system, state, topology, params, picked("lone_pair")
        )
    if selected & {"angle", "penalty", "coalition"}:
        terms.update(
            valence_angles(
                system,
                state,
                topology,
                params,
                thb_cut=model.thb_cut,
                thb_cutsq=model.thb_cutsq,
                adjoint=picked("angle", "penalty", "coalition"),
            )
        )
    if selected & {"torsion", "conjugation"}:
        terms.update(
            torsions(
                system,
                state,
                topology,
                params,
                thb_cut=model.thb_cut,
                adjoint=picked("torsion", "conjugation"),
            )
        )
    if "hbond" in selected:
        terms["hbond"] = hydrogen_bonds(
            system,
            state,
            view,
            topology,
            params,
            hbond_cut=model.hbond_cut,
            adjoint=picked("hbond"),
        )
    if "vdw" in selected:
        terms["vdw"] = van_der_waals(
            system,
            view,
            params,
            swa=model.swa,
            swb=model.swb,
            vdw_type=model.vdw_type,
            adjoint=picked("vdw"),
        )
    if model.supports_charges and selected & {"coulomb", "polarization"}:
        charges = model.charges_arrays(system, nbrs, params)
        if "coulomb" in selected:
            terms["coulomb"] = coulomb(
                system,
                view,
                params,
                charges,
                swa=model.swa,
                swb=model.swb,
                adjoint=picked("coulomb"),
            )
        if "polarization" in selected:
            # Fixed charges: no geometric derivative.
            terms["polarization"] = polarization(system, params, charges)
    if adjoint is None:
        return terms, view, None
    return terms, view, bond_order_backward(
        system, view, state, topology, params, adjoint
    )


class ReaxFF(Potential[dict[str, Any]]):
    """ReaxFF potential from a force field file.

    Parameters
    ----------
    ffield:
        Path of a ReaxFF ``ffield`` file or parsed :class:`ReaxFFParameters`.
    charges:
        ``"qeq"`` (default) / ``"eem"``: built-in charge equilibration (both
        names select the LAMMPS ``fix qeq/reaxff`` model); ``"none"``: no
        Coulomb or polarization energy.
    bond_cut, hbond_cut:
        Bond and hydrogen-bond search radii (LAMMPS defaults 5 and 7.5 A).
    thb_cut, thb_cutsq:
        Bond order thresholds of valence angles and torsions.
    nonb_cut:
        Non-bonded cutoff; defaults to the force field's upper taper radius.
    """

    name = "reaxff"
    default_layout = "edges"
    supports_charges = True

    def __init__(
        self,
        ffield: str | pathlib.Path | ReaxFFParameters,
        *,
        charges: str = "qeq",
        bond_cut: float = 5.0,
        hbond_cut: float = 7.5,
        thb_cut: float = 0.001,
        thb_cutsq: float = 0.00001,
        nonb_cut: float | None = None,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        builder: str = "scipy",
        skin: float = 0.5,
        jit: bool = False,
        method: str = "auto",
    ) -> None:
        if charges not in ("qeq", "eem", "none"):
            raise ValueError(
                f"charges must be 'qeq', 'eem' or 'none', got {charges!r}"
            )
        if isinstance(ffield, ReaxFFParameters):
            self.forcefield = ffield
        else:
            self.forcefield = read_ffield(ffield)
        general = self.forcefield.general
        self.swa = float(general[GP.swa])
        self.swb = float(general[GP.swb] if nonb_cut is None else nonb_cut)
        self.bond_cut = float(bond_cut)
        self.hbond_cut = float(hbond_cut)
        self.thb_cut = float(thb_cut)
        self.thb_cutsq = float(thb_cutsq)
        self.vdw_type = _vdw_type(self.forcefield)
        self.charge_mode = charges
        self.supports_charges = charges != "none"
        self.capabilities = Capabilities(
            analytic_forces=True,
            analytic_stress=True,
            produces_charges=self.supports_charges,
            batched=False,
        )
        super().__init__(
            max(self.swb, self.hbond_cut, self.bond_cut),
            backend=backend,
            dtype=dtype,
            device=device,
            builder=builder,
            skin=skin,
            jit=jit,
            method=method,
            layout="edges",
        )
        self._eem = EEM(
            chi=0.0,
            eta=1.0,
            kernel=ReaxFFShieldedKernel(1.0, cutoff=self.swb, inner=self.swa),
            solver="direct",
            ke=_QEQ_KE,
        )
        self._tables: dict[tuple[int, ...], Any] = {}
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}

    # -- parameters -------------------------------------------------------
    def _numpy_tables(self, elements: np.ndarray) -> tuple[dict, np.ndarray]:
        key = tuple(int(z) for z in elements)
        cached = self._tables.get(key)
        if cached is None:
            symbols = [chemical_symbols[z] for z in key]
            tables = element_tables(self.forcefield, symbols)
            bo_cut = 0.01 * float(self.forcefield.general[GP.bo_cut])
            radius = bond_radius(tables["pair"], bo_cut, self.bond_cut)
            cached = (tables, radius)
            self._tables[key] = cached
        return cached

    def element_parameters(self, elements: np.ndarray) -> dict[str, Any]:
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        tables, _ = self._numpy_tables(elements)
        params = {
            group: {
                name: self._to_backend(value) for name, value in data.items()
            }
            for group, data in tables.items()
        }
        params["gp"] = self._to_backend(self.forcefield.general)
        self._param_cache[key] = params
        return params

    # -- neighbour tables ------------------------------------------------
    def _table(self, atoms: Atoms) -> Neighbors:
        # The bonded topology depends on the species, unlike plain tables.
        digest = hashlib.blake2b(
            np.asarray(atoms.numbers, dtype=np.int64).tobytes(),
            digest_size=8,
        ).hexdigest()

        def build(cutoff: float) -> Neighbors:
            nbrs = Neighbors(pairs=self._build_table(atoms, cutoff))
            return self._extend_neighbors(System.from_atoms(atoms), nbrs)

        return self._neighbors.get(
            atoms,
            self._cutoff_for(atoms),
            build,
            self._table_options() + (digest,),
        )

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        pairs = nbrs.pairs.to_backend("numpy")
        view = pair_view(system, pairs)
        tables, radius = self._numpy_tables(system.elements)
        topology = build_topology(
            np.asarray(pairs.source),
            np.asarray(pairs.target),
            np.asarray(pairs.shift),
            np.asarray(view.r),
            np.asarray(system.species),
            tables,
            radius,
            skin=self.skin,
            hbond_cut=self.hbond_cut,
        )
        return dc.replace(
            nbrs, extras=topology.to_backend(self.backend, self.device)
        )

    def _batch_context(self, atoms_list):
        raise ScopeError("ReaxFF evaluates one structure at a time")

    # -- kernels ------------------------------------------------------------
    def charges_arrays(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        """Equilibrated charges (detached: frozen charge response)."""
        atom = params["atom"]
        eem_params = {
            "chi": atom["chi"],
            "hardness": 2.0 * atom["eta"],
            "gamma": atom["gamma"],
        }
        charges = self._eem.solve_charges(
            system, Neighbors(pairs=nbrs.pairs), eem_params
        )
        return ad.stop_gradient(charges)

    def energy_terms(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        only: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Every energy term in kcal/mol (scalars, graph attached)."""
        return _reaxff_terms(self, system, nbrs, params, only=only)[0]

    def energy_gradient(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        only: tuple[str, ...] | None = None,
    ) -> tuple[Any, Any, Any]:
        """``(energy (1,), dE/d(pair vector) (E, 3), view)`` in eV.

        ``only`` restricts the terms (as named in :data:`TERMS`).
        """
        terms, view, gradient = _reaxff_terms(
            self, system, nbrs, params, only=only, gradient=True
        )
        total = sum(terms.values())
        return do("reshape", KCAL * total, (1,)), KCAL * gradient, view

    def total_energy(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        terms = self.energy_terms(system, nbrs, params)
        total = sum(terms.values())
        return do("reshape", KCAL * total, (1,))

    def per_atom_energy(self, system, nbrs, params):
        raise ScopeError("ReaxFF does not provide per-atom energies")

    def analytic(
        self,
        system: System,
        nbrs: Neighbors,
        params: dict[str, Any],
        want: tuple[str, ...],
    ) -> dict[str, Any]:
        """Energy, charges, and closed-form forces and stress.

        ``dE / d(pair vector)`` comes from :meth:`energy_gradient`; an edge
        ``i -> j`` pushes ``+g`` on ``i`` and ``-g`` on ``j``, and the
        virial is ``sum d_ij (x) g_ij``.
        """
        out: dict[str, Any] = {}
        if "forces" in want or "stress" in want:
            energy, gradient, view = self.energy_gradient(system, nbrs, params)
            if "energy" in want:
                out["energy"] = energy
            if "forces" in want:
                out["forces"] = view.to_atoms(gradient) - segment_sum(
                    gradient, view.neighbour, view.n_atoms
                )
            if "stress" in want:
                virial = do(
                    "einsum", "ei,ej->ij", view.vectors, gradient
                )[None]
                virial = 0.5 * (virial + do("swapaxes", virial, -1, -2))
                out["stress"] = virial / graph_volume(system)[:, None, None]
        elif "energy" in want:
            out["energy"] = self.total_energy(system, nbrs, params)
        if "charges" in want:
            out["charges"] = self.charges_arrays(system, nbrs, params)
        return out

    # -- user API ------------------------------------------------------------
    def components(self, atoms: Atoms) -> dict[str, float]:
        """Every energy term of ``atoms`` in eV (LAMMPS ``compute pair``)."""
        system, nbrs, params = self._context(atoms)
        terms = self.energy_terms(system, nbrs, params)
        return {
            name: KCAL * float(np.asarray(to_numpy(terms[name])))
            if name in terms
            else 0.0
            for name in TERMS
        }

    def charges(self, atoms: Atoms) -> np.ndarray:
        if not self.supports_charges:
            raise ScopeError("ReaxFF(charges='none') has no charges")
        return self.evaluate(atoms, properties=("charges",))["charges"]
