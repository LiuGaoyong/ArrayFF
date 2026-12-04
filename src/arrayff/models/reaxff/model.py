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

Forces and stress use automatic differentiation (no closed forms); use the
torch or JAX backend for speed.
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
from arrayff.core.dispatch import do, to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System
from arrayff.io.reaxff_ffield import ReaxFFParameters, read_ffield
from arrayff.models.base import Capabilities, Potential
from arrayff.models.electrostatics.eem import EEM
from arrayff.models.electrostatics.kernels import ReaxFFShieldedKernel
from arrayff.models.reaxff.bond_order import bond_state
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
            produces_charges=self.supports_charges, batched=False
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
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Every energy term in kcal/mol (scalars, graph attached)."""
        if system.n_graphs != 1:
            raise ScopeError("ReaxFF evaluates one structure at a time")
        view = pair_view(system, nbrs.pairs)
        topology = nbrs.extras
        state = bond_state(
            system, view, topology, params, bond_cut=self.bond_cut
        )
        terms: dict[str, Any] = {
            "bond": bond_energy(state, topology, params),
            "atom": coordination(system, state, topology, params),
            "lone_pair": lone_pair(system, state, topology, params),
        }
        terms.update(
            valence_angles(
                system,
                state,
                topology,
                params,
                thb_cut=self.thb_cut,
                thb_cutsq=self.thb_cutsq,
            )
        )
        terms.update(
            torsions(system, state, topology, params, thb_cut=self.thb_cut)
        )
        terms["hbond"] = hydrogen_bonds(
            system, state, view, topology, params, hbond_cut=self.hbond_cut
        )
        terms["vdw"] = van_der_waals(
            system,
            view,
            params,
            swa=self.swa,
            swb=self.swb,
            vdw_type=self.vdw_type,
        )
        if self.supports_charges:
            charges = self.charges_arrays(system, nbrs, params)
            terms["coulomb"] = coulomb(
                system, view, params, charges, swa=self.swa, swb=self.swb
            )
            terms["polarization"] = polarization(system, params, charges)
        return terms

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
        out: dict[str, Any] = {}
        if "energy" in want:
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
