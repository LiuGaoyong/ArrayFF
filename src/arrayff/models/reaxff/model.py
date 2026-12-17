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
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from ase import Atoms, units

from arrayff.core import ad
from arrayff.core.dispatch import do, segment_sum, to_numpy
from arrayff.core.exceptions import ScopeError
from arrayff.core.system import System, graph_volume
from arrayff.data import resolve_potential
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
from arrayff.models.reaxff.terms.nonbonded import (
    C_ELE,
    EV_TO_KCAL,
    Shielded,
    shielded,
    shielded_slope,
    taper,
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
) -> tuple[dict[str, Any], Any, Any, Any]:
    """``(terms in kcal/mol, view, dE/d(pair vector) or None, charges)``.

    ``charges`` is ``None`` when no charge term was evaluated.
    """
    if system.n_graphs != 1:
        raise ScopeError("ReaxFF evaluates one structure at a time")
    view = pair_view(system, nbrs.pairs)
    topology = nbrs.extras
    state = bond_state(
        system, view, topology, params, bond_cut=model.bond_cut, keep=gradient
    )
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
    electrostatic = model.supports_charges and bool(
        selected & {"coulomb", "polarization"}
    )
    swa, swb = model._taper_radii(params)
    tapered = None
    if "vdw" in selected or electrostatic:
        # One taper shared by the van der Waals and the charge kernels.
        tapered = taper(view, swa, swb)
    if "vdw" in selected:
        terms["vdw"] = van_der_waals(
            system,
            view,
            params,
            swa=swa,
            swb=swb,
            vdw_type=model.vdw_type,
            adjoint=picked("vdw"),
            tapered=tapered,
        )
    charges = None
    if electrostatic:
        assert tapered is not None
        kernel = shielded(system, view, params, tapered)
        chi = params["atom"]["chi"][system.species]
        charges, solver_ctx = model._solve_charges(
            system, view, kernel, params, chi
        )
        full = model.charge_response == "relaxed"
        if not full:
            charges = ad.stop_gradient(charges)
        if "coulomb" in selected:
            terms["coulomb"] = coulomb(
                system, view, charges, kernel, adjoint=picked("coulomb")
            )
        if "polarization" in selected:
            # No geometric derivative at fixed charges.
            terms["polarization"] = polarization(system, params, charges)
        if adjoint is not None and full:
            _charge_response(
                model,
                system,
                view,
                params,
                kernel,
                solver_ctx,
                charges,
                selected,
                adjoint,
            )
    if adjoint is None:
        return terms, view, None, charges
    gradient_edges = bond_order_backward(
        system, view, state, topology, params, adjoint
    )
    return terms, view, gradient_edges, charges


def _charge_response(
    model: ReaxFF,
    system: System,
    view: Any,
    params: dict[str, Any],
    kernel: Shielded,
    solver_ctx: Any,
    charges: Any,
    selected: set[str],
    adjoint: Adjoint,
) -> None:
    """Add ``(dE/dq) (dq/dR)`` of the selected charge terms to ``adjoint``.

    The charges solve ``A q + mu 1 = -chi``, ``sum q = 0`` with ``A = ke J
    + diag(2 eta)``.  For ``g = dE/dq`` the adjoint system ``A lambda + nu
    1 = g``, ``sum lambda = 0`` gives ``g . dq = -lambda^T dA q``; ``dA``
    holds ``ke dphi`` of every pair, so pair ``i -> j`` adds ``-ke lambda_i
    q_j phi'(r_ij)`` to ``dE/dr_ij``.
    """
    atom = params["atom"]
    species = system.species
    g = 0.0 * charges
    if "coulomb" in selected:
        g = g + C_ELE * view.to_atoms(view.gather_j(charges) * kernel.phi)
    if "polarization" in selected:
        g = g + EV_TO_KCAL * (
            atom["chi"][species] + 2.0 * atom["eta"][species] * charges
        )
    # ``_solve_with_context(..., -g)`` solves ``A x + mu 1 = g``, ``sum x = 0``.
    response = model._solve_with_context(solver_ctx, -g)
    adjoint.add(
        "edge_r",
        -_QEQ_KE
        * view.gather_i(response)
        * view.gather_j(charges)
        * shielded_slope(kernel),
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
    charge_response:
        ``"frozen"`` (default, as LAMMPS): forces and stress at fixed
        equilibrated charges.  ``"relaxed"``: they include the response of
        the charges to the geometry (``dE/dq dq/dR``, from one adjoint
        solve of the charge equations), so they are the exact derivatives
        of the energy.
    """

    name = "reaxff"
    data_subdir: ClassVar[str] = "reaxff"
    default_layout = "edges"
    supports_charges = True
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        produces_charges=True,
        batched=False,
    )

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
        backend: str = "auto",
        dtype: Any = None,
        device: Any = None,
        builder: str = "auto",
        skin: float = 0.5,
        jit: bool | None = None,
        method: str = "auto",
        charge_response: str = "frozen",
        solver_method: str = "auto",
        cg_threshold: int = 1536,
        element_map: Mapping[int | str, int | str] | None = None,
    ) -> None:
        if charges not in ("qeq", "eem", "none"):
            raise ValueError(
                f"charges must be 'qeq', 'eem' or 'none', got {charges!r}"
            )
        if charge_response not in ("frozen", "relaxed"):
            raise ValueError(
                "charge_response must be 'frozen' or 'relaxed', got "
                f"{charge_response!r}"
            )
        if solver_method not in ("auto", "dense", "cg"):
            raise ValueError(
                "solver_method must be 'auto', 'dense' or 'cg', got "
                f"{solver_method!r}"
            )
        self.charge_response = charge_response
        self.solver_method = solver_method
        self.cg_threshold = int(cg_threshold)
        if solver_method == "cg" and jit is None:
            jit = False
        if isinstance(ffield, ReaxFFParameters):
            self.forcefield = ffield
        else:
            self.forcefield = read_ffield(
                resolve_potential(ffield, self.data_subdir)
            )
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
            element_map=element_map,
        )
        self._eem = EEM(
            chi=0.0,
            eta=1.0,
            kernel=ReaxFFShieldedKernel(1.0, cutoff=self.swb, inner=self.swa),
            solver="direct",
            ke=_QEQ_KE,
            backend=self.backend,
            jit=self.jit,
        )
        self._tables: dict[tuple[int, ...], Any] = {}
        self._param_cache: dict[tuple[int, ...], dict[str, Any]] = {}

    # -- parameters -------------------------------------------------------
    def _numpy_tables(self, elements: np.ndarray) -> tuple[dict, np.ndarray]:
        key = tuple(int(z) for z in elements)
        cached = self._tables.get(key)
        if cached is None:
            symbols = self._map_symbols(elements)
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

    def _bond_radius(self, elements: np.ndarray) -> np.ndarray:
        """``(S, S)`` bond search radius of ``elements`` (without skin)."""
        return self._numpy_tables(elements)[1]

    def _extend_neighbors(self, system: System, nbrs: Neighbors) -> Neighbors:
        from arrayff.neighbors._table import NeighborEdgeList

        pairs = nbrs.pairs.to_backend("numpy")
        assert isinstance(pairs, NeighborEdgeList)
        view = pair_view(system, pairs)
        tables, _ = self._numpy_tables(system.elements)
        radius = self._bond_radius(system.elements)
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
    def _taper_radii(self, params: dict[str, Any]) -> tuple[Any, Any]:
        """``(swa, swb)`` of the non-bonded taper (floats here)."""
        return self.swa, self.swb

    def _charge_matrix(
        self,
        system: System,
        view: Any,
        kernel: Shielded,
        params: dict[str, Any],
    ) -> Any:
        """``A = ke J + diag(2 eta)`` of the charge equilibration.

        ``J`` sums the shielded kernel over the pair list, as
        :class:`~arrayff.models.electrostatics.solvers.direct.DirectSolver`
        does with :class:`ReaxFFShieldedKernel` (same values).
        """
        n = system.n_atoms
        flat = view.centre * n + view.neighbour
        coulomb_matrix = do(
            "reshape", segment_sum(kernel.phi, flat, n * n), (n, n)
        )
        hardness = (2.0 * params["atom"]["eta"])[system.species]
        return _QEQ_KE * coulomb_matrix + do("diag", hardness)

    def _use_cg(self, system: System) -> bool:
        if self.solver_method == "cg":
            return True
        if self.solver_method == "dense":
            return False
        return (
            system.n_atoms >= self.cg_threshold
            and not self._compiles
            and self.backend != "jax"
        )

    def _solve_charges(
        self,
        system: System,
        view: Any,
        kernel: Shielded,
        params: dict[str, Any],
        rhs: Any,
    ) -> tuple[Any, Any]:
        """Solve the charge system; return ``(charges, context)``."""
        if self._use_cg(system):
            hardness = (2.0 * params["atom"]["eta"])[system.species]
            if (
                self.backend == "numpy"
                and type(kernel.phi) is np.ndarray
                and type(rhs) is np.ndarray
                and type(view.centre) is np.ndarray
            ):
                from scipy.sparse import csr_matrix

                n = system.n_atoms
                nz = kernel.phi != 0.0
                idx = np.arange(n, dtype=np.int64)
                rows = np.concatenate([view.centre[nz], idx])
                cols = np.concatenate([view.neighbour[nz], idx])
                vals = np.concatenate([_QEQ_KE * kernel.phi[nz], hardness])
                csr = csr_matrix((vals, (rows, cols)), shape=(n, n))
                csr.sum_duplicates()
                diag = csr.diagonal()
                charges, _ = self._eem._solve_cg_operator_with_mu(
                    csr.dot, diag, rhs
                )
                return charges, ("csr_cg", csr, diag)

            same = view.centre == view.neighbour
            diag = hardness + _QEQ_KE * segment_sum(
                do("where", same, kernel.phi, 0.0),
                view.centre,
                system.n_atoms,
            )

            def matvec(v: Any) -> Any:
                return hardness * v + _QEQ_KE * view.to_atoms(
                    kernel.phi * view.gather_j(v)
                )

            ctx = ("cg", matvec, diag)
            return self._eem._solve_cg_operator(matvec, diag, rhs), ctx

        matrix = self._charge_matrix(system, view, kernel, params)
        if (
            self.backend == "numpy"
            and type(matrix) is np.ndarray
            and type(rhs) is np.ndarray
        ):
            from scipy.linalg import LinAlgError, cho_factor, cho_solve

            try:
                fac = cho_factor(matrix, check_finite=False)
                n = matrix.shape[0]
                rhs_mat = np.column_stack((-rhs, np.ones(n, dtype=rhs.dtype)))
                sol = cho_solve(fac, rhs_mat, check_finite=False)
                y, z = sol[:, 0], sol[:, 1]
                z_sum = float(z.sum())
                lam = float(y.sum()) / z_sum
                return y - lam * z, ("cho", fac, z, z_sum)
            except LinAlgError:
                pass
        return self._eem._solve_dense(matrix, rhs), ("dense", matrix)

    def _solve_with_context(self, ctx: Any, rhs: Any) -> Any:
        kind = ctx[0]
        if kind == "csr_cg":
            _, csr, diag = ctx
            return self._eem._solve_cg_operator_with_mu(
                csr.dot, diag, rhs, use_warm=False
            )[0]
        if kind == "cg":
            _, matvec, diag = ctx
            return self._eem._solve_cg_operator_with_mu(
                matvec, diag, rhs, use_warm=False
            )[0]
        if kind == "cho":
            from scipy.linalg import cho_solve

            _, fac, z, z_sum = ctx
            y = cho_solve(fac, -rhs, check_finite=False)
            lam = float(y.sum()) / z_sum
            return y - lam * z
        _, matrix = ctx
        return self._eem._solve_dense(matrix, rhs)

    def charges_arrays(
        self, system: System, nbrs: Neighbors, params: dict[str, Any]
    ) -> Any:
        """Equilibrated charges (detached)."""
        view = pair_view(system, nbrs.pairs)
        swa, swb = self._taper_radii(params)
        kernel = shielded(system, view, params, taper(view, swa, swb))
        charges, _ = self._solve_charges(
            system, view, kernel, params, params["atom"]["chi"][system.species]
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
        terms, view, gradient, _ = _reaxff_terms(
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
        charges = None
        if "forces" in want or "stress" in want:
            terms, view, gradient, charges = _reaxff_terms(
                self, system, nbrs, params, gradient=True
            )
            gradient = KCAL * gradient
            if "energy" in want:
                total = sum(terms.values())
                out["energy"] = do("reshape", KCAL * total, (1,))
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
            terms, _, _, charges = _reaxff_terms(self, system, nbrs, params)
            total = sum(terms.values())
            out["energy"] = do("reshape", KCAL * total, (1,))
        if "charges" in want:
            if charges is None:
                charges = self.charges_arrays(system, nbrs, params)
            out["charges"] = ad.stop_gradient(charges)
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
