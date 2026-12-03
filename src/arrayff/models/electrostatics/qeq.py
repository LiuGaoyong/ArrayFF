"""Charge equilibration (QEq).

Implements the Rappe-Goddard charge equilibration model with the extended
matrix formulation used by DMFF's QEq solver::

    [ H  1 ] [q   ]   [ -chi ]
    [ 1T 0 ] [lam ] = [  Q   ]

``H_ii = J_i`` and, for ``i != j``, ``H_ij = k_e K(r_ij)`` with one of two
pair kernels selected by ``kernel``:

* ``"shielded"`` (default): ``K(r) = 1 / sqrt(r^2 + lambda^2)``.
* ``"gaussian"``: ``K(r) = erf(r / lambda) / r``, the interaction of two
  Gaussian charge clouds.

Fully periodic cells are summed with Ewald (real space ``erfc``, reciprocal
space, self and neutralising-background terms).  For the Gaussian kernel the
remainder ``-erfc(r / lambda) / r`` is short ranged, so the sum converges to
``ewald_accuracy``.  For the shielded kernel the remainder
``1 / sqrt(r^2 + lambda^2) - 1 / r`` only decays like ``r^-3``; it is summed
in real space up to ``shielded_cutoff`` with a smooth switch over its outer
half, which is an approximation whose error decreases with that cutoff (use
the Gaussian kernel when periodic accuracy matters).  Mixed boundary
conditions are not supported.

Forces and stress are available in two charge-response modes:

* ``charge_response="frozen"``: Hellmann-Feynman truncation, the charges are
  solved once and detached.
* ``charge_response="relaxed"``: the AD path differentiates through the
  linear solve; the analytic path uses the envelope theorem (the first-order
  charge-response term vanishes at the QEq minimum), so both modes share the
  closed-form forces and virial.
"""

from __future__ import annotations

import warnings
from math import pi, sqrt
from typing import Any, NamedTuple

import numpy as np
from ase import Atoms

from arrayff.models.electrostatics.ewald import ewald_setup
from arrayff.neighbors._list import neighbor_list
from arrayff.models.base import Capabilities, PotentialBase
from arrayff.core import ad
from arrayff.core.atoms import atoms_to_arrays, species_of
from arrayff.core.dispatch import do, dtype_of, segment_sum, to_numpy
from arrayff.core.exceptions import AccuracyWarning, ScopeError
from arrayff.core.jit import FAILED, KernelCache, autojit
from arrayff.core.stress import stress_autodiff, stress_finite_difference

__all__ = ["KE", "QEq"]

#: Coulomb constant in eV * Angstrom / e^2.
KE = 14.399645

_KERNELS = ("shielded", "gaussian")
_SQRT_PI = sqrt(pi)

#: The shielding remainder is switched off over ``[0.5, 1] * cutoff``; a wide
#: window keeps the truncated ``r^-3`` lattice sum smooth and well converged.
_TAPER_START = 0.5


def _taper(r: Any, cutoff: float) -> tuple[Any, Any]:
    """C2 quintic switch from 1 to 0 over ``[_TAPER_START, 1] * cutoff``."""
    inner = _TAPER_START * cutoff
    width = cutoff - inner
    x = (r - inner) / width
    x = do("where", r <= inner, 0.0, x)
    x = do("where", r >= cutoff, 1.0, x)
    value = 1.0 - x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
    derivative = -30.0 * x * x * (1.0 - x) * (1.0 - x) / width
    return value, derivative


class _Static(NamedTuple):
    """Python scalars that select the kernel branch (not traced)."""

    periodic: bool
    alpha: float


class _Arrays(NamedTuple):
    """Backend arrays handed to the (possibly compiled) kernels."""

    positions: Any
    cell: Any
    chi: Any
    hardness: Any
    source: Any  # (E,) pair start
    target: Any  # (E,) pair end
    pair: Any  # (E,) flat index source * N + target
    shifts: Any  # (E, 3) lattice translation of target
    kvectors: Any  # (K, 3) reciprocal lattice indices


class QEq(PotentialBase):
    """Charge equilibration for electronegativity/hardness parameters.

    Parameters
    ----------
    chi, J:
        Electronegativity (eV) and idempotential (eV/e^2), either a scalar or
        a mapping ``{atomic_number: value}``.
    shielding:
        Length ``lambda`` of the pair kernel in Angstrom.
    q_total:
        Total charge constraint.
    kernel:
        ``"shielded"`` (default) or ``"gaussian"``.
    ewald_accuracy:
        Target relative accuracy of the Ewald sum (periodic cells only).
    ewald_cutoff:
        Real-space cutoff of the Ewald ``erfc`` term in Angstrom.
    shielded_cutoff:
        Real-space cutoff of the shielding remainder for
        ``kernel="shielded"`` in periodic cells.
    charge_response:
        ``"frozen"`` (default) or ``"relaxed"``.
    """

    supports_charges = True
    name = "qeq"
    capabilities = Capabilities(
        analytic_forces=True, analytic_stress=True, produces_charges=True
    )

    def __init__(
        self,
        chi: float | dict[int, float],
        J: float | dict[int, float],
        shielding: float = 1.0,
        q_total: float = 0.0,
        *,
        kernel: str = "shielded",
        ewald_accuracy: float = 1e-6,
        ewald_cutoff: float = 10.0,
        shielded_cutoff: float = 20.0,
        charge_response: str = "frozen",
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        jit: bool = False,
        method: str = "auto",
    ) -> None:
        super().__init__(
            backend=backend,
            dtype=dtype,
            device=device,
            jit=jit,
            method=method,
        )
        if charge_response not in ("frozen", "relaxed"):
            raise ValueError(
                "charge_response must be 'frozen' or 'relaxed', got "
                f"{charge_response!r}"
            )
        if kernel not in _KERNELS:
            raise ValueError(
                f"kernel must be one of {_KERNELS}, got {kernel!r}"
            )
        if shielding <= 0.0:
            raise ValueError("shielding must be positive")
        self.chi = chi
        self.J = J
        self.shielding = float(shielding)
        self.q_total = float(q_total)
        self.kernel = kernel
        self.ewald_accuracy = float(ewald_accuracy)
        self.ewald_cutoff = float(ewald_cutoff)
        self.shielded_cutoff = float(shielded_cutoff)
        self.charge_response = charge_response
        self._jit_cache = KernelCache()
        self._warned_shielded = False

    def _warn_shielded_periodic(self) -> None:
        if self.kernel != "shielded" or self._warned_shielded:
            return
        self._warned_shielded = True
        warnings.warn(
            "QEq(kernel='shielded') in a periodic cell truncates the r^-3 "
            f"shielding remainder at shielded_cutoff={self.shielded_cutoff} "
            "Angstrom, an approximation that can shift equilibrated energies "
            "noticeably; use kernel='gaussian' for an exact Ewald sum.",
            AccuracyWarning,
            stacklevel=4,
        )

    # -- setup ---------------------------------------------------------------
    def _per_element(self, value: float | dict[int, float], elements):
        if isinstance(value, dict):
            missing = [int(z) for z in elements if int(z) not in value]
            if missing:
                raise KeyError(
                    f"Missing QEq parameter for Z={missing}; "
                    f"available keys: {sorted(value)}"
                )
            return np.array([float(value[int(z)]) for z in elements])
        return np.full(len(elements), float(value))

    def _setup(self, atoms: Atoms) -> tuple[_Arrays, _Static]:
        """Return the kernel arrays and the static branch selectors.

        The real-space sum runs over a flat list of directed pairs
        ``source -> target + shift`` within the real-space cutoff (all pairs
        for clusters), so memory grows with the number of neighbours rather
        than with ``N^2`` times the number of lattice images.
        """
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if pbc.any() and not pbc.all():
            raise NotImplementedError(
                "QEq supports fully periodic or non-periodic systems only; "
                f"got pbc={pbc.tolist()}"
            )
        periodic = bool(pbc.all())
        if periodic and atoms.cell.rank != 3:
            raise ValueError("a periodic QEq system needs a full 3D cell")

        elements, species_np = species_of(atoms.numbers)
        positions, _, cell, _ = atoms_to_arrays(
            atoms, self.backend, self.dtype, self.device
        )
        chi = self._per_element(self.chi, elements)[species_np]
        hardness = self._per_element(self.J, elements)[species_np]
        n = len(atoms)

        if periodic:
            self._warn_shielded_periodic()
            extra = (
                self.shielded_cutoff
                if self.kernel == "shielded"
                else self.shielding * sqrt(-np.log(self.ewald_accuracy))
            )
            setup = ewald_setup(
                np.asarray(atoms.cell.array, dtype=float),
                accuracy=self.ewald_accuracy,
                real_cutoff=self.ewald_cutoff,
                extra_cutoff=extra,
            )
            source, target, shifts = neighbor_list(
                "ijS", atoms, setup.cutoff, backend="scipy", sorted=False
            )
            kvectors = setup.kvectors
            static = _Static(True, setup.alpha)
        else:
            source, target = np.nonzero(~np.eye(n, dtype=bool))
            shifts = np.zeros((len(source), 3), dtype=int)
            kvectors = np.zeros((0, 3), dtype=int)
            static = _Static(False, 0.0)

        source = np.asarray(source, dtype=np.int64)
        target = np.asarray(target, dtype=np.int64)
        dtype = dtype_of(positions)

        def as_float(value: np.ndarray) -> Any:
            return do("astype", self._to_backend(value), dtype)

        arrays = _Arrays(
            positions=positions,
            cell=cell,
            chi=as_float(chi),
            hardness=as_float(hardness),
            source=self._to_backend(source),
            target=self._to_backend(target),
            pair=self._to_backend(source * n + target),
            shifts=as_float(np.asarray(shifts, dtype=float)),
            kvectors=as_float(kvectors.astype(float)),
        )
        return arrays, static

    # -- kernel pieces -------------------------------------------------------
    def _pair_kernel(self, r: Any, static: _Static) -> tuple[Any, Any]:
        """Return ``(phi, dphi/dr)`` of the real-space pair term."""
        lam = self.shielding
        if not static.periodic:
            if self.kernel == "shielded":
                inverse = 1.0 / do("sqrt", r * r + lam * lam)
                return KE * inverse, -KE * r * inverse**3
            erf = do("scipy.special.erf", r / lam)
            gauss = 2.0 / (lam * _SQRT_PI) * do("exp", -((r / lam) ** 2))
            return KE * erf / r, KE * (gauss / r - erf / (r * r))

        alpha = static.alpha
        erfc = do("scipy.special.erfc", alpha * r)
        phi = erfc / r
        dphi = (
            -2.0 * alpha / _SQRT_PI * do("exp", -((alpha * r) ** 2)) / r
            - erfc / (r * r)
        )
        if self.kernel == "gaussian":
            erfc_lam = do("scipy.special.erfc", r / lam)
            phi = phi - erfc_lam / r
            dphi = dphi + (
                2.0 / (lam * _SQRT_PI) * do("exp", -((r / lam) ** 2)) / r
                + erfc_lam / (r * r)
            )
        else:
            inverse = 1.0 / do("sqrt", r * r + lam * lam)
            remainder = inverse - 1.0 / r
            d_remainder = -r * inverse**3 + 1.0 / (r * r)
            switch, d_switch = _taper(r, self.shielded_cutoff)
            phi = phi + remainder * switch
            dphi = dphi + d_remainder * switch + remainder * d_switch
        return KE * phi, KE * dphi

    def _real_geometry(
        self, positions: Any, cell: Any, arrays: _Arrays
    ) -> tuple[Any, Any]:
        """Return the ``(E, 3)`` pair vectors and ``(E,)`` distances."""
        vectors = (
            positions[arrays.target]
            - positions[arrays.source]
            + do("matmul", arrays.shifts, cell)
        )
        return vectors, do("sqrt", do("sum", vectors * vectors, axis=-1))

    def _reciprocal(
        self, cell: Any, kvectors: Any, alpha: float
    ) -> tuple[Any, Any, Any]:
        """Return ``k (K, 3)``, ``|k|^2`` and the Ewald weight ``A(k)``."""
        reciprocal = 2.0 * pi * do("transpose", do("linalg.inv", cell))
        k = do("matmul", kvectors, reciprocal)
        k2 = do("sum", k * k, axis=-1)
        weight = 4.0 * pi * do("exp", -k2 / (4.0 * alpha * alpha)) / k2
        return k, k2, weight

    def _matrix(
        self,
        positions: Any,
        cell: Any,
        arrays: _Arrays,
        static: _Static,
    ) -> tuple[Any, tuple[Any, Any]]:
        """Return the QEq hardness matrix and the real-space geometry."""
        geometry = self._real_geometry(positions, cell, arrays)
        phi, _ = self._pair_kernel(geometry[1], static)
        n = positions.shape[0]
        matrix = do(
            "reshape", segment_sum(phi, arrays.pair, n * n), (n, n)
        )
        diagonal = arrays.hardness
        if static.periodic:
            alpha = static.alpha
            volume = do("abs", do("linalg.det", cell))
            k, _, weight = self._reciprocal(cell, arrays.kvectors, alpha)
            phase = do("matmul", positions, do("transpose", k))
            cos = do("cos", phase)
            sin = do("sin", phase)
            reciprocal = do(
                "matmul", cos * weight, do("transpose", cos)
            ) + do("matmul", sin * weight, do("transpose", sin))
            matrix = matrix + KE / volume * reciprocal
            # Neutralising background (a constant once sum(q) is fixed).
            matrix = matrix - KE * pi / (volume * alpha * alpha)
            diagonal = diagonal - KE * 2.0 * alpha / _SQRT_PI
        return matrix + do("diag", diagonal), geometry

    def _solve(self, matrix: Any, chi: Any) -> Any:
        n = matrix.shape[0]
        top = do(
            "concatenate",
            [matrix, do("ones", (n, 1), like=matrix)],
            axis=1,
        )
        bottom = do(
            "concatenate",
            [
                do("ones", (1, n), like=matrix),
                do("zeros", (1, 1), like=matrix),
            ],
            axis=1,
        )
        augmented = do("concatenate", [top, bottom], axis=0)
        # Derive the constraint entry from ``chi`` so it inherits the
        # dtype/device (and the trace) of the inputs.
        total = do("reshape", do("sum", chi * 0.0) + self.q_total, (1,))
        rhs = do("concatenate", [-chi, total], axis=0)
        return do("linalg.solve", augmented, rhs)[:n]

    @staticmethod
    def _energy(charges: Any, chi: Any, matrix: Any) -> Any:
        quadratic = do("sum", charges * do("matmul", matrix, charges))
        return do("sum", chi * charges) + 0.5 * quadratic

    def _energy_fn(
        self,
        arrays: _Arrays,
        static: _Static,
        charges: Any | None,
    ):
        """``(positions, cell) -> energy``; ``charges=None`` relaxes them."""

        def energy(positions: Any, cell: Any) -> Any:
            matrix, _ = self._matrix(positions, cell, arrays, static)
            q = self._solve(matrix, arrays.chi) if charges is None else charges
            return self._energy(q, arrays.chi, matrix)

        return energy

    # -- analytic path -------------------------------------------------------
    def _analytic(
        self,
        arrays: _Arrays,
        static: _Static,
        *,
        want_forces: bool = False,
        want_stress: bool = False,
    ) -> dict[str, Any]:
        """Energy, charges and (envelope-theorem) forces/stress."""
        positions, cell, chi = arrays.positions, arrays.cell, arrays.chi
        matrix, (vectors, r) = self._matrix(positions, cell, arrays, static)
        charges = self._solve(matrix, chi)
        out = {
            "energy": self._energy(charges, chi, matrix),
            "charges": charges,
        }
        if not (want_forces or want_stress):
            return out

        _, dphi = self._pair_kernel(r, static)
        qq = charges[arrays.source] * charges[arrays.target]
        coefficient = qq * dphi / r
        forces = segment_sum(
            coefficient[:, None] * vectors, arrays.source, positions.shape[0]
        )
        virial = 0.5 * do(
            "einsum", "e,ek,el->kl", coefficient, vectors, vectors
        )
        volume = do("abs", do("linalg.det", cell))
        if static.periodic:
            alpha = static.alpha
            k, k2, weight = self._reciprocal(cell, arrays.kvectors, alpha)
            phase = do("matmul", positions, do("transpose", k))
            cos = do("cos", phase)
            sin = do("sin", phase)
            cos_q = do("matmul", charges, cos)
            sin_q = do("matmul", charges, sin)
            prefactor = KE / volume
            term = charges[:, None] * (
                sin * cos_q[None, :] - cos * sin_q[None, :]
            )
            forces = forces + prefactor * do(
                "matmul", term * weight[None, :], k
            )
            if want_stress:
                e_k = 0.5 * prefactor * weight * (cos_q**2 + sin_q**2)
                eye = do("eye", 3, like=positions)
                factor = 2.0 * e_k * (1.0 / k2 + 1.0 / (4.0 * alpha**2))
                virial = virial + do("einsum", "k,ki,kj->ij", factor, k, k)
                virial = virial - do("sum", e_k) * eye
                total = do("sum", charges)
                background = -0.5 * prefactor * pi * total**2 / alpha**2
                virial = virial - background * eye
        if want_forces:
            out["forces"] = forces
        if want_stress:
            out["stress"] = virial / volume
        return out

    def _jit_analytic(
        self,
        arrays: tuple[Any, ...],
        static: _Static,
        want: tuple[str, ...],
    ) -> dict[str, Any] | None:
        names = ("energy", "charges") + tuple(
            p for p in ("forces", "stress") if p in want
        )
        key = (
            "qeq",
            names,
            static,
            tuple(
                (tuple(getattr(a, "shape", ())), str(getattr(a, "dtype", "")))
                for a in arrays
            ),
        )
        compiled = self._jit_cache.get(key)
        if compiled is FAILED:
            return None
        if compiled is None:

            def kernel(*args: Any) -> tuple[Any, ...]:
                out = self._analytic(
                    _Arrays(*args),
                    static,
                    want_forces="forces" in names,
                    want_stress="stress" in names,
                )
                return tuple(out[name] for name in names)

            compiled = autojit(kernel, backend=self.backend)
            self._jit_cache[key] = compiled
        try:
            values = compiled(*arrays)
        except Exception as exc:  # pragma: no cover - backend dependent
            warnings.warn(
                "QEq jit failed; falling back to eager: " + str(exc),
                RuntimeWarning,
                stacklevel=3,
            )
            self._jit_cache[key] = FAILED
            return None
        return dict(zip(names, values))

    # -- public API ----------------------------------------------------------
    def clear_cache(self) -> None:
        self._jit_cache.clear()

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        props = tuple(properties)
        unknown = set(props) - {"energy", "forces", "stress", "charges"}
        if unknown:
            raise ScopeError(
                f"Unsupported properties for QEq: {sorted(unknown)}"
            )
        if "stress" in props and atoms.cell.rank != 3:
            raise ValueError("stress requires a fully periodic cell")

        resolved = self._resolve_method(method)
        arrays, static = self._setup(atoms)
        want_forces = "forces" in props
        want_stress = "stress" in props and resolved == "analytic"

        result: dict[str, Any] | None = None
        if self._compiles and resolved == "analytic":
            want = tuple(p for p in ("forces", "stress") if p in props)
            result = self._jit_analytic(arrays, static, want)
        if result is None:
            result = self._analytic(
                arrays,
                static,
                want_forces=want_forces and resolved != "autodiff",
                want_stress=want_stress,
            )

        if resolved == "autodiff":
            positions, cell = arrays.positions, arrays.cell
            relaxed = self.charge_response == "relaxed"
            fixed = None if relaxed else ad.stop_gradient(result["charges"])
            energy_fn = self._energy_fn(arrays, static, fixed)
            if want_forces:
                energy, gradient = ad.value_and_grad(
                    lambda p: energy_fn(p, cell)
                )(positions)
                result["energy"] = energy
                result["forces"] = -gradient
            if "stress" in props:
                result["stress"] = stress_autodiff(
                    energy_fn,
                    positions,
                    cell,
                    float(atoms.get_volume()),
                    self.backend,
                )
        elif resolved == "finite-difference" and "stress" in props:
            result["stress"] = stress_finite_difference(
                lambda moved: self.energy(moved, method="analytic"), atoms
            )

        converted: dict[str, Any] = {
            "energy": float(to_numpy(result["energy"]))
        }
        for name in ("forces", "stress", "charges"):
            if name in props:
                converted[name] = np.asarray(to_numpy(result[name]))
        return converted

    def charges(self, atoms: Atoms) -> np.ndarray:
        """Return the equilibrium charges in units of the elementary charge."""
        arrays, static = self._setup(atoms)
        return np.asarray(to_numpy(self._analytic(arrays, static)["charges"]))
