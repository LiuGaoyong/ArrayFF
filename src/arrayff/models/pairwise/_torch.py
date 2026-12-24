"""Optional trainable torch wrappers for pairwise potentials."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from arrayff.models._torch import TorchPotential
from arrayff.models.pairwise.buck import Buckingham
from arrayff.models.pairwise.forms import PairForm, ZBL_A0, ZBL_EXP, ZBL_KE
from arrayff.models.pairwise.lj import (
    KIM_LJ_PARAMETERS,
    SIGMA_TO_R0,
    LennardJones,
)
from arrayff.models.pairwise.lj93 import LennardJones93
from arrayff.models.pairwise.mie import Mie
from arrayff.models.pairwise.morse import Morse
from arrayff.models.pairwise.params import PairParameters
from arrayff.models.pairwise.repulsion import PowerRepulsion
from arrayff.models.pairwise.zbl import ZBL

__all__ = [
    "BuckinghamTorch",
    "LJ93Torch",
    "LJTorch",
    "MieTorch",
    "MorseTorch",
    "PairwiseTorch",
    "PowerRepulsionTorch",
    "ZBLTorch",
]


class PairwiseTorch(TorchPotential):
    """Thin trainable base for a pairwise potential.

    Subclasses inherit this mixin *before* the potential class so
    :meth:`element_parameters` is the trainable one.  Parameters live in
    ``raw`` (log space), one vector per form parameter.
    """

    potential_cls: type
    potential_kwargs: ClassVar[dict[str, Any]] = {}
    # Set by ``potential_cls.__init__``; declared here because pyright
    # otherwise resolves it through ``nn.Module.__getattr__``.
    form: PairForm
    mixing: dict[str, str]

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        initial: dict[int, dict[str, float]],
        *,
        cutoff: float = 10.0,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        init: Any = self.potential_cls.__init__
        init(
            self,
            cutoff=cutoff,
            backend="torch",
            dtype=dtype,
            device=device,
            element_map=element_map,
            **self.potential_kwargs,
        )
        self.elements = sorted({int(z) for z in species})
        names = self.form.param_names
        missing = [
            (z, name)
            for z in self.elements
            for name in names
            if name not in initial.get(z, {})
        ]
        if missing:
            raise KeyError(f"Missing initial parameters: {missing}")
        nonpos = [
            (z, name, initial[z][name])
            for z in self.elements
            for name in names
            if float(initial[z][name]) <= 0.0
        ]
        if nonpos:
            raise ValueError(
                f"{type(self).__name__} initial parameters must be positive, "
                f"got {nonpos}"
            )
        self.raw = nn.ParameterDict(
            {
                name: nn.Parameter(
                    torch.log(
                        torch.as_tensor(
                            [initial[z][name] for z in self.elements],
                            dtype=dtype,
                        )
                    )
                )
                for name in names
            }
        )
        self._init_placement(dtype, device)

    def parameters_for_pairs(self) -> PairParameters:
        return PairParameters(
            elements=np.asarray(self.elements, dtype=np.int64),
            values={name: torch.exp(value) for name, value in self.raw.items()},
            mixing=self.mixing,
            cutoff=None,
        )

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        return self._params(elements)

    def _check(self, elements: np.ndarray) -> None:
        found = [int(z) for z in elements]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"{type(self).__name__} was built for elements "
                f"{self.elements}, got {found}"
            )

    def _params(self, elements: np.ndarray) -> PairParameters:
        mapped = self._map_elements(elements)  # type: ignore[attr-defined]
        self._check(mapped)
        index = [self.elements.index(int(z)) for z in mapped]
        full = self.parameters_for_pairs()
        return PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={k: v[index] for k, v in full.values.items()},
            mixing=full.mixing,
            cutoff=None,
        )

    def as_potential(self, **kwargs: Any) -> Any:
        """The trained model as a plain potential (NumPy by default).

        ``kwargs`` (``backend``, ``dtype``, ...) go to the potential class.
        """
        values = {
            name: {
                z: float(v)
                for z, v in zip(
                    self.elements, torch.exp(raw).tolist(), strict=True
                )
            }
            for name, raw in self.raw.items()
        }
        options = dict(self.potential_kwargs)
        options.update(values)
        options.setdefault(
            "element_map", getattr(self, "_element_map", None)
        )
        options.update(kwargs)
        return self.potential_cls(
            **options,
            cutoff=self.cutoff,
            shift=self.shift,
            smooth=self.smooth,
        )


class MorseTorch(PairwiseTorch, Morse):
    """Trainable Morse potential."""

    potential_cls = Morse
    potential_kwargs: ClassVar[dict[str, Any]] = {
        "r0": 1.0,
        "depth": 1.0,
        "a": 1.0,
    }


class LJ93Torch(PairwiseTorch, LennardJones93):
    """Trainable Lennard-Jones 9-3 potential."""

    potential_cls = LennardJones93
    potential_kwargs: ClassVar[dict[str, Any]] = {"r0": 1.0, "depth": 1.0}


class MieTorch(PairwiseTorch, Mie):
    """Trainable generalized Mie (m, n) potential."""

    potential_cls = Mie
    potential_kwargs: ClassVar[dict[str, Any]] = {"r0": 1.0, "depth": 1.0}

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        initial: dict[int, dict[str, float]],
        *,
        m: float = 12.0,
        n: float = 6.0,
        cutoff: float = 10.0,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        self.potential_kwargs = {"r0": 1.0, "depth": 1.0, "m": m, "n": n}
        super().__init__(
            species,
            initial,
            cutoff=cutoff,
            element_map=element_map,
            dtype=dtype,
            device=device,
        )


class PowerRepulsionTorch(PairwiseTorch, PowerRepulsion):
    """Trainable pure inverse-power repulsion potential."""

    potential_cls = PowerRepulsion
    potential_kwargs: ClassVar[dict[str, Any]] = {"r0": 1.0, "strength": 0.1}

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        initial: dict[int, dict[str, float]],
        *,
        n: float = 3.0,
        cutoff: float = 6.0,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        self.potential_kwargs = {"r0": 1.0, "strength": 0.1, "n": n}
        super().__init__(
            species,
            initial,
            cutoff=cutoff,
            element_map=element_map,
            dtype=dtype,
            device=device,
        )


class LJTorch(LennardJones, TorchPotential):
    """Lennard-Jones with trainable per element ``epsilon``/``sigma``.

    Parameters are stored in log space so an optimizer can never drive them
    negative; the initial values reproduce the OpenKIM universal model.
    """

    cutoff_table: torch.Tensor

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        *,
        max_neighbors: int | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        LennardJones.__init__(
            self,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            element_map=element_map,
        )
        self.elements = sorted({int(z) for z in species})
        epsilon = np.array([KIM_LJ_PARAMETERS[z][1] for z in self.elements])
        sigma = np.array([KIM_LJ_PARAMETERS[z][2] for z in self.elements])
        cutoff = np.array([KIM_LJ_PARAMETERS[z][0] for z in self.elements])
        self.raw_epsilon = nn.Parameter(
            torch.log(torch.as_tensor(epsilon, dtype=dtype))
        )
        self.raw_sigma = nn.Parameter(
            torch.log(torch.as_tensor(sigma, dtype=dtype))
        )
        self.register_buffer(
            "cutoff_table", torch.as_tensor(cutoff, dtype=dtype)
        )
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        found = [int(z) for z in self._map_elements(elements)]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"LJTorch was built for elements {self.elements}, got {found}"
            )
        index = [self.elements.index(z) for z in found]
        return PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                "r0": SIGMA_TO_R0 * torch.exp(self.raw_sigma)[index],
                "depth": torch.exp(self.raw_epsilon)[index],
            },
            mixing=self.mixing,
            cutoff=self.cutoff_table[index],
        )

    def as_potential(
        self,
        *,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> LennardJones:
        """Plain :class:`LennardJones` holding the current trained values."""
        eps = torch.exp(self.raw_epsilon).detach().cpu().tolist()
        sig = torch.exp(self.raw_sigma).detach().cpu().tolist()
        cuts = self.cutoff_table.detach().cpu().tolist()
        return LennardJones(
            sigma=dict(zip(self.elements, sig, strict=True)),
            epsilon=dict(zip(self.elements, eps, strict=True)),
            cutoff=dict(zip(self.elements, cuts, strict=True)),
            shift=self.shift,
            smooth=self.smooth,
            backend=backend,
            dtype=dtype,
            device=device,
            max_neighbors=self.max_neighbors,
            builder=self.builder,
            skin=self.skin,
            layout=self.layout,
            element_map=self._element_map,
            **kwargs,
        )


class BuckinghamTorch(PairwiseTorch, Buckingham):
    """Trainable Buckingham potential (per-element log-parametrised)."""

    potential_cls = Buckingham
    potential_kwargs: ClassVar[dict[str, Any]] = {
        "A": 1000.0,
        "rho": 0.3,
        "C": 10.0,
    }


class ZBLTorch(ZBL, TorchPotential):
    """ZBL potential with trainable per-element effective nuclear charges."""

    def __init__(
        self,
        species: list[int] | tuple[int, ...],
        *,
        inner: float = 1.0,
        cutoff: float = 2.0,
        z: dict[int, float] | None = None,
        ke: float = ZBL_KE,
        max_neighbors: int | None = None,
        element_map: Mapping[int | str, int | str] | None = None,
        dtype: torch.dtype = torch.float64,
        device: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        ZBL.__init__(
            self,
            inner=inner,
            cutoff=cutoff,
            z=z,
            ke=ke,
            backend="torch",
            dtype=dtype,
            max_neighbors=max_neighbors,
            element_map=element_map,
        )
        self.elements = sorted({int(el) for el in species})
        init_z = np.array(
            [
                float(z[el]) if (z is not None and el in z) else float(el)
                for el in self.elements
            ],
            dtype=float,
        )
        self.raw_z = nn.Parameter(
            torch.log(torch.as_tensor(init_z, dtype=dtype))
        )
        self._init_placement(dtype, device)

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        found = [int(el) for el in self._map_elements(elements)]
        if not set(found) <= set(self.elements):
            raise ValueError(
                f"ZBLTorch was built for elements {self.elements}, got {found}"
            )
        index = [self.elements.index(el) for el in found]
        charges = torch.exp(self.raw_z)[index]
        pref = self.ke * charges[:, None] * charges[None, :]
        z_pow = charges**ZBL_EXP
        inv_a = (z_pow[:, None] + z_pow[None, :]) / ZBL_A0
        return PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={"pref": pref, "inv_a": inv_a},
            mixing={},
            cutoff=None,
        )

    def as_potential(self, **kwargs: Any) -> ZBL:
        z_map = {
            el: float(val)
            for el, val in zip(
                self.elements,
                torch.exp(self.raw_z).detach().tolist(),
                strict=True,
            )
        }
        options: dict[str, Any] = {"element_map": self._element_map}
        options.update(kwargs)
        return ZBL(
            inner=self.inner,
            cutoff=self.cutoff,
            z=z_map,
            ke=self.ke,
            **options,
        )
