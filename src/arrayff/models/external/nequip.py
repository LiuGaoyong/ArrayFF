"""NequIP external potential adapter (optional ``nequip`` dependency).

Provides:

* :class:`NequIP`: inference and ASE integration (works with
  :class:`~arrayff.interfaces.ase.ArrayFFCalculator` and
  :class:`~arrayff.models.composite.CompositePotential`).
* :class:`NequIPTorch`: trainable ``torch.nn.Module`` wrapper compatible with
  :class:`~arrayff.interfaces.torch.TorchModel` and :mod:`arrayff.train`
  (supports both training from scratch and fine-tuning).

``nequip`` is never imported at module load time; install it with
``pip install arrayff[nequip]``.  Passing an already-constructed PyTorch
``nn.Module`` that follows the NequIP ``AtomicDataDict`` contract works even
without the ``nequip`` package installed.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from ase.stress import voigt_6_to_full_3x3_stress

from arrayff.core.exceptions import ScopeError
from arrayff.core.optional import require
from arrayff.data import resolve_potential
from arrayff.models.base import Capabilities
from arrayff.models.external.base import ExternalPotential
from arrayff.neighbors._table import NeighborEdgeList
from arrayff.neighbors.cache import NeighborCache
from arrayff.neighbors.container import Neighbors

__all__ = ["NequIP", "NequIPTorch", "atoms_to_atomic_data"]

#: Standard NequIP ``AtomicDataDict`` field keys.
POSITIONS_KEY = "pos"
EDGE_INDEX_KEY = "edge_index"
EDGE_CELL_SHIFT_KEY = "edge_cell_shift"
CELL_KEY = "cell"
PBC_KEY = "pbc"
ATOM_TYPE_KEY = "atom_types"
BATCH_KEY = "batch"
NUM_ATOMS_KEY = "num_atoms"
TOTAL_ENERGY_KEY = "total_energy"
PER_ATOM_ENERGY_KEY = "atomic_energy"
FORCE_KEY = "forces"
STRESS_KEY = "stress"
VIRIAL_KEY = "virial"
DISPLACEMENT_KEY = "displacement"


def _normalize_type_map(
    *,
    species: Sequence[int | str] | None = None,
    type_names: Sequence[str] | None = None,
    chemical_symbol_to_type: Mapping[str, int] | None = None,
) -> dict[int, int]:
    """Build ``{atomic_number: atom_type_index}`` mapping."""
    if chemical_symbol_to_type is not None:
        return {
            int(atomic_numbers[sym]): int(idx)
            for sym, idx in chemical_symbol_to_type.items()
        }
    if type_names is not None:
        return {
            int(atomic_numbers[str(sym)]): idx
            for idx, sym in enumerate(type_names)
        }
    if species is not None:
        resolved: list[int] = []
        for item in species:
            z = (
                int(atomic_numbers[item])
                if isinstance(item, str)
                else int(item)
            )
            if z not in resolved:
                resolved.append(z)
        return {z: idx for idx, z in enumerate(sorted(resolved))}
    return {}


def _type_indices(numbers: np.ndarray, type_map: dict[int, int]) -> np.ndarray:
    if not type_map:
        unique = sorted({int(z) for z in numbers})
        local = {z: i for i, z in enumerate(unique)}
        return np.array([local[int(z)] for z in numbers], dtype=np.int64)
    missing = [int(z) for z in numbers if int(z) not in type_map]
    if missing:
        raise KeyError(
            f"Atomic numbers {sorted(set(missing))} not in NequIP type map "
            f"{sorted(type_map)}"
        )
    return np.array([type_map[int(z)] for z in numbers], dtype=np.int64)


def atoms_to_atomic_data(
    structures: Sequence[Atoms],
    *,
    r_max: float,
    type_map: dict[int, int],
    dtype: Any,
    device: Any,
    builder: str = "auto",
    cache: NeighborCache | None = None,
    requires_grad_pos: bool = False,
    with_displacement: bool = False,
) -> tuple[dict[str, Any], Any, Any]:
    """Convert ``ase.Atoms`` into a batched NequIP ``AtomicDataDict``.

    Returns ``(data, pos_leaf, displacement_leaf)``.
    """
    torch = require("torch", extra="torch")
    if not structures:
        raise ValueError("NequIP requires at least one structure")

    pos_list: list[np.ndarray] = []
    type_list: list[np.ndarray] = []
    batch_list: list[np.ndarray] = []
    cell_list: list[np.ndarray] = []
    pbc_list: list[np.ndarray] = []
    senders_list: list[np.ndarray] = []
    receivers_list: list[np.ndarray] = []
    shifts_list: list[np.ndarray] = []
    counts: list[int] = []

    offset = 0
    for graph_idx, atoms in enumerate(structures):
        n = len(atoms)
        counts.append(n)
        pos_list.append(np.asarray(atoms.positions, dtype=np.float64))
        type_list.append(_type_indices(atoms.numbers, type_map))
        batch_list.append(np.full(n, graph_idx, dtype=np.int64))
        cell_list.append(np.asarray(atoms.cell.array, dtype=np.float64))
        pbc_list.append(np.asarray(atoms.pbc, dtype=bool))

        if cache is not None:
            nbrs = cache.get(
                atoms,
                float(r_max),
                lambda radius, a=atoms: Neighbors(
                    pairs=NeighborEdgeList.from_ase(
                        a, radius, backend="numpy", builder=builder
                    )
                ),
                ("nequip", builder),
            )
            pairs = nbrs.pairs
        else:
            pairs = NeighborEdgeList.from_ase(
                atoms, float(r_max), backend="numpy", builder=builder
            )
        src_local = np.asarray(pairs.source, dtype=np.int64)
        tgt_local = np.asarray(pairs.target, dtype=np.int64)
        shifts = np.asarray(pairs.shift, dtype=np.float64)
        if cache is not None and cache.skin > 0.0 and src_local.size > 0:
            pos_np = pos_list[-1]
            cell_np = cell_list[-1]
            vec = pos_np[tgt_local] - pos_np[src_local] + shifts @ cell_np
            keep = np.linalg.norm(vec, axis=1) <= float(r_max)
            src_local = src_local[keep]
            tgt_local = tgt_local[keep]
            shifts = shifts[keep]
        senders = src_local + offset
        receivers = tgt_local + offset
        senders_list.append(senders)
        receivers_list.append(receivers)
        shifts_list.append(shifts)
        offset += n

    pos = torch.as_tensor(
        np.concatenate(pos_list, axis=0), dtype=dtype, device=device
    )
    if requires_grad_pos:
        pos = pos.detach().clone().requires_grad_(True)
    atom_types = torch.as_tensor(
        np.concatenate(type_list, axis=0), dtype=torch.long, device=device
    )
    batch = torch.as_tensor(
        np.concatenate(batch_list, axis=0), dtype=torch.long, device=device
    )
    cell = torch.as_tensor(
        np.stack(cell_list, axis=0), dtype=dtype, device=device
    )
    pbc = torch.as_tensor(
        np.stack(pbc_list, axis=0), dtype=torch.bool, device=device
    )
    num_atoms = torch.as_tensor(counts, dtype=torch.long, device=device)

    if senders_list and any(s.size > 0 for s in senders_list):
        edge_index = torch.as_tensor(
            np.stack(
                [
                    np.concatenate(senders_list, axis=0),
                    np.concatenate(receivers_list, axis=0),
                ],
                axis=0,
            ),
            dtype=torch.long,
            device=device,
        )
        edge_shifts = torch.as_tensor(
            np.concatenate(shifts_list, axis=0), dtype=dtype, device=device
        )
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_shifts = torch.zeros((0, 3), dtype=dtype, device=device)

    displacement = None
    pos_in = pos
    cell_in = cell
    if with_displacement:
        displacement = torch.zeros(
            (len(structures), 3, 3),
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        sym = 0.5 * (displacement + displacement.transpose(-1, -2))
        pos_in = pos + torch.einsum("ni,nij->nj", pos, sym[batch])
        cell_in = cell + torch.bmm(cell, sym)

    data: dict[str, Any] = {
        POSITIONS_KEY: pos_in,
        EDGE_INDEX_KEY: edge_index,
        EDGE_CELL_SHIFT_KEY: edge_shifts,
        CELL_KEY: cell_in,
        PBC_KEY: pbc,
        ATOM_TYPE_KEY: atom_types,
        BATCH_KEY: batch,
        NUM_ATOMS_KEY: num_atoms,
    }
    if displacement is not None:
        data[DISPLACEMENT_KEY] = displacement
    return data, pos, displacement


def _dtype_name(dtype: Any) -> str:
    text = str(dtype)
    if "float32" in text:
        return "float32"
    return "float64"


def _build_nequip_from_config(
    cfg: Mapping[str, Any],
    *,
    species: Sequence[int | str] | None,
    r_max: float | None,
    dtype: Any = None,
) -> tuple[Any, float, dict[int, int]]:
    """Build a NequIP ``nn.Module`` from a config mapping (0.7+ and 0.6)."""
    params = dict(cfg)
    if r_max is not None and "r_max" not in params:
        params["r_max"] = float(r_max)
    type_names = params.get("type_names") or params.get("chemical_symbols")
    if type_names is None and species:
        type_names = [
            s if isinstance(s, str) else chemical_symbols[int(s)]
            for s in species
        ]
    cutoff = float(params.get("r_max", r_max or 5.0))
    type_map = _normalize_type_map(type_names=type_names, species=species)

    import nequip.model as nq_model  # type: ignore[import-not-found]

    if hasattr(nq_model, "NequIPGNNModel"):
        from nequip.utils.global_state import (  # type: ignore[import-not-found]
            global_state_initialized,
            set_global_state,
        )

        if not global_state_initialized():
            set_global_state(allow_tf32=False)

        kwargs = dict(params)
        kwargs.pop("chemical_symbols", None)
        if type_names is not None:
            kwargs["type_names"] = list(type_names)
        kwargs.setdefault("r_max", cutoff)
        kwargs.setdefault("seed", 0)
        kwargs.setdefault("model_dtype", _dtype_name(dtype))
        kwargs.setdefault("avg_num_neighbors", 12.0)
        kwargs.setdefault("per_type_energy_scales", 1.0)
        kwargs.setdefault("per_type_energy_shifts", 0.0)
        net = nq_model.NequIPGNNModel(**kwargs)
        return net, cutoff, type_map

    if type_names is not None and "chemical_symbols" not in params:
        params["chemical_symbols"] = list(type_names)
    nq_mod: Any = nq_model
    net = nq_mod.model_from_config(params)
    return net, cutoff, type_map


def _load_nequip_artifact(
    source: str | pathlib.Path | Mapping[str, Any],
    *,
    device: Any,
    species: Sequence[int | str] | None,
    r_max: float | None,
    dtype: Any = None,
) -> tuple[Any, Any, float, dict[int, int]]:
    """Load a NequIP model or calculator from a path or config dict.

    Returns ``(nn_module_or_None, ase_calculator_or_None, r_max, type_map)``.
    """
    torch = require("torch", extra="torch")
    nequip = require("nequip", extra="nequip")
    del nequip

    if isinstance(source, Mapping):
        net, cutoff, type_map = _build_nequip_from_config(
            source, species=species, r_max=r_max, dtype=dtype
        )
        return net, None, cutoff, type_map

    resolved = resolve_potential(source, "nequip")
    suffix = resolved.suffix.lower()
    if suffix in (".yaml", ".yml"):
        yaml = require("yaml", extra="yaml")
        cfg = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
        return _load_nequip_artifact(
            cfg, device=device, species=species, r_max=r_max, dtype=dtype
        )

    # Try NequIP ASE calculator loaders (0.7+/0.19+ integrations.ase, 0.6 ase)
    dev_str = "cpu" if device is None else str(device)
    try:
        try:
            from nequip.integrations.ase import (  # type: ignore[import-not-found]
                NequIPCalculator,
            )
        except ImportError:
            from nequip.ase import (  # type: ignore[import-not-found]
                NequIPCalculator,
            )

        if hasattr(NequIPCalculator, "from_compiled_model"):
            try:
                calc = NequIPCalculator.from_compiled_model(
                    compile_path=str(resolved),
                    device=dev_str,
                    chemical_species_to_atom_type_map=True,
                )
            except TypeError:
                calc = NequIPCalculator.from_compiled_model(
                    compile_path=str(resolved), device=dev_str
                )
            cutoff = float(
                getattr(calc, "r_max", None)
                or (r_max if r_max is not None else 5.0)
            )
            return None, calc, cutoff, _normalize_type_map(species=species)
        if hasattr(NequIPCalculator, "from_deployed_model"):
            calc_cls: Any = NequIPCalculator
            calc = calc_cls.from_deployed_model(
                model_path=str(resolved), device=dev_str
            )
            cutoff = float(
                getattr(calc, "r_max", None)
                or (r_max if r_max is not None else 5.0)
            )
            return None, calc, cutoff, _normalize_type_map(species=species)
    except Exception:
        pass

    # Fallback: TorchScript / PyTorch checkpoint holding a module
    loaded = torch.jit.load(str(resolved), map_location=dev_str)
    cutoff = float(r_max if r_max is not None else 5.0)
    return loaded, None, cutoff, _normalize_type_map(species=species)


class NequIP(ExternalPotential):
    """NequIP external potential for inference and ASE integration.

    Parameters
    ----------
    model:
        A PyTorch ``nn.Module`` accepting a NequIP ``AtomicDataDict``, a
        NequIP config mapping/YAML path, or a compiled/deployed NequIP model
        file (searched locally first, then under ``arrayff/data/nequip/``).
    r_max:
        Radial cutoff in Angstrom (inferred from ``model`` when available).
    species, type_names, chemical_symbol_to_type:
        Mapping between chemical species and NequIP ``atom_types`` indices.
    """

    name = "nequip"
    data_subdir: ClassVar[str] = "nequip"
    capabilities = Capabilities(
        analytic_forces=True,
        analytic_stress=True,
        per_atom_energy=True,
        batched=True,
    )

    def __init__(
        self,
        model: str | pathlib.Path | Mapping[str, Any] | Any,
        *,
        r_max: float | None = None,
        species: Sequence[int | str] | None = None,
        type_names: Sequence[str] | None = None,
        chemical_symbol_to_type: Mapping[str, int] | None = None,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        builder: str = "auto",
        skin: float = 0.0,
        method: str = "auto",
    ) -> None:
        torch = require("torch", extra="torch")
        super().__init__(
            backend=backend,
            dtype=dtype,
            device=device,
            method=method,
        )
        self.builder = builder
        self.skin = float(skin)
        self._neighbors = NeighborCache(self.skin)
        self._ase_calc: Any = None
        self._module: Any = None
        self._has_builtin_forces: bool | None = None
        self._has_builtin_stress: bool | None = None

        explicit_map = _normalize_type_map(
            species=species,
            type_names=type_names,
            chemical_symbol_to_type=chemical_symbol_to_type,
        )
        if isinstance(model, torch.nn.Module):
            self._module = model
            inferred_cut = getattr(model, "r_max", None)
            self.r_max = float(
                r_max
                if r_max is not None
                else (inferred_cut if inferred_cut is not None else 5.0)
            )
            if explicit_map:
                self.type_map = explicit_map
            else:
                inferred_tn = getattr(model, "type_names", None)
                self.type_map = (
                    _normalize_type_map(type_names=inferred_tn)
                    if inferred_tn is not None
                    else {}
                )
        else:
            net, calc, inferred_cut, inferred_map = _load_nequip_artifact(
                model,
                device=device,
                species=species,
                r_max=r_max,
                dtype=dtype,
            )
            self._module = net
            self._ase_calc = calc
            self.r_max = float(r_max if r_max is not None else inferred_cut)
            self.type_map = explicit_map or inferred_map

        if isinstance(dtype, torch.dtype):
            self._torch_dtype = dtype
        elif dtype is not None:
            name = getattr(dtype, "__name__", str(dtype))
            self._torch_dtype = getattr(torch, name, torch.float64)
        else:
            self._torch_dtype = torch.float64
        self._torch_device = (
            torch.device("cpu") if device is None else torch.device(device)
        )
        if self._module is not None:
            self._module = self._module.to(
                device=self._torch_device, dtype=self._torch_dtype
            )

    def clear_cache(self) -> None:
        self._neighbors.clear()

    def _run_module(
        self,
        structures: Sequence[Atoms],
        *,
        forces: bool,
        stress: bool,
        create_graph: bool,
    ) -> dict[str, Any]:
        torch = require("torch", extra="torch")
        assert self._module is not None
        if stress and any(a.cell.rank != 3 for a in structures):
            raise ValueError("stress requires a fully periodic cell")
        # NequIP's GraphModel (StressForceOutput / ForceOutput / GradientOutput)
        # computes forces (and optionally stress) internally; avoid wrapping a
        # second displacement when the module already provides it, falling back
        # cleanly when a ForceOutput/GradientOutput module has no built-in
        # stress/virial head.
        inner = getattr(self._module, "model", None)
        mod_names = {
            type(self._module).__name__,
            type(inner).__name__ if inner is not None else "",
        }
        all_mods_fn: Any = getattr(self._module, "modules", None)
        if all_mods_fn is not None:
            for sub in all_mods_fn():
                mod_names.add(type(sub).__name__)
        has_builtin_derivs = hasattr(self._module, "type_names") and (
            inner is not None
            or bool(
                mod_names
                & {
                    "GraphModel",
                    "ForceOutput",
                    "GradientOutput",
                    "StressForceOutput",
                    "RecursiveScriptModule",
                }
            )
        )
        builtin_f = (
            has_builtin_derivs
            if self._has_builtin_forces is None
            else self._has_builtin_forces
        )
        if self._has_builtin_stress is not None:
            builtin_s = self._has_builtin_stress
        elif (
            bool(mod_names & {"ForceOutput", "GradientOutput"})
            and "StressForceOutput" not in mod_names
        ):
            builtin_s = False
        else:
            builtin_s = has_builtin_derivs

        def _invoke(
            req_pos: bool,
            with_disp: bool,
            *,
            retain_eval_grad: bool = False,
            retain_all_non_norm: bool = False,
        ):
            d, p, disp = atoms_to_atomic_data(
                structures,
                r_max=self.r_max,
                type_map=self.type_map,
                dtype=self._torch_dtype,
                device=self._torch_device,
                builder=self.builder,
                cache=self._neighbors,
                requires_grad_pos=req_pos,
                with_displacement=with_disp,
            )
            saved_train: list[tuple[Any, bool]] = []
            if (retain_eval_grad or retain_all_non_norm) and (
                all_mods_fn is not None
            ):
                norm_drop = (
                    torch.nn.modules.batchnorm._BatchNorm,
                    torch.nn.modules.dropout._DropoutNd,
                )
                for sub in all_mods_fn():
                    if getattr(sub, "training", True):
                        continue
                    sname = type(sub).__name__
                    if retain_all_non_norm:
                        if not isinstance(sub, norm_drop):
                            saved_train.append((sub, False))
                            sub.training = True
                    elif sname in {"ForceOutput", "GradientOutput"}:
                        saved_train.append((sub, False))
                        sub.training = True
            try:
                return d, p, disp, self._module(d)
            finally:
                for sub, orig in saved_train:
                    sub.training = orig

        outer_grad = torch.is_grad_enabled()
        need_grad_ctx = (not outer_grad) and (
            forces or stress or has_builtin_derivs
        )
        ctx = torch.enable_grad() if need_grad_ctx else None
        if ctx is not None:
            ctx.__enter__()
        try:
            req_pos0 = (forces and not builtin_f) or (stress and not builtin_s)
            with_disp0 = stress and not builtin_s
            data, pos, displacement, out = _invoke(
                req_pos0,
                with_disp0,
                retain_eval_grad=with_disp0 and has_builtin_derivs,
            )
            need_f = forces and FORCE_KEY not in out
            need_s = (
                stress and STRESS_KEY not in out and VIRIAL_KEY not in out
            )
            if (need_f and not pos.requires_grad) or (
                need_s and displacement is None
            ):
                if need_f:
                    self._has_builtin_forces = False
                if need_s:
                    self._has_builtin_stress = False
                data, pos, displacement, out = _invoke(
                    need_f or need_s,
                    need_s,
                    retain_eval_grad=need_s and has_builtin_derivs,
                )
            if TOTAL_ENERGY_KEY in out:
                energy = out[TOTAL_ENERGY_KEY].reshape(len(structures))
            elif PER_ATOM_ENERGY_KEY in out:
                per_atom = out[PER_ATOM_ENERGY_KEY].reshape(-1)
                energy = torch.zeros(
                    len(structures),
                    dtype=per_atom.dtype,
                    device=per_atom.device,
                ).scatter_add(0, data[BATCH_KEY], per_atom)
            else:
                raise KeyError(
                    f"NequIP module output must contain {TOTAL_ENERGY_KEY!r} "
                    f"or {PER_ATOM_ENERGY_KEY!r}, got {sorted(out)}"
                )

            result: dict[str, Any] = {"energy": energy}
            if PER_ATOM_ENERGY_KEY in out:
                result["energies"] = out[PER_ATOM_ENERGY_KEY].reshape(-1)

            need_f = forces and FORCE_KEY not in out
            need_s = (
                stress and STRESS_KEY not in out and VIRIAL_KEY not in out
            )
            if forces and not need_f:
                f_out = out[FORCE_KEY]
                result["forces"] = (
                    f_out if (create_graph and outer_grad) else f_out.detach()
                )
            if stress and not need_s:
                if STRESS_KEY in out:
                    result["stress"] = out[STRESS_KEY].reshape(
                        len(structures), 3, 3
                    )
                else:
                    volumes = torch.abs(torch.linalg.det(data[CELL_KEY]))
                    result["stress"] = (
                        -out[VIRIAL_KEY].reshape(len(structures), 3, 3)
                        / volumes[:, None, None]
                    )

            if need_f or need_s:
                inputs = []
                if need_f:
                    inputs.append(pos)
                if need_s:
                    assert displacement is not None
                    inputs.append(displacement)
                eff_create = create_graph and outer_grad
                try:
                    raw_grads = list(
                        torch.autograd.grad(
                            energy.sum(),
                            inputs,
                            create_graph=eff_create,
                            retain_graph=eff_create,
                            allow_unused=True,
                        )
                    )
                except RuntimeError as exc:
                    msg = str(exc).lower()
                    if (
                        "saved tensors" not in msg
                        and "second time" not in msg
                    ):
                        raise
                    data, pos, displacement, out = _invoke(
                        need_f or need_s,
                        need_s,
                        retain_all_non_norm=True,
                    )
                    if TOTAL_ENERGY_KEY in out:
                        energy = out[TOTAL_ENERGY_KEY].reshape(len(structures))
                    else:
                        per_atom = out[PER_ATOM_ENERGY_KEY].reshape(-1)
                        energy = torch.zeros(
                            len(structures),
                            dtype=per_atom.dtype,
                            device=per_atom.device,
                        ).scatter_add(0, data[BATCH_KEY], per_atom)
                    result["energy"] = energy
                    if forces and not need_f and FORCE_KEY in out:
                        f_out = out[FORCE_KEY]
                        result["forces"] = (
                            f_out if eff_create else f_out.detach()
                        )
                    inputs = []
                    if need_f:
                        inputs.append(pos)
                    if need_s:
                        assert displacement is not None
                        inputs.append(displacement)
                    raw_grads = list(
                        torch.autograd.grad(
                            energy.sum(),
                            inputs,
                            create_graph=eff_create,
                            retain_graph=eff_create,
                            allow_unused=True,
                        )
                    )
                grads = [
                    torch.zeros_like(inp) if g is None else g
                    for inp, g in zip(inputs, raw_grads, strict=True)
                ]
                if need_f:
                    result["forces"] = -grads.pop(0)
                if need_s:
                    d_disp = grads.pop(0)
                    volumes = torch.abs(torch.linalg.det(data[CELL_KEY]))
                    result["stress"] = d_disp / volumes[:, None, None]
            if not outer_grad:
                result = {
                    k: v.detach() if isinstance(v, torch.Tensor) else v
                    for k, v in result.items()
                }
            return result
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        del method
        props = tuple(properties)
        if self._ase_calc is not None:
            work = atoms.copy()
            work.calc = None
            self._ase_calc.calculate(
                work, list(props), ["positions", "numbers", "cell", "pbc"]
            )
            raw = self._ase_calc.results
            out: dict[str, Any] = {}
            if "energy" in props:
                out["energy"] = float(raw["energy"])
            if "forces" in props:
                out["forces"] = np.asarray(raw["forces"], dtype=float)
            if "stress" in props:
                s = np.asarray(raw["stress"], dtype=float)
                out["stress"] = (
                    voigt_6_to_full_3x3_stress(s)
                    if s.size == 6
                    else s.reshape(3, 3)
                )
            if "energies" in props:
                if "energies" not in raw:
                    raise ScopeError(
                        "NequIP calculator did not provide per-atom 'energies'"
                    )
                out["energies"] = np.asarray(raw["energies"], dtype=float)
            return out

        torch = require("torch", extra="torch")
        has_builtin = hasattr(self._module, "type_names") and (
            hasattr(self._module, "model")
            or type(self._module).__name__ in {
                "GraphModel",
                "ForceOutput",
                "StressForceOutput",
                "RecursiveScriptModule",
            }
        )
        need_deriv = has_builtin or "forces" in props or "stress" in props
        ctx = torch.enable_grad() if need_deriv else torch.no_grad()
        with ctx:
            res = self._run_module(
                [atoms],
                forces="forces" in props,
                stress="stress" in props,
                create_graph=False,
            )
        converted: dict[str, Any] = {}
        if "energy" in props:
            converted["energy"] = float(res["energy"].detach().cpu().item())
        if "forces" in props:
            converted["forces"] = (
                res["forces"].detach().cpu().numpy().astype(float, copy=False)
            )
        if "stress" in props:
            converted["stress"] = (
                res["stress"][0]
                .detach()
                .cpu()
                .numpy()
                .astype(float, copy=False)
            )
        if "energies" in props:
            if "energies" not in res:
                raise ScopeError(
                    "NequIP module did not provide per-atom 'energies'"
                )
            converted["energies"] = (
                res["energies"].detach().cpu().numpy().astype(float, copy=False)
            )
        return converted


_NEQUIP_TORCH_CONCRETE: dict[type, type] = {}


class NequIPTorch(NequIP):
    """Trainable ``torch.nn.Module`` wrapper for NequIP models.

    Integrates with :class:`~arrayff.interfaces.torch.TorchModel` and
    :mod:`arrayff.train` for training from scratch or fine-tuning, both
    standalone (``"nequip"``) and in composites (``"nequip+qeq"``).
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        torch = require("torch", extra="torch")
        if not issubclass(cls, torch.nn.Module):
            concrete = _NEQUIP_TORCH_CONCRETE.get(cls)
            if concrete is None:
                # Dynamically create a concrete subclass mixing nn.Module only
                # when torch is available, keeping module import torch-free.
                concrete = type(
                    cls.__name__,
                    (cls, torch.nn.Module),
                    {"__module__": cls.__module__},
                )
                _NEQUIP_TORCH_CONCRETE[cls] = concrete
            return object.__new__(concrete)
        return object.__new__(cls)

    def __init__(
        self,
        model: str | pathlib.Path | Mapping[str, Any] | Any,
        *,
        r_max: float | None = None,
        species: Sequence[int | str] | None = None,
        type_names: Sequence[str] | None = None,
        chemical_symbol_to_type: Mapping[str, int] | None = None,
        builder: str = "auto",
        skin: float = 0.0,
        dtype: Any = None,
        device: Any = None,
    ) -> None:
        torch = require("torch", extra="torch")
        torch.nn.Module.__init__(self)  # type: ignore[arg-type]
        if dtype is None:
            dtype = torch.float64
        NequIP.__init__(
            self,
            model,
            r_max=r_max,
            species=species,
            type_names=type_names,
            chemical_symbol_to_type=chemical_symbol_to_type,
            backend="torch",
            dtype=dtype,
            device=device,
            builder=builder,
            skin=skin,
        )
        if self._module is None:
            raise TypeError(
                "NequIPTorch requires a trainable torch.nn.Module or NequIP "
                "config; compiled ASE-only artifacts cannot be trained directly"
            )
        self.net = self._module
        self.register_buffer(  # type: ignore[attr-defined]
            "_placement", torch.zeros(0, dtype=dtype), persistent=False
        )
        if device is not None:
            self.to(device)  # type: ignore[attr-defined]

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        torch = require("torch", extra="torch")
        module = torch.nn.Module._apply(self, fn, *args, **kwargs)  # type: ignore[arg-type]
        anchor = getattr(self, "_placement", None)
        if anchor is not None:
            self._torch_device = anchor.device
            self._torch_dtype = anchor.dtype
            self.device = anchor.device
            self.dtype = anchor.dtype
        return module

    def forward_batch(
        self,
        structures: Sequence[Atoms],
        *,
        forces: bool = True,
        stress: bool = False,
    ) -> dict[str, Any]:
        """Batched differentiable forward pass used by :class:`TorchModel`."""
        self._module = self.net
        return self._run_module(
            structures,
            forces=forces,
            stress=stress,
            create_graph=bool(getattr(self, "training", False)),
        )

    def forward(
        self,
        atoms: Atoms | Sequence[Atoms],
        *,
        forces: bool = False,
        stress: bool = False,
    ) -> Any:
        structures = [atoms] if isinstance(atoms, Atoms) else list(atoms)
        out = self.forward_batch(structures, forces=forces, stress=stress)
        if not forces and not stress:
            return (
                out["energy"].sum()
                if isinstance(atoms, Atoms)
                else out["energy"]
            )
        return out

    def as_potential(
        self,
        *,
        backend: str = "torch",
        dtype: Any = None,
        device: Any = None,
    ) -> NequIP:
        """Return a :class:`NequIP` potential sharing the current weights."""
        return NequIP(
            self.net,
            r_max=self.r_max,
            chemical_symbol_to_type={
                chemical_symbols[z]: idx for z, idx in self.type_map.items()
            },
            backend=backend,
            dtype=dtype or self._torch_dtype,
            device=device or self._torch_device,
            builder=self.builder,
            skin=self.skin,
        )
