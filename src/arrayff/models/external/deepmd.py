"""DeePMD-kit / DPA-2/3/4 external potential adapter.

Provides:

* :class:`DeepMD`: inference and ASE integration (supports DPA-2/3/4,
  multi-task ``head``, ``fparam`` / ``aparam`` such as OMol25 charge/spin,
  per-atom energies, and composites such as ``deepmd+d3`` / ``deepmd+qeq``).
* :class:`DeepMDTorch`: trainable ``torch.nn.Module`` wrapper compatible with
  :class:`~arrayff.interfaces.torch.TorchModel` and :mod:`arrayff.train`
  (supports fine-tuning from ``.pt`` checkpoints, ``head`` selection,
  optional descriptor freezing, and composite training).

Neither ``torch`` nor ``deepmd`` is imported at module load time; install
with ``pip install arrayff[deepmd]``. Passing an already-constructed
``torch.nn.Module`` or ``DeepPot``-compatible object works without installing
``deepmd-kit``.
"""

from __future__ import annotations

import importlib.metadata
import json
import pathlib
import sys
import types
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols

from arrayff.core.exceptions import ScopeError
from arrayff.core.optional import is_available, require
from arrayff.data import resolve_potential
from arrayff.models.base import Capabilities
from arrayff.models.external.base import ExternalPotential

__all__ = ["DeepMD", "DeepMDTorch", "atoms_to_deepmd_inputs"]


def _normalize_type_map(
    *,
    species: Sequence[int | str] | None = None,
    type_map: Sequence[str | int] | None = None,
) -> list[str]:
    """Return ordered list of chemical symbols representing DeePMD type_map."""
    if type_map is not None:
        return [
            s if isinstance(s, str) else chemical_symbols[int(s)]
            for s in type_map
        ]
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
        return [chemical_symbols[z] for z in sorted(resolved)]
    return []


def _type_indices(numbers: np.ndarray, type_map: Sequence[str]) -> np.ndarray:
    if not type_map:
        unique = sorted({int(z) for z in numbers})
        local = {z: i for i, z in enumerate(unique)}
        return np.array([local[int(z)] for z in numbers], dtype=np.int64)
    lookup = {int(atomic_numbers[sym]): i for i, sym in enumerate(type_map)}
    missing = [int(z) for z in numbers if int(z) not in lookup]
    if missing:
        raise KeyError(
            f"Atomic numbers {sorted(set(missing))} not in DeePMD type_map "
            f"{list(type_map)}"
        )
    return np.array([lookup[int(z)] for z in numbers], dtype=np.int64)


def _extract_fparam(
    atoms: Atoms, default_fparam: Any
) -> np.ndarray | None:
    if "fparam" in atoms.info and atoms.info["fparam"] is not None:
        return np.asarray(atoms.info["fparam"], dtype=float).reshape(-1)
    if "charge" in atoms.info and "spin" in atoms.info:
        return np.array(
            [float(atoms.info["charge"]), float(atoms.info["spin"])],
            dtype=float,
        )
    if default_fparam is not None:
        return np.asarray(default_fparam, dtype=float).reshape(-1)
    return None


def _extract_aparam(
    atoms: Atoms, default_aparam: Any
) -> np.ndarray | None:
    if "aparam" in atoms.arrays and atoms.arrays["aparam"] is not None:
        return np.asarray(atoms.arrays["aparam"], dtype=float)
    if default_aparam is not None:
        return np.asarray(default_aparam, dtype=float)
    return None


def atoms_to_deepmd_inputs(
    structures: Sequence[Atoms],
    *,
    type_map: Sequence[str] = (),
    fparam: Any = None,
    aparam: Any = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Convert homogeneous ``ase.Atoms`` frames into DeePMD numpy tensors.

    Returns ``(coord, atype, box, fparam_arr, aparam_arr)`` with shapes:
    ``coord (B, N, 3)``, ``atype (B, N)``, ``box (B, 9) | None``,
    ``fparam (B, F) | None``, ``aparam (B, N, A) | None``.
    """
    frames = list(structures)
    if not frames:
        raise ValueError("DeepMD requires at least one structure")
    n_atoms = len(frames[0])
    if any(len(a) != n_atoms for a in frames):
        raise ValueError(
            "atoms_to_deepmd_inputs requires homogeneous atom counts"
        )
    periodic_flags = [a.cell.rank == 3 and bool(a.pbc.any()) for a in frames]
    if len(set(periodic_flags)) > 1:
        raise ValueError(
            "atoms_to_deepmd_inputs requires uniform periodicity per batch"
        )

    coords = np.stack(
        [np.asarray(a.positions, dtype=float) for a in frames], axis=0
    )
    atypes = np.stack(
        [_type_indices(a.numbers, type_map) for a in frames], axis=0
    )
    box: np.ndarray | None = None
    if periodic_flags[0]:
        box = np.stack(
            [np.asarray(a.cell.array, dtype=float).reshape(9) for a in frames],
            axis=0,
        )

    fparams_list = [_extract_fparam(a, fparam) for a in frames]
    fparam_arr: np.ndarray | None = None
    if any(fp is not None for fp in fparams_list):
        if any(fp is None for fp in fparams_list):
            raise ValueError("Mixed presence of fparam across frames in batch")
        fparam_arr = np.stack(
            [fp for fp in fparams_list if fp is not None], axis=0
        )

    aparams_list = [_extract_aparam(a, aparam) for a in frames]
    aparam_arr: np.ndarray | None = None
    if any(ap is not None for ap in aparams_list):
        if any(ap is None for ap in aparams_list):
            raise ValueError("Mixed presence of aparam across frames in batch")
        aparam_arr = np.stack(
            [ap for ap in aparams_list if ap is not None], axis=0
        )

    return coords, atypes, box, fparam_arr, aparam_arr


def _virial_to_stress_np(
    virial: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """Convert DeePMD virial ``(B, 3, 3)`` / ``(B, 9)`` to ASE stress."""
    v = np.asarray(virial, dtype=float).reshape(-1, 3, 3)
    vols = np.abs(np.linalg.det(cells.reshape(-1, 3, 3)))
    if np.any(vols <= 0.0):
        raise ValueError("stress requires a non-degenerate periodic cell")
    sym_v = 0.5 * (v + np.swapaxes(v, -1, -2))
    return -sym_v / vols[:, None, None]


def _is_deeppot_like(obj: Any) -> bool:
    if _is_torch_module(obj):
        return False
    return callable(getattr(obj, "eval", None)) and (
        callable(getattr(obj, "get_type_map", None))
        or hasattr(obj, "type_map")
    )


def _is_torch_module(obj: Any) -> bool:
    if not is_available("torch"):
        return False
    import torch

    return isinstance(obj, torch.nn.Module)


def _ensure_deepmd_pt_importable() -> None:
    """Fall back to pure-PyTorch ops when prebuilt C++ ops lack MPI/ABI."""
    if "deepmd.pt.cxx_op" in sys.modules:
        return
    try:
        import deepmd.pt.cxx_op  # type: ignore[import-not-found]  # noqa: F401
    except (
        importlib.metadata.PackageNotFoundError,
        OSError,
        RuntimeError,
    ):
        stub = types.ModuleType("deepmd.pt.cxx_op")
        stub.ENABLE_CUSTOMIZED_OP = False  # type: ignore[attr-defined]
        sys.modules["deepmd.pt.cxx_op"] = stub


def _load_deepmd_torch_module(
    source: str | pathlib.Path | Mapping[str, Any],
    *,
    head: str | None,
    device: Any,
    type_map: Sequence[str],
    freeze_descriptor: bool = False,
) -> tuple[Any, list[str]]:
    """Build a trainable ``deepmd.pt`` ``nn.Module`` from config or ``.pt``."""
    torch = require("torch", extra="torch")
    dev = torch.device("cpu") if device is None else torch.device(device)

    if isinstance(source, Mapping):
        require("deepmd", extra="deepmd")
        _ensure_deepmd_pt_importable()
        from deepmd.pt.model.model import (  # type: ignore[import-not-found]
            get_model,
        )

        cfg = dict(source)
        model_cfg = dict(cfg.get("model", cfg))
        if type_map and "type_map" not in model_cfg:
            model_cfg["type_map"] = list(type_map)
        net = get_model(model_cfg).to(dev)
        tmap = list(model_cfg.get("type_map", type_map))
    else:
        path = pathlib.Path(source)
        if path.suffix.lower() == ".json":
            cfg = json.loads(path.read_text(encoding="utf-8"))
            return _load_deepmd_torch_module(
                cfg,
                head=head,
                device=device,
                type_map=type_map,
                freeze_descriptor=freeze_descriptor,
            )
        ckpt = torch.load(str(path), map_location=dev, weights_only=False)
        if isinstance(ckpt, torch.nn.Module):
            net = ckpt.to(dev)
            tmap = list(getattr(net, "type_map", type_map) or type_map)
        elif isinstance(ckpt, Mapping):
            require("deepmd", extra="deepmd")
            _ensure_deepmd_pt_importable()
            from deepmd.pt.model.model import (  # type: ignore[import-not-found]
                get_model,
            )

            model_def = ckpt.get("model_def_script")
            if model_def is None and "model" in ckpt and isinstance(
                ckpt["model"], Mapping
            ):
                model_def = ckpt["model"].get("model_def_script")
            if isinstance(model_def, str):
                model_def = json.loads(model_def)
            if not isinstance(model_def, Mapping):
                raise ValueError(
                    f"Checkpoint {path.name!r} does not contain a "
                    "model_def_script suitable for DeepMDTorch fine-tuning."
                )
            model_cfg = dict(model_def)
            remap_head: str | None = None
            if head is not None and "fitting_net_dict" in model_cfg:
                fittings = model_cfg["fitting_net_dict"]
                if head not in fittings:
                    raise KeyError(
                        f"Unknown DeePMD head {head!r}; available: "
                        f"{sorted(fittings)}"
                    )
                model_cfg["fitting_net"] = fittings[head]
                model_cfg.pop("fitting_net_dict", None)
                remap_head = str(head)
            net = get_model(model_cfg).to(dev)
            state = ckpt.get("model", ckpt.get("state_dict"))
            if isinstance(state, Mapping):
                # Strip optional 'Default.' / 'model.' prefixes safely and
                # remap multi-task head weights to single-head fitting_net.
                cleaned = {}
                head_token = (
                    f"fitting_net_dict.{remap_head}."
                    if remap_head is not None
                    else None
                )
                for k, v in state.items():
                    if not hasattr(v, "shape"):
                        continue
                    key = k
                    for pref in ("model.Default.", "Default.", "model."):
                        if key.startswith(pref):
                            key = key[len(pref) :]
                            break
                    if head_token is not None:
                        if head_token in key:
                            key = key.replace(head_token, "fitting_net.", 1)
                        elif "fitting_net_dict." in key:
                            continue
                    cleaned[key] = v
                net.load_state_dict(cleaned, strict=False)
            tmap = list(model_cfg.get("type_map", type_map))
        else:
            raise TypeError(
                f"Unsupported DeePMD checkpoint object in {path.name!r}: "
                f"{type(ckpt).__name__}"
            )

    if freeze_descriptor:
        desc = getattr(net, "descriptor", None)
        if desc is None and hasattr(net, "atomic_model"):
            desc = getattr(net.atomic_model, "descriptor", None)
        if desc is not None and hasattr(desc, "parameters"):
            for param in desc.parameters():
                param.requires_grad_(False)
    return net, tmap


class DeepMD(ExternalPotential):
    """DeePMD-kit / DPA-2/3/4 external potential for inference & ASE."""

    name = "deepmd"
    data_subdir: ClassVar[str] = "deepmd"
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
        head: str | None = None,
        species: Sequence[int | str] | None = None,
        type_map: Sequence[str | int] | None = None,
        fparam: Any = None,
        aparam: Any = None,
        backend: str = "numpy",
        dtype: Any = None,
        device: Any = None,
        method: str = "auto",
        version: str | None = None,
        download: bool = False,
        mirror: str = "auto",
        accept_noncommercial: bool = False,
        auto_batch_size: bool | int = True,
    ) -> None:
        super().__init__(
            backend=backend,
            dtype=dtype,
            device=device,
            method=method,
        )
        self.head = head
        self.fparam = fparam
        self.aparam = aparam
        self.auto_batch_size = auto_batch_size
        self._deeppot: Any = None
        self._module: Any = None
        self._torch_dtype: Any = None
        self._torch_device: Any = None

        explicit_ordering = _normalize_type_map(type_map=type_map)
        species_fallback = _normalize_type_map(species=species)
        init_map = explicit_ordering or species_fallback
        if _is_deeppot_like(model):
            self._deeppot = model
            inferred = (
                list(model.get_type_map())
                if callable(getattr(model, "get_type_map", None))
                else list(getattr(model, "type_map", ()))
            )
            self.type_map: list[str] = (
                explicit_ordering or inferred or species_fallback
            )
        elif _is_torch_module(model):
            self._module = model
            inferred = list(getattr(model, "type_map", ()) or ())
            self.type_map = (
                explicit_ordering or inferred or species_fallback
            )
        elif isinstance(model, Mapping):
            net, inferred = _load_deepmd_torch_module(
                model, head=head, device=device, type_map=init_map
            )
            self._module = net
            self.type_map = (
                explicit_ordering or inferred or species_fallback
            )
        else:
            resolved = resolve_potential(
                model,
                "deepmd",
                version=version,
                download=download,
                mirror=mirror,
                accept_noncommercial=accept_noncommercial,
            )
            if resolved.suffix.lower() == ".json":
                net, inferred = _load_deepmd_torch_module(
                    resolved, head=head, device=device, type_map=init_map
                )
                self._module = net
                self.type_map = (
                    explicit_ordering or inferred or species_fallback
                )
            else:
                require("deepmd", extra="deepmd")
                _ensure_deepmd_pt_importable()
                from deepmd.infer import (  # type: ignore[import-not-found]
                    DeepPot,
                )

                dp_kwargs: dict[str, Any] = {
                    "auto_batch_size": auto_batch_size
                }
                if head is not None:
                    dp_kwargs["head"] = head
                try:
                    self._deeppot = DeepPot(str(resolved), **dp_kwargs)
                except TypeError:
                    dp_kwargs.pop("auto_batch_size", None)
                    self._deeppot = DeepPot(str(resolved), **dp_kwargs)
                inferred = list(self._deeppot.get_type_map())
                self.type_map = (
                    explicit_ordering or inferred or species_fallback
                )

        if self._module is not None:
            torch = require("torch", extra="torch")
            if isinstance(dtype, torch.dtype):
                self._torch_dtype = dtype
            elif dtype is not None:
                name = getattr(dtype, "__name__", str(dtype))
                self._torch_dtype = getattr(torch, name, torch.float64)
            else:
                try:
                    self._torch_dtype = next(self._module.parameters()).dtype
                except StopIteration:
                    self._torch_dtype = torch.float64
            self._torch_device = (
                torch.device("cpu")
                if device is None
                else torch.device(device)
            )
            if dtype is not None:
                self._module = self._module.to(
                    device=self._torch_device, dtype=self._torch_dtype
                )
            else:
                self._module = self._module.to(device=self._torch_device)

    def clear_neighbor_cache(self) -> None:
        return None

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        del keep_compiled
        return None

    def _eval_deeppot_group(
        self,
        structures: Sequence[Atoms],
        *,
        want_energies: bool,
        want_stress: bool,
    ) -> dict[str, np.ndarray]:
        assert self._deeppot is not None
        coords, atypes, box, fp, ap = atoms_to_deepmd_inputs(
            structures,
            type_map=self.type_map,
            fparam=self.fparam,
            aparam=self.aparam,
        )
        n_frames = len(structures)
        # DeepPot expects atype as 1D (N,) when identical across frames or 2D.
        atype_arg = atypes[0] if n_frames == 1 else atypes
        kwargs: dict[str, Any] = {"atomic": want_energies}
        if fp is not None:
            kwargs["fparam"] = fp
        if ap is not None:
            kwargs["aparam"] = ap
        try:
            raw = self._deeppot.eval(coords, box, atype_arg, **kwargs)
        except TypeError:
            # Some DeepPot versions take 1D atype even for batched calls when
            # all frames share identical atom ordering.
            if n_frames > 1 and np.all(atypes == atypes[0]):
                raw = self._deeppot.eval(coords, box, atypes[0], **kwargs)
            else:
                raise
        energy = np.asarray(raw[0], dtype=float).reshape(n_frames)
        forces = np.asarray(raw[1], dtype=float).reshape(-1, 3)
        virial = np.asarray(raw[2], dtype=float).reshape(n_frames, 3, 3)
        out: dict[str, np.ndarray] = {
            "energy": energy,
            "forces": forces,
        }
        if want_stress:
            if box is None:
                raise ValueError("stress requires a fully periodic cell")
            out["stress"] = _virial_to_stress_np(virial, box)
        if want_energies:
            if len(raw) < 4 or raw[3] is None:
                raise ScopeError(
                    "DeepPot backend did not return per-atom energies"
                )
            out["energies"] = np.asarray(raw[3], dtype=float).reshape(-1)
        return out

    def _run_module_group(
        self,
        structures: Sequence[Atoms],
        *,
        forces: bool,
        stress: bool,
        energies: bool,
        create_graph: bool,
    ) -> dict[str, Any]:
        torch = require("torch", extra="torch")
        assert self._module is not None
        if stress and any(
            a.cell.rank != 3 or not bool(a.pbc.any()) for a in structures
        ):
            raise ValueError("stress requires a periodic 3D cell")
        coords_np, atypes_np, box_np, fp_np, ap_np = atoms_to_deepmd_inputs(
            structures,
            type_map=self.type_map,
            fparam=self.fparam,
            aparam=self.aparam,
        )
        n_frames, n_atoms = coords_np.shape[:2]
        dtype = self._torch_dtype
        device = self._torch_device

        outer_grad = torch.is_grad_enabled()
        need_grad_ctx = (not outer_grad) and (forces or stress)
        ctx = torch.enable_grad() if need_grad_ctx else None
        if ctx is not None:
            ctx.__enter__()
        try:
            coord_t = torch.as_tensor(coords_np, dtype=dtype, device=device)
            atype_t = torch.as_tensor(
                atypes_np, dtype=torch.long, device=device
            )
            box_t = (
                None
                if box_np is None
                else torch.as_tensor(box_np, dtype=dtype, device=device)
            )
            fp_t = (
                None
                if fp_np is None
                else torch.as_tensor(fp_np, dtype=dtype, device=device)
            )
            ap_t = (
                None
                if ap_np is None
                else torch.as_tensor(ap_np, dtype=dtype, device=device)
            )

            disp = None
            coord_in = coord_t
            box_in = box_t
            if forces or stress:
                coord_t = coord_t.detach().clone().requires_grad_(True)
                coord_in = coord_t
            if stress:
                assert box_t is not None
                disp = torch.zeros(
                    (n_frames, 3, 3),
                    dtype=dtype,
                    device=device,
                    requires_grad=True,
                )
                sym = 0.5 * (disp + disp.transpose(-1, -2))
                coord_in = coord_t + torch.einsum("bni,bij->bnj", coord_t, sym)
                box_3x3 = box_t.reshape(n_frames, 3, 3)
                box_in = (box_3x3 + torch.bmm(box_3x3, sym)).reshape(
                    n_frames, 9
                )

            call_kw: dict[str, Any] = {}
            if fp_t is not None:
                call_kw["fparam"] = fp_t
            if ap_t is not None:
                call_kw["aparam"] = ap_t
            if forces or stress:
                call_kw["do_atomic_virial"] = False
            try:
                raw_out = self._module(coord_in, atype_t, box_in, **call_kw)
            except TypeError:
                call_kw.pop("do_atomic_virial", None)
                raw_out = self._module(coord_in, atype_t, box_in, **call_kw)

            if not isinstance(raw_out, Mapping):
                raise TypeError(
                    "DeepMD torch module must return a mapping, got "
                    f"{type(raw_out).__name__}"
                )

            if "energy" in raw_out:
                energy_t = raw_out["energy"].reshape(n_frames)
            elif "atom_energy" in raw_out:
                energy_t = (
                    raw_out["atom_energy"].reshape(n_frames, n_atoms).sum(dim=1)
                )
            else:
                raise KeyError(
                    "DeepMD module output must contain 'energy' or "
                    f"'atom_energy', got {sorted(raw_out)}"
                )

            result: dict[str, Any] = {"energy": energy_t}
            if energies:
                if "atom_energy" not in raw_out:
                    raise ScopeError(
                        "DeepMD module did not provide 'atom_energy'"
                    )
                result["energies"] = raw_out["atom_energy"].reshape(-1)

            has_f = "force" in raw_out or "forces" in raw_out
            has_v = "virial" in raw_out or "stress" in raw_out
            eff_create = create_graph and outer_grad

            if forces and has_f:
                f_raw = raw_out.get("force", raw_out.get("forces"))
                f_t = f_raw.reshape(-1, 3)
                result["forces"] = f_t if eff_create else f_t.detach()

            if stress and has_v:
                assert box_t is not None
                if "stress" in raw_out:
                    s_t = raw_out["stress"].reshape(n_frames, 3, 3)
                else:
                    v_t = raw_out["virial"].reshape(n_frames, 3, 3)
                    sym_v = 0.5 * (v_t + v_t.transpose(-1, -2))
                    vols = torch.abs(
                        torch.linalg.det(box_t.reshape(n_frames, 3, 3))
                    )
                    s_t = -sym_v / vols[:, None, None]
                result["stress"] = s_t if eff_create else s_t.detach()

            need_f = forces and not has_f
            need_s = stress and not has_v
            if need_f or need_s:
                inputs = []
                if need_f:
                    inputs.append(coord_t)
                if need_s:
                    assert disp is not None
                    inputs.append(disp)
                raw_grads = list(
                    torch.autograd.grad(
                        energy_t.sum(),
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
                    result["forces"] = -grads.pop(0).reshape(-1, 3)
                if need_s:
                    assert box_t is not None
                    d_disp = grads.pop(0)
                    vols = torch.abs(
                        torch.linalg.det(box_t.reshape(n_frames, 3, 3))
                    )
                    result["stress"] = d_disp / vols[:, None, None]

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
        want_s = "stress" in props
        want_e = "energies" in props
        if want_s and (atoms.cell.rank != 3 or not bool(atoms.pbc.any())):
            raise ValueError("stress requires a periodic 3D cell")
        if self._deeppot is not None:
            raw = self._eval_deeppot_group(
                [atoms], want_energies=want_e, want_stress=want_s
            )
            out: dict[str, Any] = {}
            if "energy" in props:
                out["energy"] = float(raw["energy"][0])
            if "forces" in props:
                out["forces"] = raw["forces"]
            if want_s:
                out["stress"] = raw["stress"][0]
            if want_e:
                out["energies"] = raw["energies"]
            return out

        torch = require("torch", extra="torch")
        need_deriv = "forces" in props or want_s
        ctx = torch.enable_grad() if need_deriv else torch.no_grad()
        with ctx:
            res = self._run_module_group(
                [atoms],
                forces="forces" in props,
                stress=want_s,
                energies=want_e,
                create_graph=False,
            )
        converted: dict[str, Any] = {}
        if "energy" in props:
            converted["energy"] = float(res["energy"].detach().cpu().item())
        if "forces" in props:
            converted["forces"] = (
                res["forces"].detach().cpu().numpy().astype(float, copy=False)
            )
        if want_s:
            converted["stress"] = (
                res["stress"][0]
                .detach()
                .cpu()
                .numpy()
                .astype(float, copy=False)
            )
        if want_e:
            converted["energies"] = (
                res["energies"]
                .detach()
                .cpu()
                .numpy()
                .astype(float, copy=False)
            )
        return converted

    def evaluate_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate homogeneous or heterogeneous batches grouped by shape."""
        del method
        structures = list(atoms_list)
        if not structures:
            raise ValueError("DeepMD.evaluate_batch requires >= 1 structure")
        props = tuple(properties)
        want_f = "forces" in props
        want_s = "stress" in props
        want_ea = "energies" in props
        if want_s and any(
            a.cell.rank != 3 or not bool(a.pbc.any()) for a in structures
        ):
            raise ValueError("stress requires a periodic 3D cell")

        groups: dict[tuple[int, bool], list[int]] = {}
        for idx, atoms in enumerate(structures):
            key = (len(atoms), atoms.cell.rank == 3 and bool(atoms.pbc.any()))
            groups.setdefault(key, []).append(idx)

        n_frames = len(structures)
        energies_out = np.empty(n_frames, dtype=float)
        stress_out = (
            np.empty((n_frames, 3, 3), dtype=float) if want_s else None
        )
        forces_per: list[np.ndarray | None] = [None] * n_frames
        ea_per: list[np.ndarray | None] = [None] * n_frames

        for (n_atoms, _), idxs in groups.items():
            sub = [structures[i] for i in idxs]
            if self._deeppot is not None:
                res = self._eval_deeppot_group(
                    sub, want_energies=want_ea, want_stress=want_s
                )
                g_e = res["energy"]
                g_f = res["forces"].reshape(len(idxs), n_atoms, 3)
                g_s = res.get("stress")
                g_ea = (
                    res["energies"].reshape(len(idxs), n_atoms)
                    if want_ea
                    else None
                )
            else:
                torch = require("torch", extra="torch")
                ctx = (
                    torch.enable_grad()
                    if (want_f or want_s)
                    else torch.no_grad()
                )
                with ctx:
                    res_t = self._run_module_group(
                        sub,
                        forces=want_f,
                        stress=want_s,
                        energies=want_ea,
                        create_graph=False,
                    )
                g_e = (
                    res_t["energy"]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(len(idxs))
                    .astype(float, copy=False)
                )
                g_f = (
                    res_t["forces"]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(len(idxs), n_atoms, 3)
                    .astype(float, copy=False)
                    if want_f
                    else None
                )
                g_s = (
                    res_t["stress"]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(len(idxs), 3, 3)
                    .astype(float, copy=False)
                    if want_s
                    else None
                )
                g_ea = (
                    res_t["energies"]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(len(idxs), n_atoms)
                    .astype(float, copy=False)
                    if want_ea
                    else None
                )

            for loc, orig_i in enumerate(idxs):
                energies_out[orig_i] = float(g_e[loc])
                if want_f and g_f is not None:
                    forces_per[orig_i] = g_f[loc]
                if want_s and stress_out is not None and g_s is not None:
                    stress_out[orig_i] = g_s[loc]
                if want_ea and g_ea is not None:
                    ea_per[orig_i] = g_ea[loc]

        out: dict[str, np.ndarray] = {}
        if "energy" in props:
            out["energy"] = energies_out
        if want_f:
            out["forces"] = np.concatenate(
                [f for f in forces_per if f is not None], axis=0
            )
        if want_s and stress_out is not None:
            out["stress"] = stress_out
        if want_ea:
            out["energies"] = np.concatenate(
                [ea for ea in ea_per if ea is not None], axis=0
            )
        return out


_DEEPMD_TORCH_CONCRETE: dict[type, type] = {}


class DeepMDTorch(DeepMD):
    """Trainable ``torch.nn.Module`` wrapper for DeePMD / DPA-2/3/4 models."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        torch = require("torch", extra="torch")
        if not issubclass(cls, torch.nn.Module):
            concrete = _DEEPMD_TORCH_CONCRETE.get(cls)
            if concrete is None:
                concrete = type(
                    cls.__name__,
                    (cls, torch.nn.Module),
                    {"__module__": cls.__module__},
                )
                _DEEPMD_TORCH_CONCRETE[cls] = concrete
            return object.__new__(concrete)
        return object.__new__(cls)

    @property
    def _module(self) -> Any:
        return self._modules.get("net")  # type: ignore[attr-defined]

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_module":
            name = "net"
        super().__setattr__(name, value)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        legacy = prefix + "_module."
        target = prefix + "net."
        for key in [k for k in state_dict if k.startswith(legacy)]:
            val = state_dict.pop(key)
            state_dict.setdefault(target + key[len(legacy) :], val)
        super()._load_from_state_dict(  # type: ignore[misc]
            state_dict, prefix, *args, **kwargs
        )

    def __init__(
        self,
        model: str | pathlib.Path | Mapping[str, Any] | Any,
        *,
        head: str | None = None,
        species: Sequence[int | str] | None = None,
        type_map: Sequence[str | int] | None = None,
        fparam: Any = None,
        aparam: Any = None,
        freeze_descriptor: bool = False,
        dtype: Any = None,
        device: Any = None,
        version: str | None = None,
        download: bool = False,
        mirror: str = "auto",
        accept_noncommercial: bool = False,
    ) -> None:
        torch = require("torch", extra="torch")
        torch.nn.Module.__init__(self)  # type: ignore[arg-type]

        explicit_ordering = _normalize_type_map(type_map=type_map)
        species_fallback = _normalize_type_map(species=species)
        init_map = explicit_ordering or species_fallback
        if isinstance(model, torch.nn.Module):
            net = model
            inferred_map = list(getattr(model, "type_map", ()) or ())
            if freeze_descriptor:
                desc = getattr(net, "descriptor", None)
                if desc is not None and hasattr(desc, "parameters"):
                    for p in desc.parameters():
                        p.requires_grad_(False)
        elif isinstance(model, Mapping):
            net, inferred_map = _load_deepmd_torch_module(
                model,
                head=head,
                device=device,
                type_map=init_map,
                freeze_descriptor=freeze_descriptor,
            )
        elif isinstance(model, (str, pathlib.Path)):
            resolved = resolve_potential(
                model,
                "deepmd",
                version=version,
                download=download,
                mirror=mirror,
                accept_noncommercial=accept_noncommercial,
            )
            net, inferred_map = _load_deepmd_torch_module(
                resolved,
                head=head,
                device=device,
                type_map=init_map,
                freeze_descriptor=freeze_descriptor,
            )
        else:
            raise TypeError(
                "DeepMDTorch requires a torch.nn.Module, config mapping/.json, "
                f"or .pt checkpoint, got {type(model).__name__}"
            )

        DeepMD.__init__(
            self,
            net,
            head=head,
            type_map=explicit_ordering or inferred_map or species_fallback,
            fparam=fparam,
            aparam=aparam,
            backend="torch",
            dtype=dtype,
            device=device,
        )
        self.register_buffer(  # type: ignore[attr-defined]
            "_placement",
            torch.zeros(0, dtype=self._torch_dtype),
            persistent=False,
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
        """Batched differentiable forward grouped by ``(N, is_periodic)``."""
        torch = require("torch", extra="torch")
        frames = list(structures)
        if not frames:
            raise ValueError("DeepMDTorch.forward_batch needs >= 1 structure")
        create_graph = bool(getattr(self, "training", False))

        groups: dict[tuple[int, bool], list[int]] = {}
        for idx, atoms in enumerate(frames):
            key = (len(atoms), atoms.cell.rank == 3 and bool(atoms.pbc.any()))
            groups.setdefault(key, []).append(idx)

        if len(groups) == 1:
            return self._run_module_group(
                frames,
                forces=forces,
                stress=stress,
                energies=False,
                create_graph=create_graph,
            )

        n_frames = len(frames)
        e_slots: list[Any] = [None] * n_frames
        f_slots: list[Any] = [None] * n_frames
        s_slots: list[Any] = [None] * n_frames

        for (n_atoms, _), idxs in groups.items():
            sub = [frames[i] for i in idxs]
            sub_out = self._run_module_group(
                sub,
                forces=forces,
                stress=stress,
                energies=False,
                create_graph=create_graph,
            )
            e_sub = sub_out["energy"]
            f_sub = (
                sub_out["forces"].reshape(len(idxs), n_atoms, 3)
                if forces
                else None
            )
            s_sub = sub_out["stress"] if stress else None
            for loc, orig_i in enumerate(idxs):
                e_slots[orig_i] = e_sub[loc : loc + 1]
                if forces and f_sub is not None:
                    f_slots[orig_i] = f_sub[loc]
                if stress and s_sub is not None:
                    s_slots[orig_i] = s_sub[loc : loc + 1]

        out: dict[str, Any] = {"energy": torch.cat(e_slots, dim=0)}
        if forces:
            out["forces"] = torch.cat(f_slots, dim=0)
        if stress:
            out["stress"] = torch.cat(s_slots, dim=0)
        return out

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
    ) -> DeepMD:
        """Return a :class:`DeepMD` potential sharing the current weights."""
        return DeepMD(
            self.net,
            head=self.head,
            type_map=self.type_map,
            fparam=self.fparam,
            aparam=self.aparam,
            backend=backend,
            dtype=dtype or self._torch_dtype,
            device=device or self._torch_device,
        )
