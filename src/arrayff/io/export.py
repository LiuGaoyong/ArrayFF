"""Write a trained model's parameters to a file chosen by its suffix.

========================  =================================================
suffix                    content
========================  =================================================
``.ffield``, ``.reax``    ReaxFF force field (:func:`write_ffield`)
``.meam``, ``.library``   MEAM library plus ``<stem>.params.meam``
``.uf3``                  UF2/UF3 LAMMPS table (:func:`write_uf3_lammps`)
``.json``                 JSON: UF2/UF3 coefficients, or the per element
                          parameters of LJ, Morse, LJ 9-3 and the charge
                          models (QEq ``chi``/``J``, EEM ``chi``/``eta``,
                          PQEq ``chi``/``J``/``K_s``/``radius``/``Z``)
========================  =================================================

``export`` takes a trained torch module, a :class:`TorchModel`, or a plain
potential holding the parameters.  ``path`` is one file (a single module,
or a :class:`TorchModel` with one trainable component), a ``{component:
file}`` dictionary, or a directory (an existing one, or a path without a
suffix) that receives one ``<component><default suffix>`` file per
trainable component: ``.ffield`` for ReaxFF, ``.library`` for MEAM,
``.uf3`` for UF2/UF3 and ``.json`` otherwise.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = [
    "default_suffix",
    "export",
    "export_targets",
    "exportable_component",
    "read_emt_json",
    "read_parameters_json",
]

_FFIELD = (".ffield", ".reax")
_MEAM = (".meam", ".library")
_EAM = (".alloy", ".setfl", ".eam", ".fs")


def exportable_component(model: Any) -> Any:
    """The one trainable component of a :class:`TorchModel`.

    Raises ``ValueError`` when there is more than one; export those to a
    ``{component: file}`` dictionary or a directory instead.
    """
    trainable = getattr(model, "trainable", None)
    if trainable is None or not hasattr(model, "component"):
        return model
    names = list(trainable.keys())
    if len(names) != 1:
        raise ValueError(
            f"export to one file needs exactly one trainable component, got "
            f"{names}; pass a directory or a {{component: file}} dictionary "
            "(e.g. --export DIR or [output.export] tables)"
        )
    return trainable[names[0]]


def default_suffix(component: Any) -> str:
    """The file suffix used for ``component`` in directory exports."""
    name = type(component).__name__
    if name.startswith("ReaxFF"):
        return ".ffield"
    if name.startswith("MEAM"):
        return ".library"
    if name.startswith("EAM"):
        table = getattr(component, "table", None)
        if table is not None and getattr(table, "is_fs", False):
            return ".eam.fs"
        return ".eam.alloy"
    if name.startswith("ADP"):
        return ".adp"
    if name.startswith(("SW", "StillingerWeber")):
        return ".sw"
    if name.startswith("Tersoff"):
        variant = getattr(component, "variant", "standard")
        return {
            "mod": ".tersoff.mod",
            "modc": ".tersoff.modc",
            "zbl": ".tersoff.zbl",
        }.get(variant, ".tersoff")
    if name.startswith("Vashishta"):
        return ".vashishta"
    if name.startswith(("KC", "KolmogorovCrespi")):
        return ".KC-full"
    if name.startswith("ILP"):
        return ".ILP"
    if name.startswith("SNAP"):
        return ".snapcoeff"
    if name.startswith(("UF3", "UF2")):
        return ".uf3"
    return ".json"


def _is_directory(path: pathlib.Path, text: str) -> bool:
    return path.is_dir() or not path.suffix or text.endswith(("/", "\\"))


def _check_target(model: Any, path: pathlib.Path) -> None:
    """Validate that ``model`` can be exported to ``path``'s suffix."""
    suffix = path.suffix.lower()
    name = type(model).__name__
    if suffix in _FFIELD:
        if not name.startswith("ReaxFF"):
            raise ValueError(
                f"{suffix!r} export requires a ReaxFF model, got {name}"
            )
        return
    if suffix in _MEAM:
        if not name.startswith("MEAM"):
            raise ValueError(
                f"{suffix!r} export requires a MEAM model, got {name}"
            )
        return
    if suffix == ".uf3":
        if not name.startswith(("UF3", "UF2")):
            raise ValueError(
                f"{suffix!r} export requires a UF2/UF3 model, got {name}"
            )
        return
    if suffix in _EAM:
        if not name.startswith("EAM"):
            raise ValueError(
                f"{suffix!r} export requires an EAM model, got {name}"
            )
        table = getattr(model, "table", None)
        if (
            table is not None
            and getattr(table, "is_fs", False)
            and suffix in (".alloy", ".setfl")
        ):
            raise ValueError(
                "Finnis-Sinclair EAM tables cannot be written as "
                f"{suffix!r}; use a .fs / .eam.fs suffix"
            )
        return
    if suffix == ".adp":
        if not name.startswith("ADP"):
            raise ValueError(
                f"{suffix!r} export requires an ADP model, got {name}"
            )
        return
    if suffix == ".sw":
        if not name.startswith(("SW", "StillingerWeber")):
            raise ValueError(
                f"{suffix!r} export requires a Stillinger-Weber model, "
                f"got {name}"
            )
        return
    if (
        suffix in (".tersoff", ".mod", ".modc", ".zbl")
        or ".tersoff" in path.name.lower()
    ):
        if not name.startswith("Tersoff"):
            if name.startswith("ZBL"):
                raise ValueError(
                    "ZBL potentials export to '.json'; '.zbl' is reserved "
                    "for Tersoff/ZBL potentials"
                )
            raise ValueError(
                f"{suffix!r} export requires a Tersoff model, got {name}"
            )
        from arrayff.io.tersoff import _infer_variant

        target_variant = _infer_variant(path, None)
        model_variant = getattr(model, "variant", "standard")
        if target_variant != model_variant:
            raise ValueError(
                f"Tersoff export path {path.name!r} implies variant "
                f"{target_variant!r}, but model has variant {model_variant!r}"
            )
        return
    if suffix == ".vashishta":
        if not name.startswith("Vashishta"):
            raise ValueError(
                f"{suffix!r} export requires a Vashishta model, got {name}"
            )
        return
    if suffix in (".kc", ".kc-full"):
        if not name.startswith(("KC", "KolmogorovCrespi")):
            raise ValueError(
                f"{suffix!r} export requires a Kolmogorov-Crespi model, "
                f"got {name}"
            )
        return
    if suffix == ".ilp":
        if not name.startswith("ILP"):
            raise ValueError(
                f"{suffix!r} export requires an ILP model, got {name}"
            )
        return
    if suffix in (".snapcoeff", ".snap"):
        if not name.startswith("SNAP"):
            raise ValueError(
                f"{suffix!r} export requires a SNAP model, got {name}"
            )
        return
    if suffix == ".json":
        json_models = {
            "UF3Torch",
            "UF2Torch",
            "UF3",
            "UF2",
            "LJTorch",
            "LennardJones",
            "MorseTorch",
            "Morse",
            "LJ93Torch",
            "LennardJones93",
            "BuckinghamTorch",
            "Buckingham",
            "ZBLTorch",
            "ZBL",
            "CoulombTorch",
            "Coulomb",
            "QEqTorch",
            "QEq",
            "EEMTorch",
            "EEM",
            "PQEqTorch",
            "PQEq",
            "EMTTorch",
            "EMT",
            "DFTD3Torch",
            "DFTD3",
        }
        if name not in json_models:
            raise ValueError(f"{name} has no JSON parameter export")
        return
    raise ValueError(
        f"unknown export format {suffix!r}; use .ffield/.reax, "
        ".meam/.library, .eam.alloy/.eam.fs/.setfl, .adp, .sw, "
        ".tersoff/.tersoff.mod/.tersoff.modc/.tersoff.zbl, .vashishta, "
        ".KC/.KC-full, .ILP, .snapcoeff, .uf3 or .json"
    )


def export_targets(
    model: Any, path: str | pathlib.Path | Mapping[str, Any]
) -> list[tuple[Any, pathlib.Path]]:
    """``(component, file)`` pairs :func:`export` writes; nothing written.

    Raises ``ValueError`` for unknown component names, incompatible suffixes
    or a single file with several trainable components (``arrayff train``
    calls this before the first epoch).
    """
    composite = hasattr(model, "trainable") and hasattr(model, "component")
    if isinstance(path, Mapping):
        if not path:
            raise ValueError("the export dictionary is empty")
        if not composite:
            raise ValueError(
                "a {component: file} export needs a TorchModel, got "
                f"{type(model).__name__}"
            )
        from arrayff.models.registry import canonical_name

        resolved_map: dict[str, tuple[str, pathlib.Path]] = {}
        unknown: list[str] = []
        valid_names = set(model.names)
        for name, target in path.items():
            if name in valid_names:
                canon = name
            else:
                try:
                    canon = canonical_name(name)
                except KeyError:
                    canon = name
            if canon not in valid_names:
                unknown.append(name)
                continue
            if canon in resolved_map:
                raise ValueError(
                    f"duplicate export targets for component {canon!r}: "
                    f"both {resolved_map[canon][0]!r} and {name!r} were given"
                )
            resolved_map[canon] = (name, pathlib.Path(target))
        if unknown:
            raise ValueError(
                f"export names {sorted(unknown)} are not components of "
                f"{model.spec!r} ({list(model.names)})"
            )
        targets = [
            (model.component(canon), target)
            for canon, (_, target) in resolved_map.items()
        ]
    else:
        text = str(path)
        p = pathlib.Path(path)
        if not _is_directory(p, text):
            targets = [(exportable_component(model), p)]
        elif composite:
            names = list(model.trainable.keys())
            if not names:
                raise ValueError(f"{model.spec!r} has no trainable component")
            targets = [
                (
                    model.component(name),
                    p / f"{name}{default_suffix(model.component(name))}",
                )
                for name in names
            ]
        else:
            targets = [
                (
                    model,
                    p
                    / f"{getattr(model, 'name', 'model')}"
                    f"{default_suffix(model)}",
                )
            ]
    for component, target in targets:
        _check_target(component, target)
    return targets


def _values(tensor: Any) -> list[float]:
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu()
    return [float(v) for v in np.asarray(tensor).reshape(-1)]


def _per_element(elements: list[int], values: Any) -> dict[str, float]:
    return {str(z): v for z, v in zip(elements, _values(values), strict=True)}


def _plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(int(k)): float(v) for k, v in value.items()}
    return float(value)


def _json_parameters(model: Any) -> dict[str, Any]:
    """Per element parameters of the pairwise and charge modules."""
    name = type(model).__name__
    elements = [int(z) for z in getattr(model, "elements", [])]
    if name == "LJTorch":
        import torch

        return {
            "model": "lj",
            "form": "kim",
            "epsilon": _per_element(elements, torch.exp(model.raw_epsilon)),
            "sigma": _per_element(elements, torch.exp(model.raw_sigma)),
            "cutoff": _per_element(elements, model.cutoff_table),
            "shift": True,
            "mixing": {"sigma": "arithmetic", "epsilon": "geometric"},
        }
    if name == "LennardJones":
        if model.kim:
            from arrayff.models.pairwise.lj_kim import KIM_LJ_PARAMETERS

            return {
                "model": "lj",
                "form": "kim",
                "epsilon": {
                    str(z): float(row[1])
                    for z, row in KIM_LJ_PARAMETERS.items()
                },
                "sigma": {
                    str(z): float(row[2])
                    for z, row in KIM_LJ_PARAMETERS.items()
                },
                "cutoff": {
                    str(z): float(row[0])
                    for z, row in KIM_LJ_PARAMETERS.items()
                },
                "shift": bool(model.shift),
                "mixing": {"sigma": "arithmetic", "epsilon": "geometric"},
            }
        return {
            "model": "lj",
            "form": "explicit",
            "sigma": _plain_value(model.sigma),
            "epsilon": _plain_value(model.epsilon),
            "cutoff": (
                _plain_value(model._element_cutoffs)
                if getattr(model, "_element_cutoffs", None) is not None
                else float(model.cutoff)
            ),
            "shift": bool(model.shift),
            "smooth": bool(model.smooth),
        }
    if name in ("MorseTorch", "LJ93Torch", "BuckinghamTorch"):
        import torch

        kind = {
            "MorseTorch": "morse",
            "LJ93Torch": "lj93",
            "BuckinghamTorch": "buck",
        }[name]
        data: dict[str, Any] = {
            "model": kind,
            "cutoff": float(model.cutoff),
            "shift": bool(model.shift),
            "smooth": bool(model.smooth),
        }
        for key, raw in model.raw.items():
            data[key] = _per_element(elements, torch.exp(raw))
        return data
    if name == "Morse":
        return {
            "model": "morse",
            "r0": _plain_value(model.r0),
            "depth": _plain_value(model.depth),
            "a": _plain_value(model.a),
            "cutoff": float(model.cutoff),
            "shift": bool(model.shift),
            "smooth": bool(model.smooth),
        }
    if name == "LennardJones93":
        return {
            "model": "lj93",
            "r0": _plain_value(model.r0),
            "depth": _plain_value(model.depth),
            "cutoff": float(model.cutoff),
            "shift": bool(model.shift),
            "smooth": bool(model.smooth),
        }
    if name == "Buckingham":
        data = {
            "model": "buck",
            "cutoff": float(model.cutoff),
            "shift": bool(model.shift),
            "smooth": bool(model.smooth),
        }
        if model.pairs is not None:
            data["pairs"] = {
                f"{zi}-{zj}": [float(a_), float(rho_), float(c_)]
                for (zi, zj), (a_, rho_, c_) in model.pairs.items()
            }
        else:
            data["A"] = _plain_value(model.A)
            data["rho"] = _plain_value(model.rho)
            data["C"] = _plain_value(model.C)
        return data
    if name == "ZBLTorch":
        import torch

        return {
            "model": "zbl",
            "inner": float(model.inner),
            "cutoff": float(model.cutoff),
            "z": _per_element(elements, torch.exp(model.raw_z)),
            "ke": float(model.ke),
        }
    if name == "ZBL":
        return {
            "model": "zbl",
            "inner": float(model.inner),
            "cutoff": float(model.cutoff),
            "z": None if model.z is None else _plain_value(model.z),
            "ke": float(model.ke),
        }
    if name == "CoulombTorch":
        return {
            "model": "coul",
            "charges": _per_element(elements, model.charges_param),
            "solver": (
                model.solver if isinstance(model.solver, str) else "custom"
            ),
            "cutoff": float(model.cutoff),
            "alpha": float(model.alpha),
            "ke": float(model.ke),
        }
    if name == "Coulomb":
        return {
            "model": "coul",
            "charges": (
                None
                if model.element_charges is None
                else _plain_value(model.element_charges)
            ),
            "solver": (
                model.solver if isinstance(model.solver, str) else "custom"
            ),
            "cutoff": float(model.cutoff),
            "alpha": float(model.alpha),
            "ke": float(model.ke),
        }
    if name in ("QEqTorch", "EEMTorch"):
        import torch

        hardness = torch.exp(model.raw_hardness)
        key = "J" if name == "QEqTorch" else "eta"
        return {
            "model": "qeq" if name == "QEqTorch" else "eem",
            "chi": _per_element(elements, model.chi_param),
            key: _per_element(elements, hardness),
            "shielding": float(model.shielding),
            "q_total": float(model.q_total),
            "kernel": str(getattr(model.kernel, "name", "shielded")),
            "ke": float(model.ke),
            "ewald_cutoff": float(model._ewald.real_cutoff),
            "ewald_accuracy": float(model._ewald.accuracy),
        }
    if name in ("QEq", "EEM"):
        key = "J" if name == "QEq" else "eta"
        hardness_val = model.J if name == "QEq" else model.eta
        return {
            "model": "qeq" if name == "QEq" else "eem",
            "chi": _plain_value(model.chi),
            key: _plain_value(hardness_val),
            "shielding": float(model.shielding),
            "q_total": float(model.q_total),
            "kernel": str(getattr(model.kernel, "name", "shielded")),
            "ke": float(model.ke),
            "ewald_cutoff": float(model._ewald.real_cutoff),
            "ewald_accuracy": float(model._ewald.accuracy),
        }
    if name == "PQEqTorch":
        import torch

        data = model._element_data(np.asarray(elements))
        radius = torch.exp(model.raw_radius)
        return {
            "model": "pqeq",
            "chi": _per_element(elements, model.chi_param),
            "J": _per_element(elements, torch.exp(model.raw_J)),
            "K_s": _per_element(elements, torch.exp(model.raw_spring)),
            "radius": _per_element(elements, radius),
            "Z": _per_element(elements, data["Z"]),
            "lam": float(model.lam),
            "q_total": float(model.q_total),
        }
    if name == "PQEq":
        preset_table = model._preset_table

        def _pq_field(val: Any, col: int) -> Any:
            if val is None:
                return {
                    str(z): float(row[col])
                    for z, row in preset_table.items()
                }
            return _plain_value(val)

        return {
            "model": "pqeq",
            "preset": model.preset,
            "chi": _pq_field(model._chi, 0),
            "J": _pq_field(model._J, 1),
            "radius": _pq_field(model._radius, 2),
            "K_s": _pq_field(model._spring, 3),
            "Z": _pq_field(model._core_charge, 4),
            "lam": float(model.lam),
            "q_total": float(model.q_total),
        }
    if name == "DFTD3Torch":
        return {"model": "dftd3", **model.as_parameters()}
    if name == "DFTD3":
        d3_out: dict[str, Any] = {
            "model": "dftd3",
            "damping": model.damping,
            "functional": model.functional,
            "s6": float(model.s6),
            "s8": float(model.s8),
            "cutoff": float(model.cutoff),
            "cuton": float(model.cuton),
            "cn_cutoff": float(model.cn_cutoff),
            "cn_cuton": float(model.cn_cuton),
            "smoothing": bool(model.smoothing),
        }
        if model.damping in ("bj", "bjm"):
            d3_out["a1"] = float(model.a1)
            d3_out["a2"] = float(model.a2)
        else:
            d3_out["rs6"] = float(model.rs6)
            d3_out["rs8"] = float(model.rs8)
            d3_out["alp"] = float(model.alp)
        return d3_out
    if name in ("EMTTorch", "EMT"):
        return _emt_json(model)
    raise TypeError(f"{name} has no JSON parameter export")


def _emt_json(model: Any) -> dict[str, Any]:
    """EMT table rows by symbol; ``EMT(**read_emt_json(path))`` reads it."""
    from arrayff.models.emt.emt import EMT_PARAMETER_NAMES

    if hasattr(model, "as_parameters"):
        table = model.as_parameters()
    else:
        table = model.table
    return {
        "model": "emt",
        "columns": list(EMT_PARAMETER_NAMES),
        "units": ["eV", "bohr", "eV", "1/bohr", "1/bohr", "1/bohr",
                  "1/bohr^3"],
        "parameters": {s: list(map(float, row)) for s, row in table.items()},
        "cutoff_s0": {s: float(v) for s, v in model.cutoff_s0.items()},
        "asap_cutoff": bool(model.asap_cutoff),
        "cutoff": model.explicit_cutoff,
    }  # fmt: skip


def read_emt_json(path: str | pathlib.Path) -> dict[str, Any]:
    """Keyword arguments of :class:`~arrayff.models.EMT` from EMT JSON."""
    data = json.loads(
        pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    )
    if data.get("model") != "emt":
        raise ValueError(f"{path}: not an EMT parameter file")
    return {
        "parameters": {s: tuple(row) for s, row in data["parameters"].items()},
        "cutoff_s0": data["cutoff_s0"],
        "asap_cutoff": data["asap_cutoff"],
        "cutoff": data["cutoff"],
    }


def read_parameters_json(path: str | pathlib.Path) -> dict[str, Any]:
    """Read :func:`export` JSON; per element tables get ``int`` keys."""
    data = json.loads(
        pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    )

    def per_element(value: Any) -> bool:
        return isinstance(value, dict) and all(k.isdigit() for k in value)

    return {
        key: (
            {int(z): v for z, v in value.items()}
            if per_element(value)
            else value
        )
        for key, value in data.items()
    }


def export(
    model: Any, path: str | pathlib.Path | Mapping[str, Any]
) -> list[pathlib.Path]:
    """Write the parameters of ``model``; returns the files written.

    ``path`` is a file, a directory or a ``{component: file}`` dictionary
    (see the module documentation).
    """
    targets = export_targets(model, path)
    several = isinstance(path, Mapping) or _is_directory(
        pathlib.Path(path), str(path)
    )
    written: list[pathlib.Path] = []
    for component, target in targets:
        if several:  # a single file keeps needing an existing directory
            target.parent.mkdir(parents=True, exist_ok=True)
        written.extend(_export_one(component, target))
    return written


def _export_one(model: Any, path: pathlib.Path) -> list[pathlib.Path]:
    """Write one component to ``path`` in the format of its suffix."""
    _check_target(model, path)
    suffix = path.suffix.lower()
    if suffix in _FFIELD:
        from arrayff.io.reaxff_ffield import write_ffield

        if not hasattr(model, "as_parameters"):
            write_ffield(model.forcefield, path)
        else:
            write_ffield(model.as_parameters(), path)
        return [path]
    if suffix in _MEAM:
        from arrayff.io.meam_library import write_library, write_meam_file

        if hasattr(model, "as_parameters"):
            library, file = model.as_parameters()
        else:
            library = {n: model.library[n] for n in model.element_names}
            file = model.file
        params = path.with_name(f"{path.stem}.params.meam")
        write_library(library, path)
        write_meam_file(file, params)
        return [path, params]
    uf3 = type(model).__name__ in ("UF3Torch", "UF2Torch", "UF3", "UF2")
    if suffix == ".uf3" or (suffix == ".json" and uf3):
        from arrayff.io.uf3 import write_uf3_json, write_uf3_lammps

        parameters = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        if suffix == ".uf3":
            write_uf3_lammps(parameters, path)
        else:
            write_uf3_json(parameters, path)
        return [path]
    if suffix in _EAM:
        from arrayff.io.eam_setfl import write_fs, write_setfl

        table = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.table
        )
        if suffix == ".fs" or table.is_fs:
            write_fs(table, path)
        else:
            write_setfl(table, path)
        return [path]
    if suffix == ".adp":
        from arrayff.io.adp import write_adp

        table = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.table
        )
        write_adp(table, path)
        return [path]
    if suffix == ".sw":
        from arrayff.io.sw import write_sw

        params = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        write_sw(params, path)
        return [path]
    if (
        suffix in (".tersoff", ".mod", ".modc", ".zbl")
        or ".tersoff" in path.name.lower()
    ):
        from arrayff.io.tersoff import write_tersoff

        params = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        write_tersoff(params, path)
        return [path]
    if suffix == ".vashishta":
        from arrayff.io.vashishta import write_vashishta

        params = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        write_vashishta(params, path)
        return [path]
    if suffix in (".kc", ".kc-full"):
        from arrayff.io.interlayer import write_kc

        params = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        write_kc(params, path)
        return [path]
    if suffix == ".ilp":
        from arrayff.io.interlayer import write_ilp

        params = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        write_ilp(params, path)
        return [path]
    if suffix in (".snapcoeff", ".snap"):
        from arrayff.io.snap import write_snap

        params = (
            model.as_parameters()
            if hasattr(model, "as_parameters")
            else model.potential_params
        )
        c_target = (
            path.with_suffix(".snapcoeff") if suffix == ".snap" else path
        )
        c_path, p_path = write_snap(params, c_target)
        return [c_path, p_path]
    if suffix == ".json":
        path.write_text(
            json.dumps(_json_parameters(model), indent=1), encoding="utf-8"
        )
        return [path]
    raise ValueError(f"unknown export format {suffix!r}")
