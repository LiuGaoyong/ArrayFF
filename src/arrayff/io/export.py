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

``export`` takes a trained torch module, a :class:`TorchModel` with one
trainable component, or a plain potential holding the parameters.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

__all__ = ["export", "exportable_component", "read_parameters_json"]

_FFIELD = (".ffield", ".reax")
_MEAM = (".meam", ".library")


def exportable_component(model: Any) -> Any:
    """The one trainable component of a :class:`TorchModel`.

    Raises ``ValueError`` when there is more than one (``arrayff train``
    calls this before the first epoch when an export path is set).
    """
    trainable = getattr(model, "trainable", None)
    if trainable is None or not hasattr(model, "component"):
        return model
    names = list(trainable.keys())
    if len(names) != 1:
        raise ValueError(
            f"export needs exactly one trainable component, got {names}; "
            "export them one at a time with model.component(name)"
        )
    return trainable[names[0]]


def _values(tensor: Any) -> list[float]:
    import torch

    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
    return [float(v) for v in np.asarray(tensor).reshape(-1)]


def _per_element(elements: list[int], values: Any) -> dict[str, float]:
    return {str(z): v for z, v in zip(elements, _values(values))}


def _json_parameters(model: Any) -> dict[str, Any]:
    """Per element parameters of the pairwise and charge modules."""
    import torch

    name = type(model).__name__
    elements = [int(z) for z in getattr(model, "elements", [])]
    if name == "LJTorch":
        # The KIM universal form: per element cutoff (fixed during
        # training), energy shifted to zero there, Lorentz-Berthelot mixing
        # with arithmetic cutoff mixing.
        return {
            "model": "lj",
            "form": "kim",
            "epsilon": _per_element(elements, torch.exp(model.raw_epsilon)),
            "sigma": _per_element(elements, torch.exp(model.raw_sigma)),
            "cutoff": _per_element(elements, model.cutoff_table),
            "shift": True,
            "mixing": {"sigma": "arithmetic", "epsilon": "geometric"},
        }
    if name in ("MorseTorch", "LJ93Torch"):
        data: dict[str, Any] = {
            "model": "morse" if name == "MorseTorch" else "lj93",
            "cutoff": float(model.cutoff),
        }
        for key, raw in model.raw.items():
            data[key] = _per_element(elements, torch.exp(raw))
        return data
    if name in ("QEqTorch", "EEMTorch"):
        hardness = torch.exp(model.raw_hardness)
        key = "J" if name == "QEqTorch" else "eta"
        return {
            "model": "qeq" if name == "QEqTorch" else "eem",
            "chi": _per_element(elements, model.chi_param),
            key: _per_element(elements, hardness),
            "shielding": float(model.shielding),
            "q_total": float(model.q_total),
        }
    if name == "PQEqTorch":
        data = model._element_data(np.asarray(elements))
        radius = np.sqrt(model.lam / (2.0 * np.asarray(data["alpha"])))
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
    raise TypeError(f"{name} has no JSON parameter export")


def read_parameters_json(path: str | pathlib.Path) -> dict[str, Any]:
    """Read :func:`export` JSON; per element tables get ``int`` keys."""
    data = json.loads(pathlib.Path(path).read_text())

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


def export(model: Any, path: str | pathlib.Path) -> list[pathlib.Path]:
    """Write the parameters of ``model``; returns the files written."""
    path = pathlib.Path(path)
    model = exportable_component(model)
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
            else model.parameters
        )
        if suffix == ".uf3":
            write_uf3_lammps(parameters, path)
        else:
            write_uf3_json(parameters, path)
        return [path]
    if suffix == ".json":
        path.write_text(json.dumps(_json_parameters(model), indent=1))
        return [path]
    raise ValueError(
        f"unknown export format {suffix!r}; use .ffield, .meam/.library, "
        ".uf3 or .json"
    )
