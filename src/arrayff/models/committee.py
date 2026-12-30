"""Ensemble committee potential with uncertainty quantification and OOD hook."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from arrayff.core.exceptions import ScopeError
from arrayff.models.base import Capabilities, PotentialBase

__all__ = ["CommitteePotential"]


class CommitteePotential(PotentialBase):
    """Committee ensemble averaging predictions and reporting disagreement.

    Wraps two or more :class:`PotentialBase` members (e.g. an ensemble of
    :class:`NequIP` or :class:`DeepMD` models) and returns mean ``energy``,
    ``forces``, ``stress``, and ``energies`` alongside ensemble standard
    deviations (``energy_std``, ``forces_std``, ``max_force_std``,
    ``energies_std``).

    When ``uncertainty_threshold`` is provided and ``max_force_std`` exceeds
    it, ``on_ood(atoms, result)`` is invoked if configured.
    """

    name = "committee"
    _backend_agnostic = True

    def __init__(
        self,
        members: Sequence[PotentialBase],
        *,
        uncertainty_threshold: float | None = None,
        on_ood: Callable[[Atoms, dict[str, Any]], None] | None = None,
        ddof: int = 0,
    ) -> None:
        member_list = list(members)
        if not member_list:
            raise ValueError("CommitteePotential requires at least one member")
        for member in member_list:
            if not isinstance(member, PotentialBase):
                raise TypeError(
                    "CommitteePotential members must be PotentialBase "
                    f"instances, got {type(member).__name__}"
                )
        if (
            uncertainty_threshold is not None
            and float(uncertainty_threshold) < 0.0
        ):
            raise ValueError("uncertainty_threshold must be non-negative")
        if int(ddof) < 0 or (
            len(member_list) > 1 and int(ddof) >= len(member_list)
        ):
            raise ValueError(
                f"ddof must satisfy 0 <= ddof < len(members), got {ddof}"
            )
        super().__init__(
            backend=member_list[0].backend,
            dtype=member_list[0].dtype,
            device=member_list[0].device,
            jit=False,
            method="auto",
        )
        self.members = tuple(member_list)
        self.uncertainty_threshold = (
            None
            if uncertainty_threshold is None
            else float(uncertainty_threshold)
        )
        self.on_ood = on_ood
        self.ddof = int(ddof)
        self.supports_charges = all(
            getattr(m, "supports_charges", False) for m in self.members
        )
        self.capabilities = Capabilities(
            analytic_forces=all(
                m.capabilities.analytic_forces for m in self.members
            ),
            analytic_stress=all(
                m.capabilities.analytic_stress for m in self.members
            ),
            per_atom_energy=all(
                m.capabilities.per_atom_energy for m in self.members
            ),
            produces_charges=self.supports_charges,
            consumes_charges=any(
                m.capabilities.consumes_charges for m in self.members
            ),
            static_shapes=all(
                m.capabilities.static_shapes for m in self.members
            ),
            batched=all(m.capabilities.batched for m in self.members),
        )

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self):
        return iter(self.members)

    def supports(self, prop: str) -> bool:
        if prop in (
            "energy_std",
            "forces_std",
            "max_force_std",
            "energies_std",
        ):
            base = {
                "energy_std": "energy",
                "forces_std": "forces",
                "max_force_std": "forces",
                "energies_std": "energies",
            }[prop]
            return all(m.supports(base) for m in self.members)
        return all(m.supports(prop) for m in self.members)

    def _std(self, stack: np.ndarray) -> np.ndarray:
        eff_ddof = self.ddof if stack.shape[0] > self.ddof else 0
        return np.std(stack, axis=0, ddof=eff_ddof)

    def evaluate(
        self,
        atoms: Atoms,
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, Any]:
        props = tuple(properties)
        unsupported = [p for p in props if not self.supports(p)]
        if unsupported:
            raise ScopeError(
                f"Unsupported properties for committee: {sorted(unsupported)}"
            )
        base_props_list: list[str] = []
        for p in props:
            if p in ("energy", "energy_std"):
                base_props_list.append("energy")
            elif p in ("forces", "forces_std", "max_force_std"):
                base_props_list.append("forces")
            elif p in ("energies", "energies_std"):
                base_props_list.append("energies")
            else:
                base_props_list.append(p)
        if (
            self.uncertainty_threshold is not None
            and "forces" not in base_props_list
        ):
            base_props_list.append("forces")
        base_props = tuple(dict.fromkeys(base_props_list))

        member_results = [
            m.evaluate(atoms, properties=base_props, method=method)
            for m in self.members
        ]
        out: dict[str, Any] = {}
        if "energy" in base_props:
            e_arr = np.array(
                [float(r["energy"]) for r in member_results], dtype=float
            )
            if "energy" in props:
                out["energy"] = float(np.mean(e_arr))
            out["energy_std"] = float(self._std(e_arr))
        if "forces" in base_props:
            f_stack = np.stack(
                [np.asarray(r["forces"], dtype=float) for r in member_results],
                axis=0,
            )
            f_mean = np.mean(f_stack, axis=0)
            f_std = self._std(f_stack)
            max_f_std = (
                float(np.max(np.linalg.norm(f_std, axis=-1)))
                if f_std.size > 0
                else 0.0
            )
            if "forces" in props:
                out["forces"] = f_mean
            out["forces_std"] = f_std
            out["max_force_std"] = max_f_std
        if "stress" in base_props:
            s_stack = np.stack(
                [np.asarray(r["stress"], dtype=float) for r in member_results],
                axis=0,
            )
            out["stress"] = np.mean(s_stack, axis=0)
        if "energies" in base_props:
            ea_stack = np.stack(
                [
                    np.asarray(r["energies"], dtype=float)
                    for r in member_results
                ],
                axis=0,
            )
            if "energies" in props:
                out["energies"] = np.mean(ea_stack, axis=0)
            out["energies_std"] = self._std(ea_stack)
        if "charges" in base_props:
            q_stack = np.stack(
                [
                    np.asarray(r["charges"], dtype=float)
                    for r in member_results
                ],
                axis=0,
            )
            out["charges"] = np.mean(q_stack, axis=0)

        if (
            self.uncertainty_threshold is not None
            and "max_force_std" in out
            and float(out["max_force_std"]) > self.uncertainty_threshold
            and self.on_ood is not None
        ):
            self.on_ood(atoms, out)
        return out

    def evaluate_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: tuple[str, ...] = ("energy",),
        method: str | None = None,
    ) -> dict[str, np.ndarray]:
        structures = list(atoms_list)
        if not structures:
            raise ValueError("evaluate_batch requires at least one structure")
        props = tuple(properties)
        base_props_list: list[str] = []
        for p in props:
            if p in ("energy", "energy_std"):
                base_props_list.append("energy")
            elif p in ("forces", "forces_std", "max_force_std"):
                base_props_list.append("forces")
            elif p in ("energies", "energies_std"):
                base_props_list.append("energies")
            else:
                base_props_list.append(p)
        if (
            self.uncertainty_threshold is not None
            and "forces" not in base_props_list
        ):
            base_props_list.append("forces")
        base_props = tuple(dict.fromkeys(base_props_list))

        member_batches: list[dict[str, np.ndarray]] = []
        for member in self.members:
            eval_batch = getattr(member, "evaluate_batch", None)
            if callable(eval_batch) and member.capabilities.batched:
                member_batches.append(
                    eval_batch(structures, properties=base_props, method=method)
                )
            else:
                per_frame = [
                    member.evaluate(a, properties=base_props, method=method)
                    for a in structures
                ]
                merged: dict[str, np.ndarray] = {}
                if "energy" in base_props:
                    merged["energy"] = np.array(
                        [float(r["energy"]) for r in per_frame], dtype=float
                    )
                if "forces" in base_props:
                    merged["forces"] = np.concatenate(
                        [
                            np.asarray(r["forces"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                if "stress" in base_props:
                    merged["stress"] = np.stack(
                        [
                            np.asarray(r["stress"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                if "energies" in base_props:
                    merged["energies"] = np.concatenate(
                        [
                            np.asarray(r["energies"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                if "charges" in base_props:
                    merged["charges"] = np.concatenate(
                        [
                            np.asarray(r["charges"], dtype=float)
                            for r in per_frame
                        ],
                        axis=0,
                    )
                member_batches.append(merged)

        out: dict[str, np.ndarray] = {}
        if "energy" in base_props:
            e_stack = np.stack([b["energy"] for b in member_batches], axis=0)
            if "energy" in props:
                out["energy"] = np.mean(e_stack, axis=0)
            out["energy_std"] = self._std(e_stack)
        if "forces" in base_props:
            f_stack = np.stack([b["forces"] for b in member_batches], axis=0)
            f_std = self._std(f_stack)
            if "forces" in props:
                out["forces"] = np.mean(f_stack, axis=0)
            out["forces_std"] = f_std
            norms = np.linalg.norm(f_std, axis=-1)
            offsets = np.cumsum([0, *(len(a) for a in structures)])
            max_per_frame = np.array(
                [
                    float(np.max(norms[s:e])) if e > s else 0.0
                    for s, e in zip(offsets[:-1], offsets[1:], strict=True)
                ],
                dtype=float,
            )
            out["max_force_std"] = max_per_frame
            if (
                self.uncertainty_threshold is not None
                and self.on_ood is not None
            ):
                for idx, (atoms, mf) in enumerate(
                    zip(structures, max_per_frame, strict=True)
                ):
                    if mf > self.uncertainty_threshold:
                        s, e = int(offsets[idx]), int(offsets[idx + 1])
                        self.on_ood(
                            atoms,
                            {
                                "max_force_std": float(mf),
                                "forces_std": f_std[s:e],
                                **(
                                    {
                                        "energy_std": float(
                                            out["energy_std"][idx]
                                        )
                                    }
                                    if "energy_std" in out
                                    else {}
                                ),
                            },
                        )
        if "stress" in base_props:
            s_stack = np.stack([b["stress"] for b in member_batches], axis=0)
            out["stress"] = np.mean(s_stack, axis=0)
        if "energies" in base_props:
            ea_stack = np.stack(
                [b["energies"] for b in member_batches], axis=0
            )
            if "energies" in props:
                out["energies"] = np.mean(ea_stack, axis=0)
            out["energies_std"] = self._std(ea_stack)
        if "charges" in base_props:
            q_stack = np.stack([b["charges"] for b in member_batches], axis=0)
            out["charges"] = np.mean(q_stack, axis=0)
        return out

    def clear_neighbor_cache(self) -> None:
        for member in self.members:
            member.clear_neighbor_cache()

    def clear_cache(self, *, keep_compiled: bool = False) -> None:
        for member in self.members:
            try:
                member.clear_cache(keep_compiled=keep_compiled)
            except TypeError:
                member.clear_cache()
