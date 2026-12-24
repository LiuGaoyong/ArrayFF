"""``arrayff`` command line: ``train``, ``eval``, ``export``, ``mc``, ``fetch``.

::

    arrayff train config.toml --set train.epochs=200 --set train.lr=1e-3
    arrayff train --spec lj --data train.extxyz --epochs 50
    arrayff eval  run/best.pt --data test.extxyz
    arrayff export run/best.pt --out trained.json
    arrayff mc --structure structure.xyz --potential emt --steps 100
    arrayff fetch --list
    arrayff fetch NequIP-OAM-S-0.1

PyTorch is imported only when ``train`` / ``eval`` / ``export`` runs; without
it those commands raise :class:`~arrayff.core.exceptions.MissingBackendError`.
``arrayff mc`` runs with NumPy alone; ``arrayff fetch`` uses only the Python
standard library.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

from arrayff.core.exceptions import ArrayFFError, MissingBackendError
from arrayff.core.optional import is_available

__all__ = ["main"]


def _require_torch() -> None:
    if not is_available("torch"):
        raise MissingBackendError(
            "arrayff train/eval/export need PyTorch; install it with "
            "`pip install arrayff[torch]`"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arrayff", description="Train and export arrayff force fields."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="fit a model to reference data")
    train.add_argument(
        "config", nargs="?", help="TOML, YAML or JSON configuration file"
    )
    train.add_argument("--spec", help="model spec, e.g. lj or reaxff+qeq")
    train.add_argument("--species", help="atomic numbers, e.g. 1,6,8")
    train.add_argument("--data", help="training structures (ase.io.read)")
    train.add_argument("--valid", help="validation structures")
    train.add_argument(
        "--energy-shift",
        help="per-species reference energy offset ('auto' or omit)",
    )
    train.add_argument("--epochs", type=int)
    train.add_argument("--lr", type=float)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--optimizer", choices=("adam", "adamw", "lbfgs"))
    train.add_argument("--loss-type", choices=("mse", "mae", "huber"))
    train.add_argument("--ema-decay", type=float)
    train.add_argument(
        "--scheduler", choices=("none", "plateau", "cosine", "step")
    )
    train.add_argument("--grad-clip", type=float)
    train.add_argument("--device")
    train.add_argument("--dtype", choices=("float64", "float32"))
    train.add_argument("--out", help="output directory (default: run)")
    train.add_argument(
        "--export",
        help="file or directory written from best.pt at the end",
    )
    train.add_argument(
        "--init-from",
        help="checkpoint whose weights initialise fine-tuning",
    )
    train.add_argument("--resume", help="checkpoint to continue from")
    train.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any field, e.g. --set loss.forces=5",
    )

    evaluate = commands.add_parser("eval", help="metrics of a checkpoint")
    evaluate.add_argument("checkpoint")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--batch-size", type=int)
    evaluate.add_argument("--device")
    evaluate.add_argument("--json", help="also write the metrics to this file")

    export = commands.add_parser("export", help="write trained parameters")
    export.add_argument("checkpoint")
    export.add_argument("--device")
    export.add_argument(
        "--out",
        required=True,
        action="append",
        help=(
            "file (.ffield, .meam, .uf3 or .json), directory (one file per "
            "trainable component), or COMPONENT=FILE (repeatable)"
        ),
    )

    mc = commands.add_parser("mc", help="run Metropolis Monte Carlo sampling")
    mc.add_argument(
        "--structure",
        "-s",
        help=(
            "input structure file (ase.io.read); defaults to "
            "'structure.xyz' or 'POSCAR' in --workdir"
        ),
    )
    mc.add_argument(
        "--potential",
        "-p",
        default="emt",
        help="potential spec (e.g. 'emt', 'lj', 'reaxff+d3') or 'ase:emt'",
    )
    mc.add_argument(
        "--ensemble",
        choices=("nvt", "npt", "nve", "gcmc"),
        default="nvt",
        help="thermodynamic ensemble (default: nvt)",
    )
    mc.add_argument(
        "--temperature",
        "-T",
        type=float,
        default=300.0,
        help="temperature in K (default: 300.0)",
    )
    mc.add_argument(
        "--pressure",
        type=float,
        default=0.0,
        help="pressure in eV/A^3 for NPT (default: 0.0)",
    )
    mc.add_argument(
        "--chemical-potential",
        type=float,
        default=-3.0,
        help="chemical potential in eV for GCMC (default: -3.0)",
    )
    mc.add_argument(
        "--elements",
        help="comma-separated atomic numbers for GCMC, e.g. 29 or 1,8",
    )
    mc.add_argument(
        "--de-broglie",
        type=float,
        default=None,
        help="thermal de Broglie wavelength in Angstrom for GCMC",
    )
    mc.add_argument(
        "--min-n",
        type=int,
        default=0,
        help="minimum exchangeable atom count for GCMC (default: 0)",
    )
    mc.add_argument(
        "--max-n",
        type=int,
        default=None,
        help="maximum exchangeable atom count for GCMC",
    )
    mc.add_argument(
        "--z-bounds",
        help="optional GCMC exchange slab z range as 'z_lo,z_hi' in Angstrom",
    )
    mc.add_argument(
        "--demon-energy",
        type=float,
        default=0.1,
        help="initial Creutz demon energy in eV for NVE (default: 0.1)",
    )
    mc.add_argument(
        "--steps",
        type=int,
        default=100,
        help="number of production MC moves (default: 100)",
    )
    mc.add_argument(
        "--n-equil",
        type=int,
        default=0,
        help="number of equilibration moves before recording (default: 0)",
    )
    mc.add_argument(
        "--max-step",
        type=float,
        default=0.1,
        help="maximum displacement step in Angstrom (default: 0.1)",
    )
    mc.add_argument(
        "--disp-shape",
        choices=("cube", "sphere"),
        default="cube",
        help="displacement volume shape (default: cube)",
    )
    mc.add_argument(
        "--max-dv",
        type=float,
        default=1.0,
        help="maximum volume change in A^3 for NPT (default: 1.0)",
    )
    mc.add_argument(
        "--swap-weight",
        type=float,
        default=0.0,
        help="relative weight of SwapMove (>0 enables swaps, default: 0)",
    )
    mc.add_argument(
        "--swap-interval",
        type=int,
        default=0,
        help="shorthand for swap weight 1/(swap_interval-1) when >0",
    )
    mc.add_argument(
        "--swap-distinct",
        action="store_true",
        help="restrict SwapMove to distinct chemical species",
    )
    mc.add_argument(
        "--swap-bonded",
        action="store_true",
        help=(
            "restrict SwapMove to heteronuclear bonded neighbour pairs "
            "(implies --swap-distinct)"
        ),
    )
    mc.add_argument(
        "--swap-cutoff",
        type=float,
        help="optional pair distance cutoff (Angstrom) for SwapMove",
    )
    mc.add_argument(
        "--trajectory",
        help="ASE trajectory output file (relative to --workdir if not abs)",
    )
    mc.add_argument(
        "--logfile",
        help="log file path ('-' for stderr; relative to --workdir)",
    )
    mc.add_argument(
        "--workdir",
        default=".",
        help="working directory for relative input/output paths (default: .)",
    )
    mc.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for reproducible sampling",
    )
    mc.add_argument(
        "--backend",
        default="numpy",
        help="array backend for built-in potentials (default: numpy)",
    )

    fetch = commands.add_parser(
        "fetch",
        help="list or download pretrained remote potentials into local cache",
    )
    fetch.add_argument(
        "names",
        nargs="*",
        help=(
            "potential name(s) to download, e.g. NequIP-OAM-S or "
            "DPA4-Nano-OMat24"
        ),
    )
    fetch.add_argument(
        "--list",
        action="store_true",
        dest="list_catalog",
        help="list available remote potentials and cache status",
    )
    fetch.add_argument(
        "--info",
        help="show detailed metadata for one remote potential",
    )
    fetch.add_argument(
        "--kind",
        choices=("nequip", "deepmd"),
        help="filter --list or lookup by potential kind",
    )
    fetch.add_argument(
        "--version",
        help="explicit model version (e.g. 0.1, 0.2, v20260805)",
    )
    fetch.add_argument(
        "--mirror",
        choices=("auto", "cn", "global"),
        default="auto",
        help="mirror preference (default: auto)",
    )
    fetch.add_argument(
        "--url",
        help="override download URL (still verified against catalog checksum)",
    )
    fetch.add_argument(
        "--dest",
        help="destination directory (defaults to ARRAYFF_CACHE_DIR/<kind>)",
    )
    fetch.add_argument(
        "--force",
        action="store_true",
        help="re-download even if a verified file is already cached",
    )
    fetch.add_argument(
        "--accept-noncommercial",
        action="store_true",
        help="acknowledge non-commercial license (required for CC-BY-NC-4.0)",
    )
    fetch.add_argument(
        "--no-progress",
        action="store_true",
        help="disable download progress output",
    )
    fetch.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit machine-readable JSON for --list / --info / downloads",
    )
    return parser


def _export_path(values: list[str]) -> Any:
    """``--out`` values as one path or a ``{component: file}`` dict."""
    pairs = [v.partition("=") for v in values]
    if len(values) == 1 and not pairs[0][1]:
        return values[0]
    cleaned = [
        (name.strip(), sep, path.strip()) for name, sep, path in pairs
    ]
    if not all(sep and name and path for name, sep, path in cleaned):
        raise ValueError(
            f"several --out values must all be COMPONENT=FILE, got {values}"
        )
    return {name: path for name, _, path in cleaned}


def _species(text: str | None) -> list[int] | None:
    if text is None:
        return None
    return [int(part) for part in text.replace(" ", "").split(",") if part]


def _train(args: argparse.Namespace) -> int:
    _require_torch()
    from arrayff.cli.config import build_config
    from arrayff.train import train

    flags: dict[str, Any] = {
        "model.spec": args.spec,
        "model.species": _species(args.species),
        "model.init_from": args.init_from,
        "data.train": args.data,
        "data.valid": args.valid,
        "data.energy_shift": args.energy_shift,
        "loss.type": args.loss_type,
        "train.epochs": args.epochs,
        "train.lr": args.lr,
        "train.batch_size": args.batch_size,
        "train.optimizer": args.optimizer,
        "train.ema_decay": args.ema_decay,
        "train.scheduler": args.scheduler,
        "train.grad_clip": args.grad_clip,
        "train.device": args.device,
        "train.dtype": args.dtype,
        "output.dir": args.out,
        "output.export": args.export,
    }
    config = build_config(args.config, flags=flags, overrides=args.set)
    summary = train(config, resume=args.resume)
    print(json.dumps(summary, indent=1))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    _require_torch()
    from arrayff.train import (
        evaluate_model,
        load_structures,
        model_from_checkpoint,
    )

    model, checkpoint = model_from_checkpoint(
        args.checkpoint, device=args.device
    )
    config = checkpoint["config"]
    structures = load_structures(args.data, config["data"])
    size = (
        int(config["train"]["batch_size"])
        if args.batch_size is None
        else int(args.batch_size)
    )
    if size < 1:
        raise ValueError("batch_size must be at least 1")
    metrics = evaluate_model(model, structures, config["loss"], size)
    text = json.dumps(metrics, indent=1)
    print(text)
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(text + "\n")
    return 0


def _export(args: argparse.Namespace) -> int:
    _require_torch()
    from arrayff.io.export import export
    from arrayff.train import model_from_checkpoint

    model, _ = model_from_checkpoint(args.checkpoint, device=args.device)
    for path in export(model, _export_path(args.out)):
        print(path)
    return 0


def _resolve_mc_path(path: str, workdir: Any) -> str:
    import pathlib

    if path == "-":
        return path
    p = pathlib.Path(path)
    return str(p if p.is_absolute() else pathlib.Path(workdir) / p)


def _mc(args: argparse.Namespace) -> int:
    import pathlib

    from ase.io import read

    from arrayff.mc import (
        DisplacementMove,
        GrandCanonical,
        InsertDeleteMove,
        NPT,
        NVE,
        NVT,
        SwapMove,
        VolumeMove,
    )
    from arrayff.models.registry import build_potential

    workdir = pathlib.Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if args.structure is not None:
        struct_path = pathlib.Path(args.structure)
        if not struct_path.is_absolute() and not struct_path.exists():
            struct_path = workdir / struct_path
    else:
        struct_path = workdir / "structure.xyz"
        if not struct_path.exists():
            struct_path = workdir / "POSCAR"
    if not struct_path.exists():
        raise FileNotFoundError(f"structure file not found: {struct_path}")
    atoms = read(str(struct_path))
    if isinstance(atoms, list):
        atoms = atoms[-1]

    pot_spec = str(args.potential)
    if pot_spec.lower() == "ase:emt":
        from ase.calculators.emt import EMT as ASEEMT

        potential: Any = ASEEMT()
    else:
        potential = build_potential(pot_spec, backend=args.backend)

    moves: list[Any] = [
        DisplacementMove(args.max_step, shape=args.disp_shape, weight=1.0)
    ]
    swap_weight = float(args.swap_weight)
    if swap_weight < 0.0:
        raise ValueError("--swap-weight must be non-negative")
    swap_interval = int(args.swap_interval)
    if swap_interval < 0 or swap_interval == 1:
        raise ValueError("--swap-interval must be 0 (disabled) or >= 2")
    if swap_weight == 0.0 and swap_interval >= 2:
        swap_weight = 1.0 / float(swap_interval - 1)
    if swap_weight == 0.0 and (
        args.swap_distinct
        or args.swap_bonded
        or args.swap_cutoff is not None
    ):
        raise ValueError(
            "--swap-distinct/--swap-bonded/--swap-cutoff require "
            "--swap-weight > 0 or --swap-interval >= 2"
        )
    if swap_weight > 0.0:
        distinct = bool(args.swap_distinct or args.swap_bonded)
        moves.append(
            SwapMove(
                distinct_species=distinct,
                cutoff=args.swap_cutoff,
                bonded_only=bool(args.swap_bonded),
                weight=swap_weight,
            )
        )

    traj = (
        None
        if args.trajectory is None
        else _resolve_mc_path(args.trajectory, workdir)
    )
    log: Any = (
        None
        if args.logfile is None
        else (
            sys.stderr
            if args.logfile == "-"
            else _resolve_mc_path(args.logfile, workdir)
        )
    )
    if args.ensemble == "nvt":
        sampler: Any = NVT(
            atoms,
            potential,
            args.temperature,
            moves=moves,
            rng=args.seed,
            logfile=log,
            trajectory=traj,
        )
    elif args.ensemble == "npt":
        moves.append(VolumeMove(args.max_dv))
        sampler = NPT(
            atoms,
            potential,
            args.temperature,
            args.pressure,
            moves=moves,
            rng=args.seed,
            logfile=log,
            trajectory=traj,
        )
    elif args.ensemble == "nve":
        sampler = NVE(
            atoms,
            potential,
            demon_energy=args.demon_energy,
            moves=moves,
            rng=args.seed,
            logfile=log,
            trajectory=traj,
        )
    else:
        elements = _species(args.elements)
        if not elements:
            raise ValueError("--elements is required for ensemble='gcmc'")
        z_bounds: tuple[float, float] | None = None
        if args.z_bounds is not None:
            parts = [float(x.strip()) for x in str(args.z_bounds).split(",")]
            if len(parts) != 2:
                raise ValueError("--z-bounds must be formatted as 'z_lo,z_hi'")
            z_bounds = (parts[0], parts[1])
        moves.append(
            InsertDeleteMove(
                elements,
                min_n=int(args.min_n),
                max_n=args.max_n,
                z_bounds=z_bounds,
                de_broglie=args.de_broglie,
            )
        )
        gcmc_kw: dict[str, Any] = {
            "elements": elements,
            "moves": moves,
            "rng": args.seed,
            "logfile": log,
            "trajectory": traj,
            "de_broglie": (
                None if args.de_broglie is None else float(args.de_broglie)
            ),
        }
        sampler = GrandCanonical(
            atoms,
            potential,
            args.temperature,
            args.chemical_potential,
            **gcmc_kw,
        )

    result = sampler.run(args.steps, n_equil=args.n_equil)
    mean_e = result.mean_energy
    cur_e = float(result.current_energy)
    summary = {
        "ensemble": args.ensemble,
        "steps": int(args.steps),
        "n_equil": int(args.n_equil),
        "mean_energy": None if not math.isfinite(mean_e) else float(mean_e),
        "current_energy": None if not math.isfinite(cur_e) else cur_e,
        "accepted": dict(result.accepted),
        "attempted": dict(result.attempted),
        "acceptance": dict(result.acceptance),
    }
    print(json.dumps(summary, indent=1))
    return 0


def _is_cached(entry: Any) -> str | None:
    from arrayff.data.remote import cache_dir, extra_model_dirs

    for root in (cache_dir(entry.kind), *extra_model_dirs(entry.kind)):
        cand = root / entry.filename
        if cand.is_file():
            return str(cand)
    return None


def _fetch(args: argparse.Namespace) -> int:
    from arrayff.data.remote import (
        fetch_potential,
        get_remote_potential,
        list_remote_potentials,
    )

    if args.list_catalog:
        if args.kind:
            entries = list_remote_potentials(args.kind)
        else:
            grouped = list_remote_potentials()
            entries = [e for items in grouped.values() for e in items]
        if args.as_json:
            payload = [
                {
                    "name": e.name,
                    "kind": e.kind,
                    "family": e.family,
                    "version": e.version,
                    "aliases": list(e.aliases),
                    "filename": e.filename,
                    "size_bytes": e.size_bytes,
                    "license": e.license,
                    "requires_noncommercial_ack": e.requires_noncommercial_ack,
                    "status": "cached" if _is_cached(e) else "remote",
                    "cached_path": _is_cached(e),
                }
                for e in entries
            ]
            print(json.dumps(payload, indent=2))
            return 0
        header = (
            f"{'NAME':<34} {'KIND':<8} {'SIZE(MiB)':>9} "
            f"{'LICENSE':<14} {'STATUS':<7} ALIASES"
        )
        print(header)
        print("-" * len(header))
        for e in entries:
            size_mib = (
                f"{e.size_bytes / 1048576:.2f}"
                if e.size_bytes is not None
                else "-"
            )
            status = "cached" if _is_cached(e) else "remote"
            aliases = ", ".join(e.aliases) if e.aliases else "-"
            print(
                f"{e.name:<34} {e.kind:<8} {size_mib:>9} "
                f"{e.license:<14} {status:<7} {aliases}"
            )
        return 0

    if args.info:
        entry = get_remote_potential(
            args.info, kind=args.kind, version=args.version
        )
        if entry is None:
            raise KeyError(f"Unknown remote potential {args.info!r}")
        cached_path = _is_cached(entry)
        info_dict = {
            "name": entry.name,
            "kind": entry.kind,
            "family": entry.family,
            "version": entry.version,
            "filename": entry.filename,
            "aliases": list(entry.aliases),
            "size_bytes": entry.size_bytes,
            "sha256": entry.sha256,
            "md5": entry.md5,
            "license": entry.license,
            "requires_noncommercial_ack": entry.requires_noncommercial_ack,
            "homepage": entry.homepage,
            "urls": list(entry.urls),
            "cn_urls": list(entry.cn_urls),
            "status": "cached" if cached_path else "remote",
            "cached_path": cached_path,
            "description": entry.description,
        }
        if args.as_json:
            print(json.dumps(info_dict, indent=2))
        else:
            for k, v in info_dict.items():
                print(f"{k}: {v}")
        return 0

    if not args.names:
        raise ValueError(
            "provide at least one potential name, --list, or --info"
        )
    if args.url and len(args.names) > 1:
        raise ValueError("--url can only be used with a single potential name")

    downloaded: list[dict[str, str]] = []
    for name in args.names:
        path = fetch_potential(
            name,
            kind=args.kind,
            version=args.version,
            dest=args.dest,
            mirror=args.mirror,
            url=args.url,
            force=bool(args.force),
            accept_noncommercial=bool(args.accept_noncommercial),
            progress=not bool(args.no_progress),
        )
        downloaded.append({"name": name, "path": str(path)})
        if not args.as_json:
            print(f"{name} -> {path}")
    if args.as_json:
        print(json.dumps(downloaded, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit status."""
    args = _parser().parse_args(argv)
    commands = {
        "train": _train,
        "eval": _evaluate,
        "export": _export,
        "mc": _mc,
        "fetch": _fetch,
    }
    try:
        return commands[args.command](args)
    except (
        ArrayFFError,
        ValueError,
        TypeError,
        KeyError,
        FileNotFoundError,
        PermissionError,
        OSError,
    ) as exc:
        print(f"arrayff {args.command}: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
