"""Download and split the Silicon AIMD dataset from mir-group/nequip-tutorial.

Usage
-----
Download from GitHub and split into train/valid/test ``.extxyz`` files::

    python tutorial/1-Training-Si/prepare_data.py

Generate a deterministic offline synthetic Si dataset (fallback without
network access)::

    python tutorial/1-Training-Si/prepare_data.py --synthetic
"""

from __future__ import annotations

import argparse
import pathlib
import random
import urllib.request

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read, write

DEFAULT_URL = (
    "https://raw.githubusercontent.com/mir-group/nequip-tutorial/main/"
    "sitraj.xyz"
)
HERE = pathlib.Path(__file__).resolve().parent


def download_dataset(
    url: str, dest: pathlib.Path, *, force: bool = False, timeout: float = 15.0
) -> pathlib.Path:
    """Download ``sitraj.xyz`` from GitHub unless already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        print(f"Using cached dataset: {dest}")
        return dest
    candidates = [url]
    if url.startswith("https://raw.githubusercontent.com/"):
        candidates.append(f"https://ghfast.top/{url}")
    last_err: Exception | None = None
    for candidate in candidates:
        print(f"Downloading {candidate} -> {dest} ...")
        try:
            with urllib.request.urlopen(candidate, timeout=timeout) as resp:
                dest.write_bytes(resp.read())
            print(f"Downloaded {dest.stat().st_size / 1024:.1f} KB")
            return dest
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(
        f"Failed to download dataset from {candidates}: {last_err}"
    )


def generate_synthetic(n_frames: int = 40, seed: int = 0) -> list[Atoms]:
    """Generate synthetic rattled diamond-Si frames with LJ reference values."""
    from arrayff.models import LennardJones

    base = bulk("Si", "diamond", a=5.43, cubic=True)
    ref_pot = LennardJones(sigma=2.1, epsilon=0.45, cutoff=5.0, shift=True)
    rng = np.random.default_rng(seed)
    frames: list[Atoms] = []
    for _ in range(n_frames):
        atoms = base.copy()
        scale = 1.0 + rng.uniform(-0.02, 0.02)
        atoms.set_cell(atoms.cell * scale, scale_atoms=True)
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        res = ref_pot.evaluate(
            atoms, properties=("energy", "forces", "stress")
        )
        atoms.info["energy"] = float(res["energy"])
        atoms.info["stress"] = np.asarray(res["stress"], dtype=float)
        atoms.arrays["forces"] = np.asarray(res["forces"], dtype=float)
        frames.append(atoms)
    return frames


def split_and_save(
    frames: list[Atoms],
    out_dir: pathlib.Path,
    *,
    n_train: int = 80,
    n_valid: int = 20,
    n_test: int = 20,
    seed: int = 42,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Shuffle and write train / valid / test ``.extxyz`` splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(frames)
    indices = list(range(total))
    random.Random(seed).shuffle(indices)

    if total < n_train + n_valid + n_test:
        n_train = max(1, int(0.7 * total))
        n_valid = max(1, int(0.15 * total))
        n_test = max(1, total - n_train - n_valid)

    train_frames = [frames[i] for i in indices[:n_train]]
    valid_frames = [frames[i] for i in indices[n_train : n_train + n_valid]]
    test_frames = [
        frames[i]
        for i in indices[n_train + n_valid : n_train + n_valid + n_test]
    ]

    train_path = out_dir / "si_train.extxyz"
    valid_path = out_dir / "si_valid.extxyz"
    test_path = out_dir / "si_test.extxyz"
    write(str(train_path), train_frames, format="extxyz")
    write(str(valid_path), valid_frames, format="extxyz")
    write(str(test_path), test_frames, format="extxyz")
    print(
        f"Saved splits in {out_dir}: "
        f"train={len(train_frames)}, valid={len(valid_frames)}, "
        f"test={len(test_frames)}"
    )
    return train_path, valid_path, test_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "data")
    parser.add_argument("--n-train", type=int, default=80)
    parser.add_argument("--n-valid", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="generate synthetic offline Si frames instead of downloading",
    )
    args = parser.parse_args()

    if args.synthetic:
        frames = generate_synthetic(
            n_frames=max(30, args.n_train + args.n_valid + args.n_test),
            seed=args.seed,
        )
    else:
        raw_path = download_dataset(
            args.url, args.out / "sitraj.xyz", force=args.force
        )
        loaded = read(str(raw_path), index=":")
        frames = [loaded] if isinstance(loaded, Atoms) else list(loaded)

    split_and_save(
        frames,
        args.out,
        n_train=args.n_train,
        n_valid=args.n_valid,
        n_test=args.n_test,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
